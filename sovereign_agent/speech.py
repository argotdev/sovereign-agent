"""Speech: the two extra roles a voice agent needs.

The rule is the same as for the chat model: one small interface per role and
one adapter per place it can run. Audio crosses every interface as WAV bytes,
so the agent never handles a provider's own audio format.

    transcribe(wav: bytes) -> str        speech-to-text
    synthesize(text: str) -> bytes       text-to-speech, returns WAV

Like the chat adapters, each one carries `model`, `endpoint` and `region`.
"""

from __future__ import annotations

import io
import os
import wave

from .models.openai_compat import Endpoint


class FasterWhisper:
    """Whisper (open weights, MIT) running in this process."""

    endpoint = "in-process"

    def __init__(self, model: str, region: str, compute_type: str = "int8"):
        import ctranslate2
        from faster_whisper import WhisperModel

        ctranslate2.set_log_level(40)  # errors only; it otherwise prints hardware tips on every start
        _require(model)
        self.model, self.region = model, region
        # `model` is a folder of weights on your disk, so nothing is fetched at run time.
        self._whisper = WhisperModel(model, compute_type=compute_type)

    def transcribe(self, wav: bytes) -> str:
        segments, _ = self._whisper.transcribe(io.BytesIO(wav))
        return " ".join(segment.text.strip() for segment in segments)


class Kokoro:
    """Kokoro (open weights, Apache 2.0) running in this process."""

    endpoint = "in-process"

    def __init__(self, model: str, voices: str, voice: str, region: str):
        from kokoro_onnx import Kokoro as Engine

        _require(model)
        _require(voices)
        self.model, self.region, self._voice = model, region, voice
        self._engine = Engine(model, voices)

    def synthesize(self, text: str) -> bytes:
        samples, rate = self._engine.create(text, voice=self._voice)
        return wav_bytes((samples.clip(-1, 1) * 32767).astype("<i2").tobytes(), rate)


class OpenAICompatibleSTT:
    """Any server with an OpenAI-compatible /audio/transcriptions route, self-hosted or not."""

    def __init__(self, base_url: str, model: str, region: str, api_key_env: str | None = None, transport=None):
        self._api = Endpoint(base_url, api_key_env, transport=transport)
        self.model, self.region, self.endpoint = model, region, self._api.host

    def transcribe(self, wav: bytes) -> str:
        response = self._api.post(
            "/audio/transcriptions", data={"model": self.model}, files={"file": ("speech.wav", wav, "audio/wav")}
        )
        return response.json()["text"].strip()


class OpenAICompatibleTTS:
    """Any server with an OpenAI-compatible /audio/speech route, self-hosted or not."""

    def __init__(self, base_url: str, model: str, voice: str, region: str, api_key_env: str | None = None, transport=None):
        self._api = Endpoint(base_url, api_key_env, transport=transport)
        self.model, self.region, self.endpoint, self._voice = model, region, self._api.host, voice

    def synthesize(self, text: str) -> bytes:
        body = {"model": self.model, "voice": self._voice, "input": text, "response_format": "wav"}
        return self._api.post("/audio/speech", json=body).content


def _require(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"model weights not found at {path}")


def wav_bytes(pcm: bytes, rate: int) -> bytes:
    """Wrap 16-bit mono PCM in a WAV header."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm)
    return buffer.getvalue()
