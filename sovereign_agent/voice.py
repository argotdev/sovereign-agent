"""The voice agent: the text agent with a speech model on each side.

    audio in -> speech-to-text -> Agent.reply -> text-to-speech -> audio out

The agent in the middle is the same class the text example uses, with the same
tools, memory and logs. Voice adds two roles and changes nothing else.

Audio arrives and leaves here as WAV bytes. Getting it to and from a caller in
real time is the job of a transport layer such as WebRTC, which this project
leaves out. `record` and `play` use the local microphone and speakers instead.
"""

from __future__ import annotations

import io
import time
import wave

from .agent import Agent
from .speech import wav_bytes


class VoiceAgent:
    def __init__(self, agent: Agent, stt, tts):
        self.agent, self.stt, self.tts = agent, stt, tts

    def reply(self, audio: bytes, user: str = "demo") -> tuple[str, str, bytes]:
        """One spoken turn. Returns (what was heard, the answer, the answer as audio)."""
        heard = self._logged("stt", self.stt, user, lambda: self.stt.transcribe(audio))
        if not heard.strip():
            return "", "", b""
        answer = self.agent.reply(heard, user)
        return heard, answer, self._logged("tts", self.tts, user, lambda: self.tts.synthesize(answer))

    def _logged(self, role: str, adapter, user: str, work):
        started = time.monotonic()
        result = work()
        self.agent.store.log(
            user, user, role,
            endpoint=adapter.endpoint, region=adapter.region, model=adapter.model,
            ms=round((time.monotonic() - started) * 1000),
        )
        return result


def record(rate: int = 16000) -> bytes:
    """Record from the default microphone until Enter is pressed."""
    import sounddevice as sd

    chunks = []
    with sd.RawInputStream(samplerate=rate, channels=1, dtype="int16",
                           callback=lambda data, *_: chunks.append(bytes(data))):
        input()
    return wav_bytes(b"".join(chunks), rate)


def play(wav: bytes) -> None:
    import sounddevice as sd

    with wave.open(io.BytesIO(wav)) as f:
        stream = sd.RawOutputStream(samplerate=f.getframerate(), channels=f.getnchannels(), dtype="int16")
        with stream:
            stream.write(f.readframes(f.getnframes()))
