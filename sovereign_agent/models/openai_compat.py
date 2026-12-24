"""Adapter for the OpenAI-compatible chat completions protocol.

Ollama, vLLM, llama.cpp and LM Studio serve this protocol on your own
hardware, and many regional and hosted providers serve it too. One adapter
covers all of them, and moving between them means changing `base_url` and
`model` in a profile.

It uses plain HTTP and no SDK. The part of the protocol an agent needs is one
POST request.
"""

from __future__ import annotations

import json
import os
import re
from urllib.parse import urlsplit

import httpx

from . import Message, ModelError, Reply, ToolCall


class Endpoint:
    """One OpenAI-compatible server. The speech adapters reuse this."""

    def __init__(self, base_url: str, api_key_env: str | None = None, timeout: float = 120, transport=None):
        self.host = urlsplit(base_url).netloc
        self._api_key_env = api_key_env  # the profile names the variable; the key never sits in a file
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def post(self, path: str, **request) -> httpx.Response:
        headers = {}
        if self._api_key_env:
            if not os.environ.get(self._api_key_env):
                raise ModelError(f"{self._api_key_env} is not set, and {self.host} needs it")
            headers["Authorization"] = f"Bearer {os.environ[self._api_key_env]}"
        try:
            response = self._http.post(path, headers=headers, **request)
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise ModelError(f"{self.host} returned {e.response.status_code}: {e.response.text[:300]}") from e
        except httpx.HTTPError as e:
            raise ModelError(f"could not reach {self.host}: {e}") from e
        return response


class OpenAICompatible:
    def __init__(
        self,
        base_url: str,
        model: str,
        region: str,
        api_key_env: str | None = None,
        extra: dict | None = None,
        transport=None,
    ):
        self._api = Endpoint(base_url, api_key_env, transport=transport)
        self.model, self.region, self.endpoint = model, region, self._api.host
        # Request fields only this server understands (a temperature, a
        # reasoning switch). They live in the profile, never in the agent.
        self._extra = extra or {}

    def complete(self, messages, tools):
        body = {"model": self.model, "messages": [_to_wire(m) for m in messages], **self._extra}
        if tools:
            body["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in tools
            ]
        data = self._api.post("/chat/completions", json=body).json()
        usage = data.get("usage") or {}
        return Reply(
            message=_from_wire(data["choices"][0]["message"]),
            model=data.get("model", self.model),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )


def _to_wire(m: Message) -> dict:
    if m.role == "tool":
        return {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}
    wire = {"role": m.role, "content": m.content}
    if m.tool_calls:
        wire["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
            for c in m.tool_calls
        ]
    return wire


def _from_wire(wire: dict) -> Message:
    calls = []
    for c in wire.get("tool_calls") or []:
        arguments = c["function"].get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}  # the tool then reports what is missing, and the model retries
        calls.append(ToolCall(id=c["id"], name=c["function"]["name"], arguments=arguments))
    return Message("assistant", _without_reasoning(wire.get("content") or ""), tool_calls=calls)


def _without_reasoning(text: str) -> str:
    """Some servers return a reasoning model's thinking inside `content`. Keep only the answer."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.rsplit("</think>", 1)[-1].strip()
