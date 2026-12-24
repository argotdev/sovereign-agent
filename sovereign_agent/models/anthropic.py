"""Adapter for Claude, through the Anthropic Messages API.

The Messages API has a different wire format from the OpenAI-compatible one.
The system prompt is a separate field, tool results are sent inside a user
message, and replies come back as a list of typed content blocks. This adapter
converts all of that to and from the neutral types.

The vendor SDK is imported in this file only, and only when a profile selects
this adapter. Install it with `uv sync --extra anthropic`.
"""

from __future__ import annotations

from . import Message, ModelError, Reply, ToolCall

NAME = "anthropic"


class Anthropic:
    endpoint = "api.anthropic.com"

    def __init__(
        self,
        model: str,
        region: str,
        effort: str = "medium",
        fallbacks: str | list | bool = "default",
        max_tokens: int = 16000,
        client=None,
    ):
        import anthropic

        self._sdk = anthropic
        # Credentials come from the environment (ANTHROPIC_API_KEY, or a
        # profile created by `ant auth login`), never from a config file.
        self._client = client or anthropic.Anthropic()
        self.model, self.region = model, region
        self.endpoint = self._client.base_url.host
        self._effort, self._max_tokens = effort, max_tokens
        # If a safety classifier declines a request, the API can re-run it on
        # another Claude model instead of returning the refusal. That is on by
        # default. Set `fallbacks = false` in the profile if the model that
        # answers must be exactly the one you named.
        self._fallbacks = fallbacks

    def complete(self, messages, tools):
        request = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "output_config": {"effort": self._effort},
            "messages": _to_wire(messages),
        }
        if system := "\n\n".join(m.content for m in messages if m.role == "system"):
            request["system"] = system
        if tools:
            request["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools
            ]
        if self._fallbacks:
            request["betas"] = ["server-side-fallback-2026-07-01"]
            request["fallbacks"] = self._fallbacks
        try:
            response = self._client.beta.messages.create(**request)
        except self._sdk.APIStatusError as e:
            raise ModelError(f"{self.endpoint} returned {e.status_code}: {e.message}") from e
        except self._sdk.APIConnectionError as e:
            raise ModelError(f"could not reach {self.endpoint}: {e}") from e
        if response.stop_reason == "refusal":
            raise ModelError(f"{response.model} declined the request")
        return Reply(
            message=_from_wire(response.content),
            model=response.model,  # differs from self.model when a fallback answered
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )


def _to_wire(messages: list[Message]) -> list[dict]:
    wire: list[dict] = []
    for m in messages:
        if m.role == "system":
            continue  # sent as the top-level `system` field
        if m.role == "user":
            wire.append({"role": "user", "content": m.content})
        elif m.role == "assistant":
            # A message this adapter produced goes back exactly as it arrived,
            # because its reasoning blocks are signed. Anyone else's message
            # is rebuilt from the portable fields.
            blocks = (m.native or {}).get(NAME) or _blocks(m)
            wire.append({"role": "assistant", "content": blocks})
        elif m.role == "tool":
            result = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
            # Every result for one assistant turn belongs in a single user message.
            if wire and wire[-1]["role"] == "user" and isinstance(wire[-1]["content"], list):
                wire[-1]["content"].append(result)
            else:
                wire.append({"role": "user", "content": [result]})
    return wire


def _blocks(m: Message) -> list[dict]:
    text = [{"type": "text", "text": m.content}] if m.content else []
    return text + [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in m.tool_calls]


def _from_wire(content: list) -> Message:
    return Message(
        "assistant",
        content="".join(b.text for b in content if b.type == "text").strip(),
        tool_calls=[ToolCall(id=b.id, name=b.name, arguments=b.input) for b in content if b.type == "tool_use"],
        native={NAME: [b.to_dict(mode="json") for b in content]},
    )
