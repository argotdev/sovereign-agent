"""The model layer: the types the agent uses to talk to any chat model.

Agent logic imports this file and nothing else from `models/`. Each adapter
converts between these types and one provider's wire format, so the agent
doesn't change when the provider does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from ..tools import Tool


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # assistant only
    tool_call_id: str | None = None  # tool only
    # State a provider needs handed back unchanged on the next request (signed
    # reasoning blocks, for example), keyed by adapter name. Only the adapter
    # that wrote an entry reads it. You can drop it without losing anything,
    # because `content` and `tool_calls` always hold the full message.
    native: dict[str, Any] | None = None


@dataclass
class Reply:
    message: Message
    model: str  # the model the server reports it ran, which can differ from the one you asked for
    input_tokens: int = 0
    output_tokens: int = 0


class ModelError(Exception):
    """Every provider failure is raised as this, so callers never handle an SDK's own exceptions."""


class ChatModel(Protocol):
    """What an adapter must provide.

    Every adapter sends conversation data somewhere, so it also says where.
    The agent writes `endpoint` and `region` to the log on every call.
    """

    model: str  # the model you asked for
    endpoint: str  # host the request goes to
    region: str  # your own label for where that host is ("local", "eu", "us")

    def complete(self, messages: list[Message], tools: list[Tool]) -> Reply: ...
