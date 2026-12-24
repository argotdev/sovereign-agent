"""Agent logic: the loop that turns a message into an answer.

This file doesn't name a provider, an SDK or a model. It works against the
interfaces in `models/`, `tools.py` and `store.py`, so any of those can be
replaced without editing it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from . import tools as tooling
from .models import ChatModel, Message
from .store import Store
from .tools import Tool


@dataclass
class AgentSpec:
    """An agent, defined by its job. Loaded from `agents/<name>.toml`."""

    name: str
    instructions: str
    tools: list[str]
    roles: list[str]  # what the job needs filled: "chat", plus "stt" and "tts" for voice
    allowed_regions: list[str]  # where this job's data may be processed
    retention_days: int
    evals: list[dict]  # the job's acceptance cases, used to test a model before switching to it


class Agent:
    def __init__(self, spec: AgentSpec, chat: ChatModel, tools: list[Tool], store: Store, max_steps: int = 6):
        self.spec, self.chat, self.store, self.max_steps = spec, chat, store, max_steps
        self.tools = {t.name: t for t in tools}

    def reply(self, text: str, user: str = "demo", conversation: str | None = None) -> str:
        conversation = conversation or user
        self.store.append(conversation, user, Message("user", text))
        # The instructions belong to the job, so they are applied fresh on every
        # turn. Memory holds only the conversation itself.
        messages = [Message("system", self.spec.instructions), *self.store.history(conversation)]

        for _ in range(self.max_steps):
            started = time.monotonic()
            reply = self.chat.complete(messages, list(self.tools.values()))
            self.store.log(
                conversation, user, "chat",
                endpoint=self.chat.endpoint, region=self.chat.region, model=reply.model,
                ms=_ms(started), input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
            )
            messages.append(reply.message)
            self.store.append(conversation, user, reply.message)

            if not reply.message.tool_calls:
                return reply.message.content

            for call in reply.message.tool_calls:
                started = time.monotonic()
                if call.name in self.tools:
                    result, ok = tooling.call(self.tools[call.name], call.arguments)
                else:
                    result, ok = f"error: there is no tool named {call.name}", False
                self.store.log(conversation, user, "tool", name=call.name, ok=ok, ms=_ms(started))
                message = Message("tool", result, tool_call_id=call.id)
                messages.append(message)
                self.store.append(conversation, user, message)

        gave_up = Message("assistant", "I wasn't able to finish that. Could you put it another way?")
        self.store.append(conversation, user, gave_up)
        return gave_up.content


def _ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)
