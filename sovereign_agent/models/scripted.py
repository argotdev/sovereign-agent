"""A model that replays canned replies. The tests run the whole agent on it, offline."""

from __future__ import annotations

from . import Message, Reply


class Scripted:
    endpoint = "in-process"

    def __init__(self, replies: list[Message], model: str = "scripted", region: str = "local"):
        self.model, self.region = model, region
        self._replies = list(replies)
        self.requests: list[list[Message]] = []  # what the agent sent, for assertions

    def complete(self, messages, tools):
        self.requests.append(list(messages))
        return Reply(message=self._replies.pop(0), model=self.model)
