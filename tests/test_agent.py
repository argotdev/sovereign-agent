"""The loop, memory and logs, on a scripted model. No network, no keys."""

import sqlite3

import pytest
from cryptography.fernet import Fernet

from sovereign_agent.agent import Agent, AgentSpec
from sovereign_agent.models import Message, ToolCall
from sovereign_agent.models.scripted import Scripted
from sovereign_agent.store import Store
from sovereign_agent.tools import Tool, tool

SPEC = AgentSpec("test", "Be helpful.", ["add"], ["chat"], ["local"], 30, [])
ADD = Tool("add", "Add two numbers.", {"type": "object"}, lambda a, b: a + b)


def scripted_agent(store, *replies):
    return Agent(SPEC, Scripted(list(replies)), [ADD], store)


def test_a_tool_call_is_run_and_its_result_goes_back_to_the_model():
    store = Store()
    agent = scripted_agent(
        store,
        Message("assistant", tool_calls=[ToolCall("c1", "add", {"a": 2, "b": 3})]),
        Message("assistant", "It is 5."),
    )

    assert agent.reply("What is 2 + 3?") == "It is 5."

    second_request = agent.chat.requests[1]
    assert [m.role for m in second_request] == ["system", "user", "assistant", "tool"]
    assert second_request[-1].content == "5" and second_request[-1].tool_call_id == "c1"


def test_a_failing_tool_reports_the_error_to_the_model_instead_of_crashing():
    store = Store()
    agent = scripted_agent(
        store,
        Message("assistant", tool_calls=[ToolCall("c1", "add", {"a": 2})]),  # missing b
        Message("assistant", "Sorry, I need both numbers."),
    )

    agent.reply("Add 2")

    assert agent.chat.requests[1][-1].content.startswith("error:")
    assert [e["ok"] for e in store.events() if e["kind"] == "tool"] == [False]


def test_memory_outlives_the_agent_and_the_model(tmp_path):
    path = str(tmp_path / "memory.db")
    scripted_agent(Store(path), Message("assistant", "Noted.")).reply("My order is A1002.", user="ada")

    # A new process, and a different model: the conversation is still there.
    later = scripted_agent(Store(path), Message("assistant", "A1002."))
    later.reply("Which order did I mention?", user="ada")

    seen = [m.content for m in later.chat.requests[0]]
    assert seen == ["Be helpful.", "My order is A1002.", "Noted.", "Which order did I mention?"]


def test_every_model_call_is_logged_with_where_it_went_but_not_what_was_said():
    store = Store()
    scripted_agent(store, Message("assistant", "Hello.")).reply("My card number is 4111.")

    (event,) = store.events()
    assert (event["kind"], event["endpoint"], event["region"], event["model"]) == ("chat", "in-process", "local", "scripted")
    assert "4111" not in str(event)


def test_memory_is_unreadable_on_disk_without_the_key(tmp_path):
    path = str(tmp_path / "memory.db")
    key = Fernet.generate_key().decode()
    Store(path, key).append("c", "ada", Message("user", "My card number is 4111."))

    raw = sqlite3.connect(path).execute("SELECT body FROM messages").fetchone()[0]
    assert b"4111" not in raw
    assert Store(path, key).history("c")[0].content == "My card number is 4111."
    with pytest.raises(ValueError, match="different key"):
        Store(path, Fernet.generate_key().decode()).history("c")


def test_retention_erasure_and_export(tmp_path):
    store = Store()
    for user in ("ada", "bo"):
        store.append(user, user, Message("user", f"hello from {user}"))
        store.log(user, user, "chat", endpoint="in-process", region="local", model="m", ms=1)

    assert store.forget("ada") == 2  # the message and the log row
    assert store.history("ada") == [] and len(store.history("bo")) == 1

    out = tmp_path / "export.jsonl"
    assert store.export(str(out)) == 2
    assert "hello from bo" in out.read_text()

    assert store.purge(older_than_days=-1) == 2  # everything is older than "tomorrow"
    assert store.events() == []


def test_history_never_starts_halfway_through_a_tool_exchange():
    store = Store()
    for message in [
        Message("user", "first"),
        Message("assistant", tool_calls=[ToolCall("c1", "add", {})]),
        Message("tool", "5", tool_call_id="c1"),
        Message("assistant", "done"),
        Message("user", "second"),
    ]:
        store.append("c", "ada", message)

    assert [m.role for m in store.history("c", limit=3)] == ["user"]  # not ["tool", "assistant", "user"]


def test_a_function_signature_becomes_a_tool_schema():
    from typing import Annotated

    from sovereign_agent.tools import REGISTRY

    @tool
    def refund(order_id: Annotated[str, "Order ID"], amount: float, notify: bool = True) -> str:
        """Refund an order."""

    spec = REGISTRY.pop("refund")
    assert spec.description == "Refund an order."
    assert spec.parameters == {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "Order ID"},
            "amount": {"type": "number"},
            "notify": {"type": "boolean"},
        },
        "required": ["order_id", "amount"],
    }
