"""Each adapter translates the same neutral conversation into its provider's wire format.

The HTTP layer is replaced with a fake, so these run offline and send nothing.
"""

import json

import httpx
import pytest

from sovereign_agent.models import Message, ModelError, ToolCall
from sovereign_agent.models.openai_compat import OpenAICompatible
from sovereign_agent.speech import OpenAICompatibleSTT, OpenAICompatibleTTS
from sovereign_agent.tools import Tool

LOOKUP = Tool("lookup_order", "Look up an order.", {"type": "object", "properties": {"order_id": {"type": "string"}}}, None)

# A conversation that was started on some other provider: a tool call and its result.
CONVERSATION = [
    Message("system", "You are a support agent."),
    Message("user", "Where is order A1001?"),
    Message("assistant", tool_calls=[ToolCall("call_1", "lookup_order", {"order_id": "A1001"})]),
    Message("tool", '{"status": "shipped"}', tool_call_id="call_1"),
]


def test_openai_compatible_wire_format(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "secret")
    sent = {}

    def server(request: httpx.Request) -> httpx.Response:
        sent["url"], sent["auth"], sent["body"] = str(request.url), request.headers["authorization"], json.loads(request.content)
        return httpx.Response(200, json={
            "model": "served-model-2026-01",
            "choices": [{"message": {
                "role": "assistant",
                "content": "The user wants a status.\n</think>\n\nIt has shipped.",
                "tool_calls": [{"id": "call_2", "type": "function",
                                "function": {"name": "lookup_order", "arguments": '{"order_id": "A1002"}'}}],
            }}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 9},
        })

    model = OpenAICompatible(
        "https://models.example.eu/v1", "some-model", region="eu", api_key_env="TEST_KEY",
        extra={"temperature": 0}, transport=httpx.MockTransport(server),
    )
    reply = model.complete(CONVERSATION, [LOOKUP])

    assert sent["url"] == "https://models.example.eu/v1/chat/completions"
    assert sent["auth"] == "Bearer secret"
    assert sent["body"]["temperature"] == 0  # the profile's `extra` passes straight through
    assert [m["role"] for m in sent["body"]["messages"]] == ["system", "user", "assistant", "tool"]
    assert sent["body"]["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"order_id": "A1001"}'
    assert sent["body"]["messages"][3] == {"role": "tool", "tool_call_id": "call_1", "content": '{"status": "shipped"}'}
    assert sent["body"]["tools"][0]["function"]["name"] == "lookup_order"

    assert (model.endpoint, model.region) == ("models.example.eu", "eu")
    assert reply.model == "served-model-2026-01"  # what the server ran, not what was asked for
    assert reply.message.content == "It has shipped."  # leaked reasoning removed
    assert reply.message.tool_calls == [ToolCall("call_2", "lookup_order", {"order_id": "A1002"})]
    assert (reply.input_tokens, reply.output_tokens) == (50, 9)


def test_provider_failures_arrive_as_one_error_type():
    down = OpenAICompatible("https://models.example.eu/v1", "m", region="eu",
                            transport=httpx.MockTransport(lambda request: httpx.Response(503, text="overloaded")))
    with pytest.raises(ModelError, match="models.example.eu returned 503"):
        down.complete(CONVERSATION, [])


def test_anthropic_wire_format():
    anthropic = pytest.importorskip("anthropic")
    import httpx2

    from sovereign_agent.models.anthropic import Anthropic

    sent = []
    answer = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "signed-by-the-provider"},
            {"type": "text", "text": "Let me check the other order."},
            {"type": "tool_use", "id": "toolu_1", "name": "lookup_order", "input": {"order_id": "A1002"}},
        ],
        "stop_reason": "tool_use", "stop_sequence": None,
        "usage": {"input_tokens": 60, "output_tokens": 12},
    }

    def server(request):
        sent.append((dict(request.headers), json.loads(request.content)))
        return httpx2.Response(200, json=answer)

    client = anthropic.Anthropic(
        api_key="test", max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(server)),
    )
    model = Anthropic("claude-opus-5-5", region="us", client=client)
    reply = model.complete(CONVERSATION, [LOOKUP])

    headers, body = sent[0]
    assert body["system"] == "You are a support agent."  # outside the message list
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert body["messages"][1]["content"] == [  # another provider's turn, rebuilt from the portable fields
        {"type": "tool_use", "id": "call_1", "name": "lookup_order", "input": {"order_id": "A1001"}}
    ]
    assert body["messages"][2]["content"] == [  # the tool result travels inside a user message
        {"type": "tool_result", "tool_use_id": "call_1", "content": '{"status": "shipped"}'}
    ]
    assert body["tools"][0]["input_schema"] == LOOKUP.parameters
    assert body["fallbacks"] == "default" and "server-side-fallback" in headers["anthropic-beta"]

    assert reply.message.content == "Let me check the other order."
    assert reply.message.tool_calls == [ToolCall("toolu_1", "lookup_order", {"order_id": "A1002"})]

    # On the next request, this provider gets its own turn back verbatim, signed block included.
    model.complete([*CONVERSATION, reply.message, Message("tool", "{}", tool_call_id="toolu_1")], [LOOKUP])
    replayed = sent[1][1]["messages"][3]["content"]
    assert replayed[0] == {"type": "thinking", "thinking": "", "signature": "signed-by-the-provider"}
    assert [block["type"] for block in replayed] == ["thinking", "text", "tool_use"]

    # A refusal is an error the agent can see, not an empty answer.
    answer.update(stop_reason="refusal", content=[])
    with pytest.raises(ModelError, match="declined"):
        model.complete(CONVERSATION, [LOOKUP])


def test_openai_compatible_speech():
    def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            assert b'name="model"' in request.content and b"RIFF" in request.content
            return httpx.Response(200, json={"text": " Where is my order? "})
        expected = {"model": "tts-model", "voice": "ava", "input": "It shipped.", "response_format": "wav"}
        assert json.loads(request.content) == expected
        return httpx.Response(200, content=b"RIFF-audio")

    transport = httpx.MockTransport(server)
    stt = OpenAICompatibleSTT("http://localhost:8000/v1", "stt-model", region="local", transport=transport)
    tts = OpenAICompatibleTTS("http://localhost:8000/v1", "tts-model", voice="ava", region="local", transport=transport)

    assert stt.transcribe(b"RIFF....") == "Where is my order?"
    assert tts.synthesize("It shipped.") == b"RIFF-audio"
