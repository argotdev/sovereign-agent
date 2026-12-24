"""The checks that make control enforceable: the data policy, the cutoff guard, the acceptance checks."""

import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from sovereign_agent import config, evals
from sovereign_agent.agent import Agent
from sovereign_agent.cutoff import block_outbound
from sovereign_agent.models import Message
from sovereign_agent.models.scripted import Scripted
from sovereign_agent.store import Store
from sovereign_agent.voice import VoiceAgent


def test_the_shipped_agents_run_locally_and_in_the_eu_but_not_on_the_hosted_profile():
    for agent in ("support", "voice"):
        spec = config.load_agent(agent)
        assert config.violations(spec, config.load_profile("local")) == []
        assert config.violations(spec, config.load_profile("regional")) == []
        assert any("region 'us'" in problem for problem in config.violations(spec, config.load_profile("hosted")))

    with pytest.raises(config.PolicyError, match="may not run on profile 'hosted'"):
        config.build("support", "hosted", Store())


def test_no_agent_file_names_a_model_or_a_host():
    for agent in ("support", "voice"):
        text = open(f"agents/{agent}.toml").read().lower()
        for giveaway in ("qwen", "llama", "claude", "gpt", "http", "localhost", "base_url", "model ="):
            assert giveaway not in text


def test_the_cutoff_guard_blocks_the_outside_and_allows_this_machine():
    class Hello(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Hello)
    threading.Thread(target=server.handle_request, daemon=True).start()
    original = socket.getaddrinfo

    with block_outbound() as refused:
        assert httpx.get(f"http://127.0.0.1:{server.server_port}").status_code == 200
        with pytest.raises(httpx.ConnectError):
            httpx.get("https://models.example.eu/v1")
        with pytest.raises(httpx.ConnectError):
            httpx.get("http://93.184.216.34/")

    assert refused == ["models.example.eu", "93.184.216.34"]
    assert socket.getaddrinfo is original  # the network is back afterwards


def test_acceptance_checks_read_the_answer_and_the_log():
    store = Store()
    store.log("c", "u", "tool", name="lookup_order", ok=True, ms=1)
    case = {"must_call": ["lookup_order"], "must_say": ["30 days|thirty days"], "must_not_say": ["TRK-"]}

    assert evals.check(case, "You have thirty days.", store) == ""
    assert evals.check(case, "You have a month.", store) == "answer does not mention '30 days|thirty days'"
    assert evals.check(case, "30 days. Tracking TRK-1.", store) == "answer contains 'TRK-'"
    assert evals.check({"must_call": ["open_ticket"]}, "Done.", store) == "never called open_ticket"


def test_a_voice_turn_is_a_text_turn_between_two_speech_models():
    class Ears:
        model, endpoint, region = "stt-model", "in-process", "local"

        def transcribe(self, wav):
            return "Where is my order?"

    class Mouth:
        model, endpoint, region = "tts-model", "speech.example.eu", "eu"

        def synthesize(self, text):
            return b"WAV:" + text.encode()

    store = Store()
    agent = Agent(config.load_agent("voice"), Scripted([Message("assistant", "It shipped.")]), [], store)

    heard, answer, speech = VoiceAgent(agent, Ears(), Mouth()).reply(b"...")

    assert (heard, answer, speech) == ("Where is my order?", "It shipped.", b"WAV:It shipped.")
    assert [(e["kind"], e["endpoint"], e["region"]) for e in store.events()] == [
        ("stt", "in-process", "local"),
        ("chat", "in-process", "local"),
        ("tts", "speech.example.eu", "eu"),
    ]
