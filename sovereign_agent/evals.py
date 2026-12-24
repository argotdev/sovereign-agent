"""Run an agent's acceptance cases against a profile.

The cases are part of the agent file because they describe the job. They
don't mention a model, so the same cases run on any profile, and running them
on two profiles is the switch test. Each check reads the final answer and the
log. No model is used to grade.

For a voice agent each question is spoken by the profile's text-to-speech and
heard by its speech-to-text first, so the speech models are tested with the rest.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from . import config
from .store import Store


@dataclass
class Outcome:
    name: str
    passed: int
    runs: int
    seconds: float  # average per run
    problem: str  # why the last failing run failed, or ""


def run(agent_name: str, profile_name: str, runs: int = 1) -> list[Outcome]:
    spec = config.load_agent(agent_name)
    config.check_policy(spec, profile_name)
    outcomes = []
    for case in spec.evals:
        passed, problem, started = 0, "", time.monotonic()
        for _ in range(runs):
            failure = _run_once(spec, profile_name, case)
            passed += not failure
            problem = failure or problem
        outcomes.append(Outcome(case["name"], passed, runs, (time.monotonic() - started) / runs, problem))
    return outcomes


def _run_once(spec, profile_name: str, case: dict) -> str:
    store = Store()  # fresh and in memory: a test run never touches real conversations
    turns = [case["ask"]] if isinstance(case["ask"], str) else case["ask"]
    try:
        if "stt" in spec.roles:
            voice = config.build_voice(spec.name, profile_name, store)
            for turn in turns:
                _, answer, _ = voice.reply(voice.tts.synthesize(turn))
        else:
            agent = config.build(spec.name, profile_name, store)
            for turn in turns:
                answer = agent.reply(turn)
    except Exception as e:  # an unreachable provider counts as a failed case
        return f"{type(e).__name__}: {e}"
    return check(case, answer, store)


def check(case: dict, answer: str, store: Store) -> str:
    """Why this run fails the case, or "" if it passes."""
    called = {event["name"] for event in store.events() if event["kind"] == "tool"}
    text = answer.lower()
    for name in case.get("must_call", []):
        if name not in called:
            return f"never called {name}"
    for phrase in case.get("must_say", []):
        if not any(option.lower() in text for option in phrase.split("|")):
            return f"answer does not mention {phrase!r}"
    for phrase in case.get("must_not_say", []):
        if phrase.lower() in text:
            return f"answer contains {phrase!r}"
    return ""
