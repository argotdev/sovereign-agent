"""Wiring: an agent file plus a profile becomes a running agent.

An agent file says what the job needs. A profile says where each layer runs.
This module combines the two, and refuses to build an agent when the profile
breaks the agent's data policy.
"""

from __future__ import annotations

import importlib
import os
import tomllib
from functools import cache
from pathlib import Path

from .agent import Agent, AgentSpec
from .store import Store
from .tools import REGISTRY

# Every provider this project can talk to. Supporting another one means
# writing one class and adding one line here.
ADAPTERS = {
    "chat": {
        "openai_compat": "sovereign_agent.models.openai_compat:OpenAICompatible",
        "anthropic": "sovereign_agent.models.anthropic:Anthropic",
    },
    "stt": {
        "faster_whisper": "sovereign_agent.speech:FasterWhisper",
        "openai_compat": "sovereign_agent.speech:OpenAICompatibleSTT",
    },
    "tts": {
        "kokoro": "sovereign_agent.speech:Kokoro",
        "openai_compat": "sovereign_agent.speech:OpenAICompatibleTTS",
    },
}


class ConfigError(Exception):
    """Something the setup lacks: a file, a key or an optional package."""


class PolicyError(Exception):
    """The profile would send an agent's data somewhere its policy does not allow."""


def load_agent(name: str) -> AgentSpec:
    raw = _read("agents", name)
    return AgentSpec(
        name=name,
        instructions=raw["instructions"].strip(),
        tools=raw.get("tools", []),
        roles=raw.get("roles", ["chat"]),
        allowed_regions=raw["data"]["allowed_regions"],
        retention_days=raw["data"]["retention_days"],
        evals=raw.get("evals", []),
    )


def load_profile(name: str) -> dict:
    return _read("profiles", name)


def violations(spec: AgentSpec, profile: dict) -> list[str]:
    """Every way this profile breaks the agent's data policy. Empty means it may run."""
    problems = []
    for role in spec.roles:
        if role not in profile:
            problems.append(f"{role}: the profile does not fill this role")
        elif profile[role]["region"] not in spec.allowed_regions:
            problems.append(
                f"{role}: runs in region '{profile[role]['region']}', "
                f"but {spec.name} data may only go to {', '.join(spec.allowed_regions)}"
            )
    return problems


def check_policy(spec: AgentSpec, profile_name: str) -> None:
    if problems := violations(spec, load_profile(profile_name)):
        raise PolicyError(f"{spec.name} may not run on profile '{profile_name}':\n  " + "\n  ".join(problems))


def adapter_class(role: str, name: str):
    module, cls = ADAPTERS[role][name].split(":")
    return getattr(importlib.import_module(module), cls)


@cache
def adapter(role: str, profile_name: str):
    """Build the adapter a profile names for a role. A profile section is its constructor arguments."""
    settings = dict(load_profile(profile_name)[role])
    name = settings.pop("adapter")
    try:
        return adapter_class(role, name)(**settings)
    except ImportError as e:
        raise ConfigError(f"the '{name}' {role} adapter needs the {e.name} package, "
                          f"which is an optional extra listed in pyproject.toml") from e
    except FileNotFoundError as e:
        raise ConfigError(f"{e}. The README's voice section lists the downloads.") from e


def open_store(spec: AgentSpec, profile: dict) -> Store:
    settings = profile.get("store", {})
    key = None
    if key_env := settings.get("key_env"):
        key = os.environ.get(key_env)
        if not key:
            raise ConfigError(f"{key_env} is not set. Create a key with:  uv run agent keygen >> .env")
    return Store(settings.get("path", "data/{agent}.db").format(agent=spec.name), key)


def build(agent_name: str, profile_name: str, store: Store | None = None) -> Agent:
    spec = load_agent(agent_name)
    check_policy(spec, profile_name)
    from . import support_tools  # noqa: F401  (importing registers the tools)

    store = store or open_store(spec, load_profile(profile_name))
    store.purge(spec.retention_days)  # retention is enforced every time the agent starts
    return Agent(spec, adapter("chat", profile_name), [REGISTRY[name] for name in spec.tools], store)


def build_voice(agent_name: str, profile_name: str, store: Store | None = None):
    from .voice import VoiceAgent

    agent = build(agent_name, profile_name, store)
    return VoiceAgent(agent, adapter("stt", profile_name), adapter("tts", profile_name))


def _read(folder: str, name: str) -> dict:
    path = Path(folder) / f"{name}.toml"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in Path(folder).glob("*.toml")))
        raise ConfigError(f"there is no {path}. Available: {available}")
    return tomllib.loads(path.read_text())
