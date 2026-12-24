"""Command line: `uv run agent <command>`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

from cryptography.fernet import Fernet
from dotenv import load_dotenv

from . import config, evals
from .cutoff import block_outbound
from .models import ModelError


def where(args):
    """Show where each layer of an agent runs under a profile, and whether its policy allows that."""
    spec, profile = config.load_agent(args.agent), config.load_profile(args.profile)
    rows = []
    for role in spec.roles:
        if settings := profile.get(role):
            cls = config.adapter_class(role, settings["adapter"])
            host = urlsplit(settings["base_url"]).netloc if "base_url" in settings else cls.endpoint
            rows.append((role, settings["model"], host, settings["region"]))
    store = profile.get("store", {})
    path = store.get("path", "data/{agent}.db").format(agent=spec.name)
    lock = f"encrypted, key in ${store['key_env']}" if "key_env" in store else "not encrypted"
    rows += [
        ("memory", path, "this machine", lock),
        ("logs", path, "this machine", "no conversation content"),
        ("tools", ", ".join(spec.tools), "in-process", ""),
    ]
    print(f"{spec.name} on profile '{args.profile}'\n")
    _table(rows)
    print(f"\n  policy   data may go to: {', '.join(spec.allowed_regions)}. Kept {spec.retention_days} days.")
    problems = config.violations(spec, profile)
    print("  verdict  " + ("refused\n           " + "\n           ".join(problems) if problems else "allowed"))
    sys.exit(1 if problems else 0)


def chat(args):
    agent = config.build(args.agent, args.profile)
    print(f"{args.agent} on '{args.profile}': {agent.chat.model} at {agent.chat.endpoint}. Ctrl-D to leave.\n")
    while True:
        try:
            text = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            return print()
        if text:
            try:
                print(f"\n{agent.reply(text, user=args.user)}\n")
            except ModelError as e:
                print(f"\n[model error] {e}\n")


def voice(args):
    from .voice import play, record

    agent = config.build_voice(args.agent, args.profile)

    def turn(audio: bytes):
        heard, answer, speech = agent.reply(audio, user=args.user)
        if not heard:
            return print("(heard nothing)")
        print(f"heard > {heard}\nagent > {answer}\n")
        if args.out:
            Path(args.out).write_bytes(speech)
        else:
            play(speech)

    if args.say:  # no microphone needed: the profile's own voice asks the question
        return turn(agent.tts.synthesize(args.say))
    if args.input:
        return turn(Path(args.input).read_bytes())
    print("Press Enter to talk, and Enter again when you are done. Ctrl-D to leave.")
    while True:
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            return print()
        print("listening...")
        turn(record())


def switch_test(args):
    """Run the agent's acceptance cases on two profiles and compare."""
    old, new = args.source, args.target
    results = {name: _run_cases(args, name) for name in (old, new)}
    model = {name: config.load_profile(name)["chat"]["model"] for name in (old, new)}
    print(f"switch test for {args.agent}: {old} ({model[old]}) -> {new} ({model[new]})\n")
    rows = [("", old, new)]
    for before, after in zip(results[old], results[new], strict=True):
        rows.append((before.name, _score(before), _score(after)))
    _table(rows)
    regressions = [after for before, after in zip(results[old], results[new], strict=True) if after.passed < before.passed]
    if not regressions:
        print(f"\n{new} passes everything {old} passes. Safe to switch.")
        return
    print(f"\n{new} does worse than {old} on {len(regressions)} case(s). Do not switch yet.")
    for outcome in regressions:
        print(f"  {outcome.name}: {outcome.problem}")
    sys.exit(1)


def cutoff_test(args):
    """Run the agent's acceptance cases with every outside connection blocked."""
    print(f"cutoff test for {args.agent} on '{args.profile}': outside connections are blocked\n")
    with block_outbound() as refused:
        outcomes = _run_cases(args, args.profile)
    _table([(o.name, _score(o), o.problem if o.passed < o.runs else "") for o in outcomes])
    if refused:
        print(f"\nThis profile cannot run on its own. It tried to reach: {', '.join(refused)}")
    if failed := sum(o.passed < o.runs for o in outcomes):
        print(f"\n{failed} of {len(outcomes)} cases failed with the network cut.")
        sys.exit(1)
    print(f"\nAll {len(outcomes)} cases pass with the network cut. Nothing tried to leave this machine.")


def log(args):
    """List the endpoints this agent's data has been sent to."""
    store = _store(args)
    calls: dict[tuple, list[int]] = {}
    for e in store.events():
        if e["kind"] == "tool":
            key = ("tool", e["name"], "in-process", "")
        else:
            key = (e["kind"], e["model"], e["endpoint"], e["region"])
        calls.setdefault(key, []).append(e["ms"])
    if not calls:
        return print("The log is empty.")
    rows = [("role", "model or tool", "endpoint", "region", "calls", "avg ms")]
    rows += [(*key, len(ms), round(sum(ms) / len(ms))) for key, ms in calls.items()]
    _table(rows)


def data(args):
    """Exercise control over what the agent holds: export it, expire it, erase a person."""
    store = _store(args)
    if args.action == "export":
        print(f"wrote {store.export(args.target)} records to {args.target}, decrypted, as JSON Lines")
    elif args.action == "forget":
        print(f"deleted {store.forget(args.target)} records about {args.target}")
    elif args.action == "purge":
        days = config.load_agent(args.agent).retention_days
        print(f"deleted {store.purge(days)} records older than {days} days")


def keygen(args):
    print(f"AGENT_DATA_KEY={Fernet.generate_key().decode()}")


def _store(args):
    return config.open_store(config.load_agent(args.agent), config.load_profile(args.profile))


def _run_cases(args, profile: str) -> list[evals.Outcome]:
    cases = len(config.load_agent(args.agent).evals)
    print(f"running {cases} cases x {args.runs} on '{profile}'...", file=sys.stderr)
    return evals.run(args.agent, profile, args.runs)


def _score(outcome: evals.Outcome) -> str:
    return f"{outcome.passed}/{outcome.runs}  {outcome.seconds:4.1f}s"


def _table(rows: list[tuple]) -> None:
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  " + "   ".join(str(cell).ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(prog="agent", description="A reference sovereign AI agent.")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, run, agent="support"):
        p = commands.add_parser(name, help=run.__doc__)
        p.set_defaults(run=run)
        p.add_argument("--agent", default=agent, help=f"a file in agents/ (default: {agent})")
        p.add_argument("--profile", default=os.environ.get("AGENT_PROFILE", "local"), help="a file in profiles/")
        return p

    command("where", where)
    command("chat", chat).add_argument("--user", default="demo")
    p = command("voice", voice, agent="voice")
    p.add_argument("--user", default="demo")
    p.add_argument("--say", metavar="TEXT", help="speak this question with the profile's voice instead of using the microphone")
    p.add_argument("--in", dest="input", metavar="WAV", help="use a recording as the question")
    p.add_argument("--out", metavar="WAV", help="save the spoken answer instead of playing it")
    p = command("switch-test", switch_test)
    p.add_argument("--from", dest="source", required=True, metavar="PROFILE")
    p.add_argument("--to", dest="target", required=True, metavar="PROFILE")
    p.add_argument("--runs", type=int, default=1, help="repeat each case; small models are not deterministic")
    command("cutoff-test", cutoff_test).add_argument("--runs", type=int, default=1)
    command("log", log)
    p = command("data", data)
    p.add_argument("action", choices=["export", "purge", "forget"])
    p.add_argument("target", nargs="?", help="file to export to, or user to forget")
    commands.add_parser("keygen", help="print a new key for encrypting memory").set_defaults(run=keygen)

    args = parser.parse_args()
    try:
        args.run(args)
    except config.PolicyError as e:
        sys.exit(f"refused: {e}")
    except config.ConfigError as e:
        sys.exit(str(e))
    except ModelError as e:
        sys.exit(f"model error: {e}")


if __name__ == "__main__":
    main()
