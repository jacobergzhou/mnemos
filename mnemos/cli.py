from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .replay import diff_traces, replay_trace, show_trace


def cmd_init(_: argparse.Namespace) -> int:
    base = Path(".mnemos")
    cfg = base / "config.toml"
    base.mkdir(parents=True, exist_ok=True)
    if not cfg.exists():
        cfg.write_text(
            """schema_version = \"1\"\ndefault_trace_dir = \"traces\"\nprovider = \"openai\"\n""",
            encoding="utf-8",
        )
    print(f"Initialized {base} and {cfg}")
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("error: missing command; pass it after --", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["MNEMOS_TRACE_OUT"] = str(out)
    cwd = os.getcwd()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = cwd if not existing_pythonpath else f"{cwd}:{existing_pythonpath}"

    print(f"Recording to {out}")
    result = subprocess.run(command, env=env)
    return int(result.returncode)


def cmd_show(args: argparse.Namespace) -> int:
    show_trace(args.trace_file)
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    replay_trace(
        path=args.trace_file,
        no_tools=args.no_tools,
        write_fresh=args.write_fresh,
        do_diff=args.diff,
    )
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    lines = diff_traces(args.trace_file, args.fresh)
    for line in lines:
        print(line)
    if not lines:
        print("No differences in LLM output text.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mnemos", description="mnemos: record and replay AI traces")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_init = subparsers.add_parser("init", help="Create .mnemos config")
    p_init.set_defaults(func=cmd_init)

    p_record = subparsers.add_parser("record", help="Record trace by running a subprocess")
    p_record.add_argument("--out", required=True, help="Output trace JSONL path")
    p_record.add_argument("command", nargs=argparse.REMAINDER, help="Command to run after --")
    p_record.set_defaults(func=cmd_record)

    p_show = subparsers.add_parser("show", help="Show trace overview")
    p_show.add_argument("trace_file", help="Trace JSONL path")
    p_show.set_defaults(func=cmd_show)

    p_replay = subparsers.add_parser("replay", help="Replay trace")
    p_replay.add_argument("trace_file", help="Trace JSONL path")
    p_replay.add_argument("--no-tools", action="store_true", help="Skip replaying tools")
    p_replay.add_argument("--write-fresh", help="Write fresh replay trace JSONL")
    p_replay.add_argument("--diff", action="store_true", help="Diff recorded vs fresh LLM outputs")
    p_replay.set_defaults(func=cmd_replay)

    p_diff = subparsers.add_parser("diff", help="Diff two traces")
    p_diff.add_argument("trace_file", help="Recorded trace JSONL path")
    p_diff.add_argument("--fresh", required=True, help="Fresh trace JSONL path")
    p_diff.set_defaults(func=cmd_diff)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    rc = args.func(args)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
