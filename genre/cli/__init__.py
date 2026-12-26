"""Unified top-level CLI for GenRe (`genre <subcommand>`)."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence

SUBCOMMANDS: dict[str, tuple[str, str]] = {
    "fetch": ("genre.cli.fetch", "Download datasets (GraspNet-1B / GraspClutter6D) and models"),
    "check": ("genre.cli.check", "Verify environment, registered detectors, and data integrity"),
    "train": ("genre.cli.train", "Train GE-HGN or any of the 18 baseline scorers"),
    "eval": ("genre.cli.eval", "Rescore candidates and compute official AP / Physical Oracle"),
    "bench": ("genre.cli.bench", "Run end-to-end training, scoring, and benchmark reporting"),
    "detector": (
        "genre.cli.detector",
        "Onboard external detectors or run managed dump/label tools",
    ),
    "hub": ("genre.cli.hub", "Package, list, and publish GenRe-Datasets / GenRe-Models"),
}


def build_parser() -> argparse.ArgumentParser:
    """Build top-level `genre` argument parser."""
    parser = argparse.ArgumentParser(
        prog="genre",
        description="GenRe: Generalist 6-DoF Grasp Quality Estimation Benchmark & GE-HGN",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    for name, (_, help_text) in SUBCOMMANDS.items():
        subparsers.add_parser(name, help=help_text, add_help=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch `genre <command> [args...]` to the corresponding subcommand module."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] in {"-h", "--help"}:
        build_parser().print_help()
        return 0

    cmd = args_list[0]
    if cmd not in SUBCOMMANDS:
        build_parser().print_usage(sys.stderr)
        print(f"genre: error: unknown command {cmd!r}", file=sys.stderr)
        return 2

    module_path = SUBCOMMANDS[cmd][0]
    try:
        mod = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        print(f"genre {cmd}: subcommand module not installed yet ({exc})", file=sys.stderr)
        return 1
    result = mod.main(args_list[1:])
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
