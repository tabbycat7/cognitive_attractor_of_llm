"""Run the frozen v2 pipeline: validate -> Stage 1 -> Stage 2.

Online extraction defaults to GPT-5.6 Terra through OpenAI's provider endpoint.
Use ``--budget-usd`` for every paid run.
"""

from __future__ import annotations

import argparse
import sys
import time

from structural_coding.v2.catalog import PROFILES
from structural_coding.v2.run_stage1 import main as stage1_main
from structural_coding.v2.run_stage2 import main as stage2_main
from structural_coding.v2.validate import validate_all


def _profiles() -> list[str]:
    return sorted(profile.id for profile in PROFILES)


def _step(title: str, function, argv: list[str]) -> None:
    print(f"\n[{title}] {' '.join(argv)}", flush=True)
    started = time.monotonic()
    exit_code = function(argv)
    print(
        f"[{title}] exit={exit_code} elapsed={time.monotonic() - started:.2f}s",
        flush=True,
    )
    if exit_code:
        raise SystemExit(f"{title} failed with exit code {exit_code}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--profile", choices=_profiles(), default="core_v2")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tag", default="main")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--budget-usd", type=float, default=None)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument(
        "--reasoning",
        choices=["default", "off"],
        default="off",
    )
    parser.add_argument("--salt", type=int, default=0)
    parser.add_argument(
        "--progress",
        choices=["auto", "plain", "off"],
        default="auto",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    print("[validate] checking v2 catalogue, compatibility, and rules")
    problems = tuple(validate_all())
    if problems:
        print("v2 validation failed", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print("[validate] OK")

    stage1_args = [
        "--profile",
        args.profile,
        "--tag",
        args.tag,
        "--concurrency",
        str(args.concurrency),
        "--salt",
        str(args.salt),
    ]
    if args.offline:
        stage1_args.append("--offline")
    if args.dev:
        stage1_args.append("--dev")
    if args.limit is not None:
        stage1_args.extend(["--limit", str(args.limit)])
    if args.budget_usd is not None:
        stage1_args.extend(["--budget-usd", str(args.budget_usd)])
    stage1_args.extend(["--max-retries", str(args.max_retries)])
    stage1_args.extend(["--reasoning", args.reasoning])
    stage1_args.extend(["--progress", args.progress])
    if args.output_root is not None:
        stage1_args.extend(["--output-root", args.output_root])

    stage2_args = [
        "--profile",
        args.profile,
        "--tag",
        args.tag,
    ]
    if args.output_root is not None:
        stage2_args.extend(["--output-root", args.output_root])

    _step("stage1", stage1_main, stage1_args)
    _step("stage2", stage2_main, stage2_args)
    print("\nv2 offline pipeline complete" if args.offline else "\nv2 pipeline complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
