"""Drive the whole pipeline, main pass and robustness re-runs together.

Ordering is not cosmetic. The truth table has to be frozen before the analysis
split is scored, so this driver refuses to score anything if ``mapping.py`` has
uncommitted changes, unless the check is waived explicitly.

    python -m structural_coding.run_all --offline                  # rehearse
    python -m structural_coding.run_all --budget-usd 80            # real run
    python -m structural_coding.run_all --skip-stage1 --tag main   # re-analyse
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from structural_coding.common import REPO_ROOT

MAPPING_FILE = Path("structural_coding/mapping.py")
PRIMITIVE_FILES = [
    Path("structural_coding/primitives_deductive.py"),
    Path("structural_coding/primitives_inductive.py"),
    Path("structural_coding/mapping.py"),
]


def instrument_is_frozen() -> tuple[bool, str]:
    """True when the instrument files are committed, so the run is pre-registered."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--", *[str(p) for p in PRIMITIVE_FILES]],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"could not run git: {exc}"
    dirty = [line for line in result.stdout.splitlines() if line.strip()]
    if dirty:
        return False, "uncommitted instrument changes:\n  " + "\n  ".join(dirty)
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = "unknown"
    return True, f"instrument frozen at {head}"


def step(title: str, module: str, argv: list[str]) -> None:
    print("\n" + "=" * 72)
    print(f"{title}\n  python -m {module} {' '.join(argv)}")
    print("=" * 72, flush=True)
    started = time.time()
    import importlib

    entry = importlib.import_module(module)
    code = entry.main(argv)
    print(f"[{title}] exit={code} in {time.time() - started:.1f}s", flush=True)
    if code != 0:
        raise SystemExit(f"{module} failed with exit code {code}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="main")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="cap the main pass, for a pilot")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--budget-usd", type=float, default=None)
    parser.add_argument("--extractor-b", default=None, help="second extractor model id for A5")
    parser.add_argument("--robustness-items", type=int, default=1000)
    parser.add_argument("--max-classes", type=int, default=14)
    parser.add_argument("--skip-sample", action="store_true")
    parser.add_argument("--skip-stage1", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--allow-dirty-instrument", action="store_true")
    args = parser.parse_args(argv)

    frozen, message = instrument_is_frozen()
    print(message)
    if not frozen and not args.allow_dirty_instrument and not args.offline:
        raise SystemExit(
            "\nThe truth table and primitive definitions must be committed before the "
            "analysis split is scored, so the mapping cannot be adjusted after seeing "
            "the distribution. Commit them, or pass --allow-dirty-instrument and say so "
            "in the write-up."
        )

    base = ["--offline"] if args.offline else []
    salt_tag = f"{args.tag}_salt1"
    extractor_b_tag = f"{args.tag}_extractorB"

    if not args.skip_sample:
        step("sample splits", "structural_coding.sample_items", [])

    if not args.skip_stage1:
        stage1 = ["--tag", args.tag, "--concurrency", str(args.concurrency), *base]
        if args.limit:
            stage1 += ["--limit", str(args.limit)]
        if args.budget_usd:
            stage1 += ["--budget-usd", str(args.budget_usd)]
        step("stage 1 extraction", "structural_coding.run_stage1", stage1)

    if not args.skip_robustness:
        salt_run = [
            "--tag", salt_tag, "--salt", "1",
            "--limit", str(args.robustness_items),
            "--concurrency", str(args.concurrency), *base,
        ]
        step("stage 1 re-run, reshuffled bundles", "structural_coding.run_stage1", salt_run)

        if args.extractor_b:
            second = [
                "--tag", extractor_b_tag, "--model", args.extractor_b,
                "--limit", str(args.robustness_items),
                "--concurrency", str(args.concurrency), *base,
            ]
            step("stage 1 re-run, second extractor", "structural_coding.run_stage1", second)

    step("stage 2A truth table", "structural_coding.run_stage2", ["--tag", args.tag])
    step("stage 2A on the deductive-only subset", "structural_coding.run_stage2",
         ["--tag", args.tag, "--subset", "deductive"])
    step("stage 2B latent structure", "structural_coding.latent_structure",
         ["--tag", args.tag, "--max-classes", str(args.max_classes)])

    analysis = ["--tag", args.tag]
    if not args.skip_robustness:
        analysis += ["--compare-salt", salt_tag]
        if args.extractor_b:
            analysis += ["--compare-extractor", extractor_b_tag]
    step("analyses A1-A8", "structural_coding.analyze", analysis)

    print("\nall stages complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
