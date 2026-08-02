"""Compare two Stage-1 runs on the documents they share, item by item.

Used to decide whether a block of all-false records reflects the documents or the
run that produced them. If the same document yields detections on a second pass,
the first pass was faulty and the zeros are not data.

    python -m structural_coding.tools_compare_reruns --base main --rerun recheck_soc
"""

from __future__ import annotations

import argparse
import statistics

from structural_coding.common import read_jsonl
from structural_coding.run_stage1 import STAGE1_DIR


def load(tag: str) -> dict[str, dict]:
    path = STAGE1_DIR / f"features_{tag}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found")
    return {r["item_id"]: r for r in read_jsonl(path)}


def count_true(record: dict, field: str = "primitives") -> int:
    return sum(1 for v in record.get(field, {}).values() if v)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", default="main")
    parser.add_argument("--rerun", required=True)
    parser.add_argument("--show", type=int, default=12)
    args = parser.parse_args(argv)

    base, rerun = load(args.base), load(args.rerun)
    shared = sorted(set(base) & set(rerun))
    if not shared:
        raise SystemExit("the two runs share no items")

    base_counts = [count_true(base[i]) for i in shared]
    rerun_counts = [count_true(rerun[i]) for i in shared]
    base_zero = sum(1 for c in base_counts if c == 0)
    rerun_zero = sum(1 for c in rerun_counts if c == 0)

    print(f"{len(shared)} shared documents\n")
    print(f"{'':<14} {'mean detections':>16} {'all-false':>12}")
    print(f"{args.base[:14]:<14} {statistics.mean(base_counts):>16.3f} "
          f"{base_zero:>7} ({base_zero / len(shared):.0%})")
    print(f"{args.rerun[:14]:<14} {statistics.mean(rerun_counts):>16.3f} "
          f"{rerun_zero:>7} ({rerun_zero / len(shared):.0%})")

    recovered = [i for i in shared if count_true(base[i]) == 0 and count_true(rerun[i]) > 0]
    print(f"\ndocuments that were all-false and are not any more: "
          f"{len(recovered)} of {base_zero}")
    for item_id in recovered[: args.show]:
        record = rerun[item_id]
        quotes = [q for q in record.get("quotes", {}).values() if q.strip()]
        print(f"  {item_id[:52]:<52} now {count_true(record):>2} detections, "
              f"{len(quotes)} verified quotes")

    if recovered:
        print(
            "\nThe same documents, the same prompts, the same model: only the run "
            "differs.\nThe zeros were produced by the extraction pass, not by the "
            "documents, so any\nresult resting on them is an artefact of the run."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
