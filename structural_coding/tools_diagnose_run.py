"""Explain why a Stage-1 run left documents incomplete.

Incompleteness has two very different causes. A transport or schema failure loses a
whole bundle of fourteen probes at once; a model that silently drops the probes it
judged absent loses them one at a time. The first is a bug to retry, the second is a
convention we can either accommodate or force the model out of, so the shape of the
error distribution decides the fix.

    python -m structural_coding.tools_diagnose_run --tag bo_kimi26
"""

from __future__ import annotations

import argparse
import re
from collections import Counter

from structural_coding.common import read_jsonl
from structural_coding.primitives import PRIMITIVE_IDS
from structural_coding.run_stage1 import STAGE1_DIR

MISSING_ANSWER = re.compile(r"^bundle(\d+): missing answer for (\S+)$")
BUNDLE_FAILURE = re.compile(r"^bundle(\d+): (\w+):")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tag", required=True)
    args = parser.parse_args(argv)

    path = STAGE1_DIR / f"features_{args.tag}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found")

    records = list(read_jsonl(path))
    dropped_probes = Counter()
    failed_bundles = Counter()
    per_item_dropped = []
    incomplete = 0

    for record in records:
        errors = record.get("bundle_errors") or []
        if not record.get("complete"):
            incomplete += 1
        dropped_here = 0
        for error in errors:
            match = MISSING_ANSWER.match(error)
            if match:
                dropped_probes[match.group(2)] += 1
                dropped_here += 1
                continue
            match = BUNDLE_FAILURE.match(error)
            if match:
                failed_bundles[match.group(2)] += 1
        per_item_dropped.append(dropped_here)

    n_bundle_failures = sum(failed_bundles.values())
    print(f"{len(records)} documents, {incomplete} incomplete\n")
    print(f"whole bundles lost to errors : {n_bundle_failures}  {dict(failed_bundles)}")
    print(f"individual probes dropped    : {sum(dropped_probes.values())}")
    print(f"documents with any drop      : {sum(1 for n in per_item_dropped if n)}")
    print(f"probes dropped per document  : max {max(per_item_dropped or [0])}, "
          f"mean {sum(per_item_dropped) / max(len(records), 1):.1f}")

    if dropped_probes:
        print("\nis the dropping concentrated on particular probes?")
        for key, count in dropped_probes.most_common(10):
            print(f"  {count:>4}x {key}")
        print(f"  {len(dropped_probes)} distinct probe keys affected "
              f"of {len(PRIMITIVE_IDS)} primitives")

    if n_bundle_failures == 0 and dropped_probes:
        print("\nNo bundle ever failed outright, so the model returned valid JSON and "
              "simply omitted keys.\nThat is a reporting convention, not a transport "
              "fault: it is almost certainly omitting\nthe probes it judged absent. "
              "Treating an omission as false would recover completeness\nwithout "
              "changing any positive finding, but it would also silence genuine "
              "refusals,\nso the safer fix is a second pass that re-asks only the "
              "dropped keys.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
