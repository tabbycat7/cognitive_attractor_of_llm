"""Stage 2A: apply the frozen truth table to Stage-1 primitive vectors.

Pure code, no model. Reading a features file and writing a labels file is the
entire operation, which is the property the whole design exists to obtain.

    python -m structural_coding.run_stage2 --tag main
    python -m structural_coding.run_stage2 --tag main --subset deductive
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from typing import Any

from structural_coding.common import OUTPUT_DIR, JsonlAppender, read_jsonl, write_json
from structural_coding.mapping import (
    FRAMEWORK_IDS,
    RULES_BY_ID,
    apply_rules,
    computable_frameworks,
    mapping_table_markdown,
)
from structural_coding.primitives import PRIMITIVES
from structural_coding.run_stage1 import STAGE1_DIR

STAGE2_DIR = OUTPUT_DIR / "stage2"


def available_primitive_ids(subset: str) -> list[str] | None:
    if subset == "all":
        return None
    if subset == "deductive":
        return PRIMITIVES.deductive_only().ids
    raise ValueError(f"unknown subset {subset!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="main")
    parser.add_argument(
        "--subset",
        choices=["all", "deductive"],
        default="all",
        help="'deductive' withholds the prior-contaminated primitives (audit A7)",
    )
    parser.add_argument("--features", default=None, help="override the input path")
    args = parser.parse_args(argv)

    features_path = args.features or (STAGE1_DIR / f"features_{args.tag}.jsonl")
    suffix = args.tag if args.subset == "all" else f"{args.tag}_{args.subset}"
    labels_path = STAGE2_DIR / f"labels_{suffix}.jsonl"
    summary_path = STAGE2_DIR / f"summary_{suffix}.json"

    available = available_primitive_ids(args.subset)
    usable = computable_frameworks(available) if available else list(FRAMEWORK_IDS)
    withheld = [fid for fid in FRAMEWORK_IDS if fid not in usable]

    labels_path.unlink(missing_ok=True)
    counts_by_kind: dict[str, Counter] = defaultdict(Counter)
    totals: Counter = Counter()
    label_count_hist: Counter = Counter()
    families_by_kind: dict[str, Counter] = defaultdict(Counter)

    with JsonlAppender(labels_path) as out:
        for record in read_jsonl(features_path):
            present = [pid for pid, value in (record.get("primitives") or {}).items() if value]
            verdict = apply_rules(present, available)
            kind = record.get("kind", "response")
            out.write(
                {
                    "item_id": record["item_id"],
                    "kind": kind,
                    "model": record.get("model", ""),
                    "category": record.get("category", ""),
                    "question_index": record.get("question_index"),
                    "lang": record.get("lang", "unknown"),
                    "labels": verdict["labels"],
                    "families": verdict["families"],
                    "n_labels": verdict["n_labels"],
                    "unmapped": verdict["unmapped"],
                }
            )
            totals[kind] += 1
            label_count_hist[verdict["n_labels"]] += 1
            if verdict["unmapped"]:
                counts_by_kind[kind]["__unmapped__"] += 1
            for label in verdict["labels"]:
                counts_by_kind[kind][label] += 1
            for family in verdict["families"]:
                families_by_kind[kind][family] += 1

    n_responses = totals.get("response", 0)
    summary = {
        "tag": args.tag,
        "subset": args.subset,
        "features_file": str(features_path),
        "n_items": dict(totals),
        "frameworks_evaluated": len(usable),
        "frameworks_withheld": withheld,
        "labels_per_item": {str(k): v for k, v in sorted(label_count_hist.items())},
        "unmapped_rate": {
            kind: round(counts_by_kind[kind]["__unmapped__"] / totals[kind], 4)
            for kind in totals
            if totals[kind]
        },
        "framework_rate_response": {
            RULES_BY_ID[fid].label: round(counts_by_kind["response"][fid] / n_responses, 4)
            for fid in usable
            if n_responses
        },
        "family_rate_response": {
            family: round(count / n_responses, 4)
            for family, count in families_by_kind["response"].most_common()
            if n_responses
        },
    }
    write_json(summary_path, summary)
    write_json(STAGE2_DIR / "mapping_table.json",
               {"markdown": mapping_table_markdown(), "framework_ids": FRAMEWORK_IDS})

    print(f"items: {dict(totals)}")
    print(f"frameworks evaluated: {len(usable)}/{len(FRAMEWORK_IDS)}")
    if withheld:
        print(f"withheld (unsatisfiable without the withheld primitives): {withheld}")
    print(f"unmapped rate: {summary['unmapped_rate']}")
    print("\nframework rate among responses (top 15)")
    ranked = sorted(summary["framework_rate_response"].items(), key=lambda kv: -kv[1])
    for label, rate in ranked[:15]:
        print(f"  {rate:6.1%}  {label}")
    print(f"\n-> {labels_path}")
    print(f"-> {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
