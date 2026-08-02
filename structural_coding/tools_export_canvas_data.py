"""Emit the compact per-model and per-framework table behind the results canvas.

The analysis report carries a bootstrap interval for all 31 frameworks across all
models, which is the right archive and the wrong thing to read. This collapses it
to the few series a chart can carry.

    python -m structural_coding.tools_export_canvas_data --tag main
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from structural_coding.common import OUTPUT_DIR, read_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tag", default="main")
    args = parser.parse_args(argv)

    report = json.loads(
        (OUTPUT_DIR / "analysis" / f"report_{args.tag}.json").read_text(encoding="utf-8")
    )
    labels = list(read_jsonl(OUTPUT_DIR / "stage2" / f"labels_{args.tag}.jsonl"))
    responses = [r for r in labels if r["kind"] == "response"]

    per_model_unmapped: Counter = Counter()
    per_model_total: Counter = Counter()
    per_model_labels: Counter = Counter()
    for record in responses:
        model = record["model"]
        per_model_total[model] += 1
        per_model_labels[model] += len(record["labels"])
        if record["unmapped"]:
            per_model_unmapped[model] += 1

    print("MODEL_ROWS = [")
    for model in sorted(per_model_total):
        n = per_model_total[model]
        print(
            f'  {{ model: "{model}", n: {n}, '
            f"unmapped: {per_model_unmapped[model] / n:.4f}, "
            f"labelsPerResponse: {per_model_labels[model] / n:.3f} }},"
        )
    print("];\n")

    pooled = report["A1_framework_distribution"]["pooled_rates"]
    print("FRAMEWORK_RATES = [")
    for name, rate in sorted(pooled.items(), key=lambda kv: -kv[1]):
        print(f'  {{ name: "{name}", rate: {rate:.4f} }},')
    print("];\n")

    print("QUOTE_BY_LANG =", json.dumps(
        report["quote_verification"]["by_language"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
