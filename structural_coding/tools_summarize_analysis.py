"""Print the headline numbers from an analysis report without the per-model bulk.

The report JSON carries every bootstrap interval for every framework and model,
which is what the paper needs and what a reader cannot skim. This pulls out the
figures each claim actually rests on.

    python -m structural_coding.tools_summarize_analysis --tag main
"""

from __future__ import annotations

import argparse
import json

from structural_coding.common import OUTPUT_DIR


def line(label: str, value: object) -> None:
    print(f"  {label:<46} {value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tag", default="main")
    args = parser.parse_args(argv)

    path = OUTPUT_DIR / "analysis" / f"report_{args.tag}.json"
    report = json.loads(path.read_text(encoding="utf-8"))

    print("=" * 78)
    print("A2  base-rate control: do the questions themselves carry the structure?")
    a2 = report.get("A2_base_rate", {}) or report.get("A2_base_rate_control", {})
    for key, value in a2.items():
        if not isinstance(value, (dict, list)):
            line(key, value)

    print("\nA3  concentration and cross-model divergence")
    a3 = report.get("A3_concentration_and_agreement", {})
    print(json.dumps(a3, ensure_ascii=False, indent=2)[:1400])

    print("\nA4  cross-tab against the old Step-3 self-reported labels")
    a4 = report.get("A4_vs_step3_forced_labels", {})
    for key, value in a4.items():
        if not isinstance(value, (dict, list)):
            line(key, value)

    print("\nA5  extractor robustness")
    a5 = report.get("A5_extractor_robustness", {})
    print(json.dumps(a5, ensure_ascii=False, indent=2)[:1200])

    print("\nA6  breadth of the framework inventory")
    a6 = report.get("A6_breadth", {})
    for key, value in a6.items():
        if not isinstance(value, (dict, list)):
            line(key, value)

    print("\nA7  provenance audit: deductive-only subset versus full set")
    a7 = report.get("A7_provenance_audit", {})
    for key, value in a7.items():
        if not isinstance(value, (dict, list)):
            line(key, value)
    for key in ("rank_correlation", "deductive_only", "comparison", "top_shift"):
        if key in a7:
            print(f"  {key}: {json.dumps(a7[key], ensure_ascii=False)[:700]}")

    print("\nA8  unsupervised route")
    a8 = report.get("A8_latent_structure", {})
    print(json.dumps(a8, ensure_ascii=False, indent=2)[:900])

    print("\nsections present:", sorted(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
