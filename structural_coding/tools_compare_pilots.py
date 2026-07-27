"""Compare Stage-1 pilot runs side by side to choose an extractor.

Cost and latency come straight from the run summaries. The columns that decide the
choice are about evidence quality: how often a claimed quote survives verbatim
verification, whether the hit rate sits in a plausible band rather than at either
degenerate extreme, and how far two candidates agree on the same documents. A
candidate that agrees with the others is measuring the same thing they are; one
that stands alone is either better or broken, and only quote fidelity tells which.

    python -m structural_coding.tools_compare_pilots
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from itertools import combinations

from structural_coding.common import read_jsonl
from structural_coding.primitives import PRIMITIVE_IDS
from structural_coding.run_stage1 import STAGE1_DIR

N_PRIMITIVES = len(PRIMITIVE_IDS)


def load_runs(tags: list[str] | None) -> list[dict]:
    runs = []
    for summary_path in sorted(STAGE1_DIR.glob("summary_*.json")):
        tag = summary_path.stem[len("summary_"):]
        if tags and tag not in tags:
            continue
        records_path = STAGE1_DIR / f"features_{tag}.jsonl"
        runs.append(
            {
                "tag": tag,
                "summary": json.loads(summary_path.read_text(encoding="utf-8")),
                "records": list(read_jsonl(records_path)) if records_path.exists() else [],
            }
        )
    return runs


def describe(run: dict) -> dict:
    summary, records = run["summary"], run["records"]
    usage = summary.get("usage", {})
    complete = [r for r in records if r.get("complete")]
    scored = complete or records

    hit_counts = [sum(1 for v in r["primitives"].values() if v) for r in scored]
    per_primitive = Counter()
    status = Counter()
    for record in scored:
        per_primitive.update(pid for pid, value in record["primitives"].items() if value)
        status.update(record.get("quote_status", {}).values())

    claimed = status["strict"] + status["lenient"] + status["unverified"] + status["too_short"]
    return {
        "tag": run["tag"],
        "model": summary.get("extractor_model", "?"),
        "records": len(records),
        "complete": len(complete),
        "hits_mean": statistics.mean(hit_counts) if hit_counts else 0.0,
        "hits_sd": statistics.pstdev(hit_counts) if len(hit_counts) > 1 else 0.0,
        "quote_keep": summary.get("quote_keep_rate") or 0.0,
        "strict_share": (status["strict"] / claimed) if claimed else 0.0,
        "dead": N_PRIMITIVES - len(per_primitive),
        "saturated": sum(1 for pid in per_primitive if per_primitive[pid] == len(scored)),
        "missing_per_item": (
            sum(len(r.get("bundle_errors") or []) for r in records) / max(len(records), 1)
        ),
        "latency": usage.get("mean_latency_s") or 0.0,
        "cached_share": (
            usage.get("cached_tokens", 0) / max(usage.get("prompt_tokens", 1), 1)
        ),
        "cost_full": summary.get("projected_cost_full_8000_usd") or 0.0,
    }


def agreement(run_a: dict, run_b: dict) -> dict | None:
    """Cohen's kappa over primitive judgments on documents both runs completed."""
    by_id_a = {r["item_id"]: r for r in run_a["records"] if r.get("complete")}
    by_id_b = {r["item_id"]: r for r in run_b["records"] if r.get("complete")}
    shared = sorted(set(by_id_a) & set(by_id_b))
    if not shared:
        return None

    both = neither = only_a = only_b = 0
    for item_id in shared:
        va, vb = by_id_a[item_id]["primitives"], by_id_b[item_id]["primitives"]
        for pid in set(va) & set(vb):
            a, b = bool(va[pid]), bool(vb[pid])
            if a and b:
                both += 1
            elif a:
                only_a += 1
            elif b:
                only_b += 1
            else:
                neither += 1

    total = both + neither + only_a + only_b
    if not total:
        return None
    observed = (both + neither) / total
    p_a, p_b = (both + only_a) / total, (both + only_b) / total
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 0.0
    union = both + only_a + only_b
    return {
        "n_docs": len(shared),
        "kappa": kappa,
        "jaccard": both / union if union else 0.0,
        "rate_a": p_a,
        "rate_b": p_b,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tags", nargs="*", help="restrict to these run tags")
    args = parser.parse_args(argv)

    runs = load_runs(args.tags)
    if not runs:
        print("no pilot summaries found under", STAGE1_DIR)
        return 1

    rows = [describe(r) for r in runs]
    print(f"{len(rows)} pilot runs, {N_PRIMITIVES} primitives per document\n")
    header = (
        f"{'model':<30} {'done':>7} {'hits/doc':>10} {'quote ok':>9} {'strict':>7} "
        f"{'dead':>5} {'sat':>4} {'miss':>5} {'lat/s':>6} {'cache':>6} {'$full':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in sorted(rows, key=lambda r: r["cost_full"]):
        print(
            f"{row['model'][:30]:<30} {row['complete']:>3}/{row['records']:<3} "
            f"{row['hits_mean']:>6.1f}+-{row['hits_sd']:<2.1f} {row['quote_keep']:>8.1%} "
            f"{row['strict_share']:>7.1%} {row['dead']:>5} {row['saturated']:>4} "
            f"{row['missing_per_item']:>5.1f} {row['latency']:>6.1f} "
            f"{row['cached_share']:>5.0%} {row['cost_full']:>7.1f}"
        )

    by_tag = {r["tag"]: r for r in runs}
    label = {r["tag"]: r["model"] for r in rows}

    retest, cross = [], []
    for tag_a, tag_b in combinations(sorted(by_tag), 2):
        stats = agreement(by_tag[tag_a], by_tag[tag_b])
        if stats is None:
            continue
        stats["pair"] = (tag_a, tag_b)
        (retest if label[tag_a] == label[tag_b] else cross).append(stats)

    def show(stats: dict) -> None:
        tag_a, tag_b = stats["pair"]
        same = label[tag_a] == label[tag_b]
        name = label[tag_a] if same else f"{label[tag_a]} vs {label[tag_b]}"
        print(
            f"  kappa={stats['kappa']:>5.2f}  jaccard={stats['jaccard']:>4.2f}  "
            f"n={stats['n_docs']:>3}  rates {stats['rate_a']:>5.1%}/{stats['rate_b']:>5.1%}  {name}"
        )

    # A model that disagrees with itself across a bundle reshuffle is noisy; one that
    # repeats itself but differs from the others is reading the text differently. The
    # two look identical in a cross-model table, so test-retest comes first.
    if retest:
        print("\ntest-retest: same model, reshuffled bundles")
        for stats in sorted(retest, key=lambda s: -s["kappa"]):
            show(stats)
    else:
        print("\ntest-retest: none available; re-run a model with --salt 1 to measure it")

    print("\ncross-model agreement on documents both runs completed")
    for stats in sorted(cross, key=lambda s: -s["kappa"]):
        show(stats)

    print(
        "\ndead = primitives never once true; sat = true on every document; "
        "miss = unanswered probes per document.\nBoth extremes carry no information. "
        "A quote pass rate under ~0.8 means the model is inventing evidence."
    )
    if retest:
        ceiling = max(s["kappa"] for s in retest)
        print(
            f"\nTest-retest sets the ceiling on cross-model agreement: no pair can agree "
            f"more than\nthe noisier of its two members repeats itself. The best "
            f"self-agreement here is {ceiling:.2f}."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
