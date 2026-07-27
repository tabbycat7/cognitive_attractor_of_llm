"""Compare candidate extractors on the same pilot items and pick one on evidence.

Price is the least interesting column. What decides this choice is whether a
model copies a span verbatim when told to, whether it answers no when the text
is merely gesturing, and whether it behaves the same in Chinese as in English —
this corpus is roughly half each, and language is confounded with model, so an
extractor that is lax in one language would manufacture a cross-model finding.

    python -m structural_coding.tools_compare_extractors bo_qwen32 bo_glm bo_qwen235
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from structural_coding.analyze import cohen_kappa
from structural_coding.common import load_json, read_jsonl
from structural_coding.primitives import PRIMITIVES
from structural_coding.run_stage1 import STAGE1_DIR


def load_run(tag: str) -> dict[str, Any]:
    features_path = STAGE1_DIR / f"features_{tag}.jsonl"
    summary_path = STAGE1_DIR / f"summary_{tag}.json"
    if not features_path.exists():
        raise SystemExit(f"{features_path} not found")

    ids = PRIMITIVES.ids
    rows, langs, item_ids, strict, lenient = [], [], [], [], []
    truncated = 0
    for record in read_jsonl(features_path):
        primitives = record.get("primitives") or {}
        rows.append([int(bool(primitives.get(pid, False))) for pid in ids])
        langs.append(record.get("lang", "unknown"))
        item_ids.append(record["item_id"])
        verification = record.get("verification") or {}
        if verification.get("n"):
            strict.append(verification["strict_rate"])
            lenient.append(verification["lenient_rate"])
        truncated += int(bool(record.get("truncated")))

    summary = load_json(summary_path) if summary_path.exists() else {}
    return {
        "tag": tag,
        "matrix": np.asarray(rows, dtype=int),
        "langs": np.asarray(langs),
        "item_ids": item_ids,
        "strict": np.asarray(strict, dtype=float),
        "lenient": np.asarray(lenient, dtype=float),
        "truncated": truncated,
        "summary": summary,
    }


def describe(run: dict[str, Any]) -> dict[str, Any]:
    matrix, langs, summary = run["matrix"], run["langs"], run["summary"]
    usage = summary.get("usage", {})
    hit_rates = matrix.mean(axis=0) if matrix.size else np.zeros(len(PRIMITIVES.ids))

    by_language = {}
    for lang in sorted(set(langs.tolist())):
        mask = langs == lang
        if not mask.any():
            continue
        strict = run["strict"][: len(matrix)][mask[: len(run["strict"])]] if run["strict"].size else np.array([])
        by_language[lang] = {
            "n": int(mask.sum()),
            "mean_primitives": round(float(matrix[mask].sum(axis=1).mean()), 2),
            "strict_quote_rate": round(float(strict.mean()), 4) if strict.size else None,
        }

    return {
        "model": summary.get("extractor_model", "?"),
        "items": int(matrix.shape[0]),
        "complete_rate": round(summary.get("items_complete", 0) / max(matrix.shape[0], 1), 3),
        "bundle_errors": summary.get("bundle_errors", 0),
        "cost_per_item": summary.get("cost_per_item_usd"),
        "projected_full_usd": summary.get("projected_cost_full_8000_usd"),
        "mean_latency_s": usage.get("mean_latency_s"),
        "retries": usage.get("retries"),
        "failures": usage.get("failures"),
        "reasoning_tokens": usage.get("reasoning_tokens"),
        "cached_tokens": usage.get("cached_tokens"),
        "strict_quote_rate": round(float(run["strict"].mean()), 4) if run["strict"].size else None,
        "lenient_quote_rate": round(float(run["lenient"].mean()), 4) if run["lenient"].size else None,
        "quote_keep_rate": summary.get("quote_keep_rate"),
        "mean_primitives_per_item": round(float(matrix.sum(axis=1).mean()), 2) if matrix.size else 0.0,
        "hit_rate_min": round(float(hit_rates.min()), 4),
        "hit_rate_median": round(float(np.median(hit_rates)), 4),
        "hit_rate_max": round(float(hit_rates.max()), 4),
        "primitives_never_fired": int((hit_rates == 0).sum()),
        "primitives_always_fired": int((hit_rates >= 0.98).sum()),
        "truncated_items": run["truncated"],
        "by_language": by_language,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    runs = {tag: load_run(tag) for tag in args.tags}
    profiles = {tag: describe(run) for tag, run in runs.items()}

    header = (
        f"{'model':<38} {'n':>4} {'$full':>7} {'lat/s':>6} {'retry':>6} "
        f"{'strict':>7} {'prim/it':>8} {'dead':>5} {'stuck':>6}"
    )
    print(header)
    print("-" * len(header))
    for tag in args.tags:
        p = profiles[tag]
        print(
            f"{p['model'][:38]:<38} {p['items']:>4} "
            f"{p['projected_full_usd'] or 0:>7.2f} {p['mean_latency_s'] or 0:>6.1f} "
            f"{p['retries'] or 0:>6} {p['strict_quote_rate'] or 0:>7.3f} "
            f"{p['mean_primitives_per_item']:>8.1f} {p['primitives_never_fired']:>5} "
            f"{p['primitives_always_fired']:>6}"
        )

    print("\nper language (mean primitives fired / strict quote rate)")
    for tag in args.tags:
        parts = [
            f"{lang}: {info['mean_primitives']:.1f} / "
            f"{info['strict_quote_rate'] if info['strict_quote_rate'] is not None else float('nan'):.3f}"
            f" (n={info['n']})"
            for lang, info in profiles[tag]["by_language"].items()
        ]
        print(f"  {profiles[tag]['model'][:36]:<36} {'   '.join(parts)}")

    # Agreement between candidates is the strongest available signal in the
    # absence of human labels: where two independent readers disagree, the
    # primitive wording is probably the problem.
    agreement: dict[str, Any] = {}
    ids = PRIMITIVES.ids
    if len(args.tags) > 1:
        print("\npairwise agreement on shared items")
        for left, right in combinations(args.tags, 2):
            a, b = runs[left], runs[right]
            index_b = {item: i for i, item in enumerate(b["item_ids"])}
            shared = [item for item in a["item_ids"] if item in index_b]
            if not shared:
                continue
            index_a = {item: i for i, item in enumerate(a["item_ids"])}
            rows_a = np.array([a["matrix"][index_a[item]] for item in shared])
            rows_b = np.array([b["matrix"][index_b[item]] for item in shared])
            per_primitive = {
                ids[j]: cohen_kappa(rows_a[:, j], rows_b[:, j]) for j in range(len(ids))
            }
            valid = [v for v in per_primitive.values() if not np.isnan(v)]
            key = f"{left} vs {right}"
            agreement[key] = {
                "n_shared": len(shared),
                "mean_kappa": round(float(np.mean(valid)), 4) if valid else None,
                "raw_agreement": round(float(np.mean(rows_a == rows_b)), 4),
                "worst_primitives": {
                    k: round(v, 3)
                    for k, v in sorted(per_primitive.items(), key=lambda kv: kv[1])[:6]
                },
            }
            print(f"  {key:<34} mean kappa {agreement[key]['mean_kappa']}   "
                  f"raw {agreement[key]['raw_agreement']}   n={len(shared)}")

    if agreement:
        worst: dict[str, list[float]] = {}
        for stats in agreement.values():
            for primitive, kappa in stats["worst_primitives"].items():
                worst.setdefault(primitive, []).append(kappa)
        print("\nprimitives the candidates disagree on most (candidates for rewording)")
        for primitive, kappas in sorted(worst.items(), key=lambda kv: np.mean(kv[1]))[:8]:
            print(f"  {np.mean(kappas):6.3f}  {primitive}")

    output = Path(args.out) if args.out else STAGE1_DIR / "extractor_bakeoff.json"
    output.write_text(
        json.dumps({"profiles": profiles, "agreement": agreement}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n-> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
