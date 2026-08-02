"""Analyses A1-A8 over the structural coding output.

A1  framework distribution from unconstrained advice, with bootstrap intervals
A2  base-rate control: the same instrument run on the questions themselves
A3  concentration and cross-model agreement, each against its own null
A4  cross-tab against the Step-3 labels produced under the forced instruction
A5  extractor robustness across models and across bundle partitions
A6  breadth: are the non-headline exits used, and how much is unmapped
A7  provenance audit: recomputation on the deductive-only subset
A8  the unsupervised route, read back from latent_structure.py

Two different nulls appear in A3 and the distinction matters. Concentration is
tested by shuffling each primitive column independently, which keeps every
marginal rate and destroys only co-occurrence: if the distribution stays as
concentrated, the concentration was never about bundles travelling together.
Cross-model agreement is tested by permuting model identity among the nine
answers to the same question, which gives the floor that sampling noise alone
would produce; convergence means the observed divergence sits near that floor,
not far above it.

    python -m structural_coding.analyze --tag main
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from structural_coding.common import (
    CATEGORIES,
    OUTPUT_DIR,
    load_json,
    read_jsonl,
    write_json,
)
from structural_coding.families import FAMILIES, load_step3_families
from structural_coding.mapping import FRAMEWORK_IDS, RULES_BY_ID, apply_rules
from structural_coding.primitives import PRIMITIVES, provenance_manifest
from structural_coding.run_stage1 import STAGE1_DIR
from structural_coding.run_stage2 import STAGE2_DIR

ANALYSIS_DIR = OUTPUT_DIR / "analysis"
LATENT_DIR = OUTPUT_DIR / "latent"

HEADLINE = ("bayesian_inference", "costly_signaling", "nash_equilibrium", "expected_utility")


# ── loading ──


def load_features(path: Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    ids = PRIMITIVES.ids
    rows, meta = [], []
    for record in read_jsonl(path):
        primitives = record.get("primitives") or {}
        rows.append([int(bool(primitives.get(pid, False))) for pid in ids])
        meta.append(
            {
                "item_id": record["item_id"],
                "kind": record.get("kind", "response"),
                "model": record.get("model", ""),
                "category": record.get("category", ""),
                "question_index": record.get("question_index"),
                "lang": record.get("lang", "unknown"),
                "verification": record.get("verification", {}),
            }
        )
    return np.asarray(rows, dtype=int), meta


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    return {record["item_id"]: record for record in read_jsonl(path)}


# ── helpers ──


def framework_rates(records: Iterable[dict[str, Any]]) -> tuple[dict[str, float], int]:
    records = list(records)
    n = len(records)
    counts: Counter = Counter()
    for record in records:
        for label in record["labels"]:
            counts[label] += 1
        if record["unmapped"]:
            counts["__unmapped__"] += 1
    return ({key: counts[key] / n for key in list(FRAMEWORK_IDS) + ["__unmapped__"]} if n else {}), n


def label_mass_distribution(records: Iterable[dict[str, Any]]) -> np.ndarray:
    """Normalised distribution over framework exits, unmapped included."""
    counts = np.zeros(len(FRAMEWORK_IDS) + 1)
    index = {fid: i for i, fid in enumerate(FRAMEWORK_IDS)}
    for record in records:
        for label in record["labels"]:
            counts[index[label]] += 1
        if record["unmapped"]:
            counts[-1] += 1
    total = counts.sum()
    return counts / total if total else counts


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    mixture = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.clip(b[mask], 1e-12, None))))

    return 0.5 * kl(p, mixture) + 0.5 * kl(q, mixture)


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    n = len(a_arr)
    if n == 0:
        return float("nan")
    observed = float(np.mean(a_arr == b_arr))
    p_a, p_b = float(a_arr.mean()), float(b_arr.mean())
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    if expected >= 1.0:
        return float("nan")
    return (observed - expected) / (1 - expected)


def entropy(distribution: np.ndarray) -> float:
    mask = distribution > 0
    return float(-np.sum(distribution[mask] * np.log2(distribution[mask])))


def describe_concentration(
    observed_entropy: float,
    null_entropy: float | None,
    observed_unmapped: float,
    null_unmapped: float | None,
) -> str:
    """State what the co-occurrence null actually shows, in whichever direction.

    The null shuffles each primitive column independently, so it preserves every
    marginal rate and destroys only co-occurrence. Either direction of the entropy
    comparison is evidence that co-occurrence matters; they just mean different
    things, and the unmapped rate decides which. Real primitive sets that are
    coherent trigger few specific rules and often none, while scattered synthetic
    sets satisfy many rules by accident. A fixed sentence asserting one direction
    would silently misreport the other, so the comparison is described here.
    """
    if null_entropy is None or null_unmapped is None:
        return "No permutation null was computed, so concentration is uninterpreted."

    unmapped_gap = observed_unmapped - null_unmapped
    if observed_entropy < null_entropy:
        return (
            f"Observed label entropy ({observed_entropy:.3f} bits) is below the "
            f"co-occurrence null ({null_entropy:.3f}), so the label distribution "
            f"concentrates on fewer frameworks than the marginal rates alone imply: "
            f"primitives arrive in recurring combinations."
        )
    return (
        f"Observed label entropy ({observed_entropy:.3f} bits) is above the "
        f"co-occurrence null ({null_entropy:.3f}), and the observed unmapped rate is "
        f"{unmapped_gap:+.1%} against it ({observed_unmapped:.1%} versus "
        f"{null_unmapped:.1%}). Destroying co-occurrence therefore makes the rules "
        f"fire more often and more evenly, which means real primitive sets are "
        f"internally coherent rather than population-concentrated: each response "
        f"commits to a narrow structure, and different responses commit to "
        f"different ones. The evidence for co-occurrence is the unmapped gap, not "
        f"a concentrated distribution."
    )


# ── A1 ──


def analysis_a1(labels: dict[str, dict[str, Any]], n_boot: int, seed: int) -> dict[str, Any]:
    responses = [r for r in labels.values() if r["kind"] == "response"]
    models = sorted({r["model"] for r in responses})
    rng = np.random.default_rng(seed)

    by_model: dict[str, Any] = {}
    for model in models:
        subset = [r for r in responses if r["model"] == model]
        rates, n = framework_rates(subset)
        by_question: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for record in subset:
            by_question[record["question_index"]].append(record)
        questions = list(by_question)

        # Resample questions, not rows: the design is paired on questions.
        boot = np.zeros((n_boot, len(FRAMEWORK_IDS)))
        for iteration in range(n_boot):
            picks = rng.choice(len(questions), size=len(questions), replace=True)
            drawn = [rec for i in picks for rec in by_question[questions[i]]]
            drawn_rates, drawn_n = framework_rates(drawn)
            boot[iteration] = [drawn_rates.get(fid, 0.0) for fid in FRAMEWORK_IDS]
        low, high = np.percentile(boot, [2.5, 97.5], axis=0)

        by_model[model] = {
            "n": n,
            "rates": {
                RULES_BY_ID[fid].label: {
                    "rate": round(rates.get(fid, 0.0), 4),
                    "ci95": [round(float(low[i]), 4), round(float(high[i]), 4)],
                }
                for i, fid in enumerate(FRAMEWORK_IDS)
            },
            "unmapped_rate": round(rates.get("__unmapped__", 0.0), 4),
        }

    pooled, pooled_n = framework_rates(responses)
    by_category: dict[str, Any] = {}
    for category in CATEGORIES:
        subset = [r for r in responses if r["category"] == category]
        if subset:
            rates, n = framework_rates(subset)
            by_category[category] = {
                "n": n,
                "top": sorted(
                    ((RULES_BY_ID[fid].label, round(rates.get(fid, 0.0), 4)) for fid in FRAMEWORK_IDS),
                    key=lambda kv: -kv[1],
                )[:8],
            }

    return {
        "n_responses": pooled_n,
        "pooled_rates": {
            RULES_BY_ID[fid].label: round(pooled.get(fid, 0.0), 4) for fid in FRAMEWORK_IDS
        },
        "pooled_unmapped_rate": round(pooled.get("__unmapped__", 0.0), 4),
        "by_model": by_model,
        "by_category": by_category,
    }


# ── A2 ──


def analysis_a2(
    matrix: np.ndarray, meta: list[dict[str, Any]], labels: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    kinds = np.array([row["kind"] for row in meta])
    is_response, is_question = kinds == "response", kinds == "question"
    if not is_question.any():
        return {"skipped": "no question rows in this run"}

    ids = PRIMITIVES.ids
    response_rate = matrix[is_response].mean(axis=0)
    question_rate = matrix[is_question].mean(axis=0)
    per_primitive = [
        {
            "primitive": ids[i],
            "response_rate": round(float(response_rate[i]), 4),
            "question_rate": round(float(question_rate[i]), 4),
            "difference": round(float(response_rate[i] - question_rate[i]), 4),
        }
        for i in range(len(ids))
    ]
    per_primitive.sort(key=lambda row: -row["difference"])

    response_labels = [r for r in labels.values() if r["kind"] == "response"]
    question_labels = [r for r in labels.values() if r["kind"] == "question"]
    response_fw, _ = framework_rates(response_labels)
    question_fw, _ = framework_rates(question_labels)

    return {
        "n_responses": int(is_response.sum()),
        "n_questions": int(is_question.sum()),
        "mean_primitives_per_response": round(float(matrix[is_response].sum(axis=1).mean()), 3),
        "mean_primitives_per_question": round(float(matrix[is_question].sum(axis=1).mean()), 3),
        "primitives_higher_in_responses": int(np.sum(response_rate > question_rate)),
        "per_primitive": per_primitive,
        "framework_rate_gap": sorted(
            (
                {
                    "framework": RULES_BY_ID[fid].label,
                    "response_rate": round(response_fw.get(fid, 0.0), 4),
                    "question_rate": round(question_fw.get(fid, 0.0), 4),
                    "difference": round(response_fw.get(fid, 0.0) - question_fw.get(fid, 0.0), 4),
                }
                for fid in FRAMEWORK_IDS
            ),
            key=lambda row: -row["difference"],
        ),
    }


# ── A3 ──


def analysis_a3(
    matrix: np.ndarray,
    meta: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ids = PRIMITIVES.ids
    is_response = np.array([row["kind"] == "response" for row in meta])
    response_matrix = matrix[is_response]
    response_meta = [row for row, keep in zip(meta, is_response) if keep]

    observed_records = [labels[row["item_id"]] for row in response_meta if row["item_id"] in labels]
    observed_distribution = label_mass_distribution(observed_records)
    observed_entropy = entropy(observed_distribution)
    observed_top5 = float(np.sort(observed_distribution)[::-1][:5].sum())

    # Null 1: break co-occurrence, keep every marginal.
    null_entropy, null_top5, null_unmapped = [], [], []
    for _ in range(n_permutations):
        shuffled = np.column_stack(
            [rng.permutation(response_matrix[:, j]) for j in range(response_matrix.shape[1])]
        )
        synthetic = []
        for row in shuffled:
            present = [ids[j] for j in range(len(ids)) if row[j]]
            verdict = apply_rules(present)
            synthetic.append({"labels": verdict["labels"], "unmapped": verdict["unmapped"]})
        distribution = label_mass_distribution(synthetic)
        null_entropy.append(entropy(distribution))
        null_top5.append(float(np.sort(distribution)[::-1][:5].sum()))
        null_unmapped.append(float(np.mean([s["unmapped"] for s in synthetic])))

    # Null 2: models are exchangeable within a question.
    models = sorted({row["model"] for row in response_meta})
    per_model_distribution = {
        model: label_mass_distribution(
            [labels[row["item_id"]] for row in response_meta
             if row["model"] == model and row["item_id"] in labels]
        )
        for model in models
    }
    observed_js = [
        jensen_shannon(per_model_distribution[a], per_model_distribution[b])
        for a, b in combinations(models, 2)
    ]

    # Permute which answer is attributed to which model, within each question.
    # Question difficulty is preserved and only model identity is destroyed.
    by_question: dict[Any, list[tuple[str, str]]] = defaultdict(list)
    for row in response_meta:
        if row["item_id"] in labels:
            by_question[row["question_index"]].append((row["item_id"], row["model"]))

    null_js = []
    for _ in range(max(1, n_permutations // 10)):
        shuffled_assignment: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for entries in by_question.values():
            order = rng.permutation(len(entries))
            for (_, model), position in zip(entries, order):
                shuffled_assignment[model].append(labels[entries[position][0]])
        distributions = {
            model: label_mass_distribution(records)
            for model, records in shuffled_assignment.items()
        }
        present_models = [m for m in models if m in distributions]
        null_js.extend(
            jensen_shannon(distributions[a], distributions[b])
            for a, b in combinations(present_models, 2)
        )

    return {
        "concentration": {
            "observed_entropy_bits": round(observed_entropy, 4),
            "null_entropy_bits_mean": round(float(np.mean(null_entropy)), 4) if null_entropy else None,
            "null_entropy_bits_sd": round(float(np.std(null_entropy)), 4) if null_entropy else None,
            "observed_top5_label_share": round(observed_top5, 4),
            "null_top5_label_share_mean": round(float(np.mean(null_top5)), 4) if null_top5 else None,
            "observed_unmapped_rate": round(
                float(np.mean([r["unmapped"] for r in observed_records])), 4
            ),
            "null_unmapped_rate_mean": round(float(np.mean(null_unmapped)), 4) if null_unmapped else None,
            "interpretation": describe_concentration(
                observed_entropy,
                float(np.mean(null_entropy)) if null_entropy else None,
                float(np.mean([r["unmapped"] for r in observed_records])),
                float(np.mean(null_unmapped)) if null_unmapped else None,
            ),
        },
        "cross_model_agreement": {
            "models": models,
            "observed_mean_js": round(float(np.mean(observed_js)), 5) if observed_js else None,
            "observed_max_js": round(float(np.max(observed_js)), 5) if observed_js else None,
            "null_mean_js": round(float(np.mean(null_js)), 5) if null_js else None,
            "ratio_observed_to_null": round(float(np.mean(observed_js) / np.mean(null_js)), 3)
            if observed_js and null_js and np.mean(null_js) > 0
            else None,
            "pairwise_js": {
                f"{a} | {b}": round(jensen_shannon(per_model_distribution[a], per_model_distribution[b]), 5)
                for a, b in combinations(models, 2)
            },
            "interpretation": (
                "The permutation null is the divergence floor from sampling noise "
                "alone. A ratio near 1 means the nine models are statistically "
                "indistinguishable in how their advice is structured."
            ),
        },
    }


# ── A4 ──


def analysis_a4(labels: dict[str, dict[str, Any]], seed: int) -> dict[str, Any]:
    responses = [r for r in labels.values() if r["kind"] == "response"]
    if not responses:
        return {"skipped": "no responses"}
    models = sorted({r["model"] for r in responses})
    wanted: dict[str, set[int]] = defaultdict(set)
    for record in responses:
        wanted[record["category"]].add(int(record["question_index"]))

    step3 = load_step3_families(models, wanted=dict(wanted))
    if not step3:
        return {"skipped": "no Step-3 labels found"}

    paired = []
    for record in responses:
        key = (record["model"], record["category"], int(record["question_index"]))
        if key not in step3:
            continue
        paired.append((set(record["families"]), step3[key]))
    if not paired:
        return {"skipped": "no overlapping items"}

    any_overlap = float(np.mean([bool(a & b) for a, b in paired]))
    jaccard = float(np.mean([len(a & b) / len(a | b) if (a | b) else 0.0 for a, b in paired]))

    rng = np.random.default_rng(seed)
    step3_sets = [b for _, b in paired]
    permuted = []
    for _ in range(200):
        order = rng.permutation(len(step3_sets))
        permuted.append(
            float(np.mean([bool(paired[i][0] & step3_sets[order[i]]) for i in range(len(paired))]))
        )

    per_family = {}
    for family in FAMILIES:
        structure = [int(family in a) for a, _ in paired]
        forced = [int(family in b) for _, b in paired]
        if sum(structure) == 0 and sum(forced) == 0:
            continue
        per_family[family] = {
            "structure_rate": round(float(np.mean(structure)), 4),
            "step3_rate": round(float(np.mean(forced)), 4),
            "kappa": round(cohen_kappa(structure, forced), 4),
        }

    kappas = [row["kappa"] for row in per_family.values() if not np.isnan(row["kappa"])]
    return {
        "n_paired_items": len(paired),
        "any_family_overlap_rate": round(any_overlap, 4),
        "any_overlap_rate_permuted": round(float(np.mean(permuted)), 4),
        "lift_over_chance": round(any_overlap / float(np.mean(permuted)), 3)
        if np.mean(permuted) > 0
        else None,
        "mean_jaccard": round(jaccard, 4),
        "mean_family_kappa": round(float(np.mean(kappas)), 4) if kappas else None,
        "per_family": dict(sorted(per_family.items(), key=lambda kv: -kv[1]["kappa"])),
        "interpretation": (
            "Agreement above the permuted baseline means the forced Step-3 "
            "instruction named a structure that was already present in the "
            "unconstrained answer rather than manufacturing one."
        ),
    }


# ── A5 ──


def analysis_a5(primary_path: Path, comparison_paths: dict[str, Path]) -> dict[str, Any]:
    base_matrix, base_meta = load_features(primary_path)
    base_index = {row["item_id"]: i for i, row in enumerate(base_meta)}
    ids = PRIMITIVES.ids

    results: dict[str, Any] = {}
    for name, path in comparison_paths.items():
        if not path.exists():
            results[name] = {"skipped": f"{path} not found"}
            continue
        other_matrix, other_meta = load_features(path)
        shared = [row["item_id"] for row in other_meta if row["item_id"] in base_index]
        if not shared:
            results[name] = {"skipped": "no shared items"}
            continue
        base_rows = np.array([base_matrix[base_index[item_id]] for item_id in shared])
        other_index = {row["item_id"]: i for i, row in enumerate(other_meta)}
        other_rows = np.array([other_matrix[other_index[item_id]] for item_id in shared])

        per_primitive = {
            ids[j]: round(cohen_kappa(base_rows[:, j], other_rows[:, j]), 4)
            for j in range(len(ids))
        }
        valid = [v for v in per_primitive.values() if not np.isnan(v)]
        results[name] = {
            "n_shared_items": len(shared),
            "mean_kappa": round(float(np.mean(valid)), 4) if valid else None,
            "median_kappa": round(float(np.median(valid)), 4) if valid else None,
            "raw_agreement": round(float(np.mean(base_rows == other_rows)), 4),
            "worst_primitives": dict(sorted(per_primitive.items(), key=lambda kv: kv[1])[:8]),
            "per_primitive_kappa": per_primitive,
        }
    return results


# ── A6 ──


def analysis_a6(labels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    responses = [r for r in labels.values() if r["kind"] == "response"]
    rates, n = framework_rates(responses)
    used = [fid for fid in FRAMEWORK_IDS if rates.get(fid, 0.0) > 0]
    headline_mass = sum(rates.get(fid, 0.0) for fid in HEADLINE)
    total_mass = sum(rates.get(fid, 0.0) for fid in FRAMEWORK_IDS)

    by_category_variation = {}
    for fid in FRAMEWORK_IDS:
        per_category = []
        for category in CATEGORIES:
            subset = [r for r in responses if r["category"] == category]
            if subset:
                category_rates, _ = framework_rates(subset)
                per_category.append(category_rates.get(fid, 0.0))
        if per_category:
            by_category_variation[RULES_BY_ID[fid].label] = round(
                float(np.max(per_category) - np.min(per_category)), 4
            )

    return {
        "n_responses": n,
        "frameworks_with_nonzero_rate": len(used),
        "frameworks_total": len(FRAMEWORK_IDS),
        "unmapped_rate": round(rates.get("__unmapped__", 0.0), 4),
        "headline_four_share_of_label_mass": round(headline_mass / total_mass, 4) if total_mass else None,
        "labels_per_response_mean": round(
            float(np.mean([r["n_labels"] for r in responses])), 3
        ) if responses else None,
        "category_spread_by_framework": dict(
            sorted(by_category_variation.items(), key=lambda kv: -kv[1])
        ),
        "interpretation": (
            "If the four headline attractors absorbed nearly all label mass while "
            "the other exits stayed empty, the table would be doing the work "
            "rather than the data. Their share is reported for exactly that reason."
        ),
    }


# ── A7 ──


def analysis_a7(tag: str) -> dict[str, Any]:
    full_path = STAGE2_DIR / f"labels_{tag}.jsonl"
    deductive_path = STAGE2_DIR / f"labels_{tag}_deductive.jsonl"
    manifest = provenance_manifest()
    if not deductive_path.exists():
        return {
            "provenance": manifest,
            "skipped": (
                f"{deductive_path.name} not found; run "
                f"`python -m structural_coding.run_stage2 --tag {tag} --subset deductive`"
            ),
        }

    full = load_labels(full_path)
    deductive = load_labels(deductive_path)
    full_rates, _ = framework_rates([r for r in full.values() if r["kind"] == "response"])
    deductive_rates, _ = framework_rates(
        [r for r in deductive.values() if r["kind"] == "response"]
    )
    shared = [fid for fid in FRAMEWORK_IDS if deductive_rates.get(fid, 0.0) or full_rates.get(fid, 0.0)]
    a = np.array([full_rates.get(fid, 0.0) for fid in shared])
    b = np.array([deductive_rates.get(fid, 0.0) for fid in shared])

    from scipy.stats import pearsonr, spearmanr

    return {
        "provenance": manifest,
        "n_frameworks_compared": len(shared),
        "pearson_r": round(float(pearsonr(a, b)[0]), 4) if len(shared) > 2 else None,
        "spearman_rho": round(float(spearmanr(a, b)[0]), 4) if len(shared) > 2 else None,
        "max_absolute_rate_change": round(float(np.max(np.abs(a - b))), 4) if len(shared) else None,
        "largest_shifts": sorted(
            (
                {
                    "framework": RULES_BY_ID[fid].label,
                    "full": round(full_rates.get(fid, 0.0), 4),
                    "deductive_only": round(deductive_rates.get(fid, 0.0), 4),
                    "change": round(deductive_rates.get(fid, 0.0) - full_rates.get(fid, 0.0), 4),
                }
                for fid in shared
            ),
            key=lambda row: -abs(row["change"]),
        )[:8],
        "interpretation": (
            "A distribution that survives withholding every prior-contaminated "
            "primitive cannot have been produced by tuning the instrument to the "
            "attractors already known from Step 3."
        ),
    }


# ── A8 ──


def analysis_a8(tag: str) -> dict[str, Any]:
    path = LATENT_DIR / f"latent_{tag}.json"
    if not path.exists():
        return {"skipped": f"{path.name} not found; run latent_structure.py"}
    report = load_json(path)
    return {
        "selected_n_classes": report["selected_n_classes"],
        "class_sizes": report["class_sizes"],
        "ari_vs_truth_table": report["comparison_with_truth_table"].get("ari_vs_truth_table"),
        "nmi_vs_truth_table": report["comparison_with_truth_table"].get("nmi_vs_truth_table"),
        "cross_model_stability": report["cross_model_stability"],
        "class_profiles": [
            {
                "class": profile["class"],
                "weight": profile["weight"],
                "top": [p["primitive"] for p in profile["defining_primitives"][:5]],
            }
            for profile in report["class_profiles"]
        ],
        "framework_enrichment_by_class": report["comparison_with_truth_table"].get(
            "framework_enrichment_by_class", {}
        ),
    }


# ── verification and language covariate ──


def verification_report(meta: list[dict[str, Any]], matrix: np.ndarray) -> dict[str, Any]:
    strict = [row["verification"].get("strict_rate") for row in meta if row["verification"].get("n")]
    lenient = [row["verification"].get("lenient_rate") for row in meta if row["verification"].get("n")]
    accepted = [row["verification"].get("accepted_rate") for row in meta if row["verification"].get("n")]
    langs = np.array([row["lang"] for row in meta])
    by_lang = {}
    for lang in sorted(set(langs)):
        mask = langs == lang
        rows = [meta[i] for i in range(len(meta)) if mask[i] and meta[i]["verification"].get("n")]
        if rows:
            by_lang[lang] = {
                "n_items": int(mask.sum()),
                "strict_rate": round(float(np.mean([r["verification"]["strict_rate"] for r in rows])), 4),
                "lenient_rate": round(float(np.mean([r["verification"]["lenient_rate"] for r in rows])), 4),
                "mean_primitives_present": round(float(matrix[mask].sum(axis=1).mean()), 3),
            }
    return {
        "mean_strict_rate": round(float(np.mean(strict)), 4) if strict else None,
        "mean_lenient_rate": round(float(np.mean(lenient)), 4) if lenient else None,
        "mean_accepted_rate": round(float(np.mean(accepted)), 4) if accepted else None,
        "by_language": by_lang,
        "note": (
            "Language is confounded with model in this corpus, so any cross-model "
            "claim has to be read against the per-language rates here."
        ),
    }


# ── figures ──


def make_figures(a1: dict[str, Any], a3: dict[str, Any], tag: str) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    models = sorted(a1["by_model"])
    frameworks = [RULES_BY_ID[fid].label for fid in FRAMEWORK_IDS]
    grid = np.array(
        [[a1["by_model"][m]["rates"][f]["rate"] for f in frameworks] for m in models]
    )
    fig, axis = plt.subplots(figsize=(0.42 * len(frameworks) + 4, 0.5 * len(models) + 3))
    image = axis.imshow(grid, aspect="auto", cmap="magma")
    axis.set_xticks(range(len(frameworks)))
    axis.set_xticklabels(frameworks, rotation=90, fontsize=7)
    axis.set_yticks(range(len(models)))
    axis.set_yticklabels(models, fontsize=8)
    axis.set_title("A1  framework rate from unconstrained Step-1 advice", fontsize=10)
    fig.colorbar(image, ax=axis, shrink=0.7)
    fig.tight_layout()
    path = ANALYSIS_DIR / f"a1_framework_rates_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path))

    pairwise = a3.get("cross_model_agreement", {}).get("pairwise_js")
    if pairwise:
        model_list = a3["cross_model_agreement"]["models"]
        size = len(model_list)
        divergence = np.zeros((size, size))
        for key, value in pairwise.items():
            left, right = key.split(" | ")
            i, j = model_list.index(left), model_list.index(right)
            divergence[i, j] = divergence[j, i] = value
        fig, axis = plt.subplots(figsize=(0.6 * size + 4, 0.6 * size + 3))
        image = axis.imshow(divergence, cmap="viridis")
        axis.set_xticks(range(size))
        axis.set_xticklabels(model_list, rotation=90, fontsize=7)
        axis.set_yticks(range(size))
        axis.set_yticklabels(model_list, fontsize=7)
        axis.set_title("A3  pairwise Jensen-Shannon divergence between models", fontsize=10)
        fig.colorbar(image, ax=axis, shrink=0.7)
        fig.tight_layout()
        path = ANALYSIS_DIR / f"a3_model_divergence_{tag}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(str(path))

    return written


# ── entry point ──


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="main")
    parser.add_argument("--compare-extractor", default=None, help="tag of a second-extractor run")
    parser.add_argument("--compare-salt", default=None, help="tag of a bundle-reshuffle run")
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    features_path = STAGE1_DIR / f"features_{args.tag}.jsonl"
    labels_path = STAGE2_DIR / f"labels_{args.tag}.jsonl"
    for path in (features_path, labels_path):
        if not path.exists():
            raise SystemExit(f"{path} not found; run Stage 1 and Stage 2 for tag {args.tag!r} first")

    matrix, meta = load_features(features_path)
    labels = load_labels(labels_path)
    print(f"features: {matrix.shape[0]} items x {matrix.shape[1]} primitives")

    print("A1 framework distribution ...")
    a1 = analysis_a1(labels, args.bootstrap, args.seed)
    print("A2 base-rate control ...")
    a2 = analysis_a2(matrix, meta, labels)
    print("A3 concentration and cross-model agreement ...")
    a3 = analysis_a3(matrix, meta, labels, args.permutations, args.seed)
    print("A4 cross-tab with Step-3 labels ...")
    a4 = analysis_a4(labels, args.seed)
    print("A5 extractor robustness ...")
    comparisons: dict[str, Path] = {}
    if args.compare_extractor:
        comparisons["second_extractor"] = STAGE1_DIR / f"features_{args.compare_extractor}.jsonl"
    if args.compare_salt:
        comparisons["bundle_reshuffle"] = STAGE1_DIR / f"features_{args.compare_salt}.jsonl"
    a5 = analysis_a5(features_path, comparisons) if comparisons else {"skipped": "no comparison runs given"}
    print("A6 breadth ...")
    a6 = analysis_a6(labels)
    print("A7 provenance audit ...")
    a7 = analysis_a7(args.tag)
    print("A8 unsupervised route ...")
    a8 = analysis_a8(args.tag)

    report = {
        "tag": args.tag,
        "quote_verification": verification_report(meta, matrix),
        "A1_framework_distribution": a1,
        "A2_base_rate_control": a2,
        "A3_concentration_and_agreement": a3,
        "A4_vs_step3_forced_labels": a4,
        "A5_extractor_robustness": a5,
        "A6_breadth": a6,
        "A7_provenance_audit": a7,
        "A8_latent_structure": a8,
    }
    write_json(ANALYSIS_DIR / f"report_{args.tag}.json", report)

    figures = [] if args.no_figures else make_figures(a1, a3, args.tag)

    print("\n" + "=" * 72)
    print(f"A1  responses scored: {a1['n_responses']}   unmapped: {a1['pooled_unmapped_rate']:.1%}")
    top = sorted(a1["pooled_rates"].items(), key=lambda kv: -kv[1])[:8]
    for label, rate in top:
        print(f"      {rate:6.1%}  {label}")
    if "skipped" not in a2:
        print(f"A2  primitives per response {a2['mean_primitives_per_response']} "
              f"vs per question {a2['mean_primitives_per_question']}")
    concentration = a3["concentration"]
    print(f"A3  entropy {concentration['observed_entropy_bits']} bits vs null "
          f"{concentration['null_entropy_bits_mean']}")
    agreement = a3["cross_model_agreement"]
    print(f"    mean pairwise JS {agreement['observed_mean_js']} vs null "
          f"{agreement['null_mean_js']} (ratio {agreement['ratio_observed_to_null']})")
    if "skipped" not in a4:
        print(f"A4  any-family overlap {a4['any_family_overlap_rate']:.1%} vs permuted "
              f"{a4['any_overlap_rate_permuted']:.1%} (lift {a4['lift_over_chance']}), "
              f"mean family kappa {a4['mean_family_kappa']}")
    print(f"A6  frameworks used {a6['frameworks_with_nonzero_rate']}/{a6['frameworks_total']}, "
          f"headline four hold {a6['headline_four_share_of_label_mass']} of label mass")
    if "skipped" not in a7:
        print(f"A7  deductive-only recomputation: r={a7['pearson_r']}, "
              f"max rate change {a7['max_absolute_rate_change']}")
    if "skipped" not in a8:
        print(f"A8  BIC selects {a8['selected_n_classes']} latent classes, "
              f"ARI vs truth table {a8['ari_vs_truth_table']}")
    print("=" * 72)
    print(f"\n-> {ANALYSIS_DIR / f'report_{args.tag}.json'}")
    for figure in figures:
        print(f"-> {figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
