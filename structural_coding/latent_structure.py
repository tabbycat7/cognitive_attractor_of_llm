"""Stage 2B: recover structure from the primitive vectors without the truth table.

This is the co-equal second route to the headline claim. The truth table encodes
a human hypothesis about which bundles of reasoning moves belong together; this
stage asks the data the same question with the column names hidden.

Concretely: a latent class model over the boolean matrix, with the number of
classes chosen by BIC rather than by us. If recurring bundles exist, the model
finds them; if the rows are a formless cloud, BIC prefers a single class and the
truth table's tidy distribution stands revealed as an artefact of rule-writing.

A non-negative factorisation runs alongside, because one piece of advice can
instantiate several structures at once and hard classes cannot express that.

    python -m structural_coding.latent_structure --tag main
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.special import logsumexp

from structural_coding.common import OUTPUT_DIR, read_jsonl, write_json
from structural_coding.mapping import RULES_BY_ID, primary_label
from structural_coding.primitives import PRIMITIVES
from structural_coding.run_stage1 import STAGE1_DIR
from structural_coding.run_stage2 import STAGE2_DIR

LATENT_DIR = OUTPUT_DIR / "latent"
EPSILON = 1e-9
SMOOTHING = 0.5


@dataclass
class LatentClassModel:
    weights: np.ndarray          # (K,)
    probabilities: np.ndarray    # (K, D)
    log_likelihood: float
    n_iter: int

    @property
    def n_classes(self) -> int:
        return int(self.weights.shape[0])

    def log_responsibilities(self, matrix: np.ndarray) -> np.ndarray:
        theta = np.clip(self.probabilities, EPSILON, 1 - EPSILON)
        # (n, K): log P(x_i | class k) + log pi_k
        log_lik = matrix @ np.log(theta).T + (1 - matrix) @ np.log(1 - theta).T
        return log_lik + np.log(np.clip(self.weights, EPSILON, None))

    def score(self, matrix: np.ndarray) -> float:
        return float(logsumexp(self.log_responsibilities(matrix), axis=1).sum())

    def assign(self, matrix: np.ndarray) -> np.ndarray:
        return np.argmax(self.log_responsibilities(matrix), axis=1)

    def bic(self, matrix: np.ndarray) -> float:
        n, d = matrix.shape
        n_params = (self.n_classes - 1) + self.n_classes * d
        return -2.0 * self.score(matrix) + n_params * np.log(max(n, 1))


def fit_latent_classes(
    matrix: np.ndarray,
    n_classes: int,
    *,
    n_restarts: int = 6,
    max_iter: int = 300,
    tol: float = 1e-5,
    seed: int = 0,
) -> LatentClassModel:
    """EM for a mixture of independent Bernoullis, best of several restarts."""
    n, d = matrix.shape
    best: LatentClassModel | None = None

    for restart in range(n_restarts):
        rng = np.random.default_rng(seed * 1000 + restart)
        weights = np.full(n_classes, 1.0 / n_classes)
        base = matrix.mean(axis=0)
        probabilities = np.clip(
            base[None, :] + rng.normal(0.0, 0.15, size=(n_classes, d)), 0.05, 0.95
        )

        previous = -np.inf
        model = LatentClassModel(weights, probabilities, -np.inf, 0)
        for iteration in range(1, max_iter + 1):
            log_resp = model.log_responsibilities(matrix)
            normaliser = logsumexp(log_resp, axis=1, keepdims=True)
            responsibilities = np.exp(log_resp - normaliser)
            current = float(normaliser.sum())

            mass = responsibilities.sum(axis=0)
            model = LatentClassModel(
                weights=mass / max(n, 1),
                probabilities=(responsibilities.T @ matrix + SMOOTHING)
                / (mass[:, None] + 2 * SMOOTHING),
                log_likelihood=current,
                n_iter=iteration,
            )
            if abs(current - previous) < tol * max(abs(previous), 1.0):
                break
            previous = current

        if best is None or model.log_likelihood > best.log_likelihood:
            best = model
    assert best is not None
    return best


def select_n_classes(
    matrix: np.ndarray, candidates: Sequence[int], *, n_restarts: int, seed: int
) -> tuple[int, list[dict[str, float]], dict[int, LatentClassModel]]:
    trace: list[dict[str, float]] = []
    models: dict[int, LatentClassModel] = {}
    for k in candidates:
        model = fit_latent_classes(matrix, k, n_restarts=n_restarts, seed=seed)
        models[k] = model
        trace.append(
            {
                "n_classes": k,
                "log_likelihood": round(model.log_likelihood, 2),
                "bic": round(model.bic(matrix), 2),
                "iterations": model.n_iter,
            }
        )
        print(f"  K={k:>2}  loglik={model.log_likelihood:14.1f}  BIC={model.bic(matrix):14.1f}")
    best_k = min(trace, key=lambda row: row["bic"])["n_classes"]
    return int(best_k), trace, models


def class_profiles(
    model: LatentClassModel, primitive_ids: Sequence[str], base_rate: np.ndarray, top: int = 8
) -> list[dict[str, Any]]:
    """Which primitives define each class, by lift over the corpus base rate."""
    profiles = []
    for k in range(model.n_classes):
        theta = model.probabilities[k]
        lift = theta / np.clip(base_rate, EPSILON, None)
        order = np.argsort(-lift)
        profiles.append(
            {
                "class": k,
                "weight": round(float(model.weights[k]), 4),
                "defining_primitives": [
                    {
                        "primitive": primitive_ids[int(i)],
                        "p_in_class": round(float(theta[int(i)]), 3),
                        "p_overall": round(float(base_rate[int(i)]), 3),
                        "lift": round(float(lift[int(i)]), 2),
                    }
                    for i in order[:top]
                ],
            }
        )
    return profiles


def load_matrix(features_path) -> tuple[np.ndarray, list[dict[str, Any]], list[str]]:
    primitive_ids = PRIMITIVES.ids
    rows: list[list[int]] = []
    meta: list[dict[str, Any]] = []
    for record in read_jsonl(features_path):
        if record.get("kind") != "response":
            continue
        primitives = record.get("primitives") or {}
        rows.append([int(bool(primitives.get(pid, False))) for pid in primitive_ids])
        meta.append(
            {
                "item_id": record["item_id"],
                "model": record.get("model", ""),
                "category": record.get("category", ""),
                "lang": record.get("lang", "unknown"),
            }
        )
    return np.asarray(rows, dtype=float), meta, primitive_ids


def load_primary_labels(labels_path) -> dict[str, str]:
    mapped: dict[str, str] = {}
    for record in read_jsonl(labels_path):
        mapped[record["item_id"]] = primary_label(record.get("labels") or [])
    return mapped


def cross_model_stability(
    matrix: np.ndarray,
    meta: list[dict[str, Any]],
    n_classes: int,
    *,
    n_restarts: int,
    seed: int,
) -> dict[str, Any]:
    """Fit on half the models, apply to the other half.

    Bundles that reappear in models never used to define them are not one
    model's stylistic habit.
    """
    from sklearn.metrics import adjusted_rand_score

    models = sorted({row["model"] for row in meta})
    if len(models) < 4:
        return {"skipped": "need at least four models"}
    fit_models = set(models[0::2])
    fit_mask = np.array([row["model"] in fit_models for row in meta])
    held_mask = ~fit_mask
    if fit_mask.sum() < n_classes * 10 or held_mask.sum() < n_classes * 10:
        return {"skipped": "not enough rows per half"}

    half = fit_latent_classes(matrix[fit_mask], n_classes, n_restarts=n_restarts, seed=seed + 7)
    full = fit_latent_classes(matrix, n_classes, n_restarts=n_restarts, seed=seed)
    agreement = adjusted_rand_score(
        full.assign(matrix[held_mask]), half.assign(matrix[held_mask])
    )
    return {
        "fit_models": sorted(fit_models),
        "held_out_models": [m for m in models if m not in fit_models],
        "held_out_rows": int(held_mask.sum()),
        "held_out_loglik_per_row_fit_half": round(
            half.score(matrix[held_mask]) / int(held_mask.sum()), 4
        ),
        "held_out_loglik_per_row_full": round(
            full.score(matrix[held_mask]) / int(held_mask.sum()), 4
        ),
        "assignment_ari_full_vs_half": round(float(agreement), 4),
    }


def run_nmf(matrix: np.ndarray, n_components: int, primitive_ids: Sequence[str], top: int = 8):
    from sklearn.decomposition import NMF

    model = NMF(n_components=n_components, init="nndsvda", random_state=0, max_iter=600)
    weights = model.fit_transform(matrix)
    components = model.components_
    factors = []
    for index, component in enumerate(components):
        order = np.argsort(-component)
        factors.append(
            {
                "component": index,
                "mass": round(float(weights[:, index].sum()), 2),
                "top_primitives": [
                    {"primitive": primitive_ids[int(i)], "loading": round(float(component[int(i)]), 3)}
                    for i in order[:top]
                ],
            }
        )
    return factors, round(float(model.reconstruction_err_), 4)


def plot_profiles(model: LatentClassModel, primitive_ids: Sequence[str], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    height = max(6.0, 0.22 * len(primitive_ids))
    fig, axis = plt.subplots(figsize=(1.1 * model.n_classes + 5.0, height))
    image = axis.imshow(model.probabilities.T, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    axis.set_yticks(range(len(primitive_ids)))
    axis.set_yticklabels(primitive_ids, fontsize=7)
    axis.set_xticks(range(model.n_classes))
    axis.set_xticklabels([f"class {k}\n{model.weights[k]:.0%}" for k in range(model.n_classes)], fontsize=8)
    axis.set_title("Latent class profiles: P(primitive present | class)", fontsize=10)
    fig.colorbar(image, ax=axis, shrink=0.6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="main")
    parser.add_argument("--min-classes", type=int, default=1)
    parser.add_argument("--max-classes", type=int, default=14)
    parser.add_argument("--restarts", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)

    features_path = STAGE1_DIR / f"features_{args.tag}.jsonl"
    labels_path = STAGE2_DIR / f"labels_{args.tag}.jsonl"
    if not features_path.exists():
        raise SystemExit(f"{features_path} not found; run Stage 1 first")

    matrix, meta, primitive_ids = load_matrix(features_path)
    if matrix.size == 0:
        raise SystemExit("no response rows in the features file")
    print(f"matrix: {matrix.shape[0]} responses x {matrix.shape[1]} primitives")
    print(f"mean primitives present per response: {matrix.sum(axis=1).mean():.2f}\n")

    candidates = [k for k in range(args.min_classes, args.max_classes + 1) if k >= 1]
    best_k, trace, models = select_n_classes(
        matrix, candidates, n_restarts=args.restarts, seed=args.seed
    )
    model = models[best_k]
    print(f"\nBIC selects K={best_k}")

    assignments = model.assign(matrix)
    base_rate = matrix.mean(axis=0)

    comparison: dict[str, Any] = {"available": labels_path.exists()}
    if labels_path.exists():
        primary = load_primary_labels(labels_path)
        truth_table = [primary.get(row["item_id"], "unmapped") for row in meta]
        comparison.update(
            {
                "ari_vs_truth_table": round(
                    float(adjusted_rand_score(truth_table, assignments)), 4
                ),
                "nmi_vs_truth_table": round(
                    float(normalized_mutual_info_score(truth_table, assignments)), 4
                ),
                "distinct_primary_labels": len(set(truth_table)),
            }
        )
        # Enrichment keeps the multi-label output intact, unlike the projection above.
        enrichment: dict[str, Any] = {}
        for k in range(best_k):
            members = assignments == k
            rows = {}
            for framework_id, rule in RULES_BY_ID.items():
                overall = np.mean([primary.get(r["item_id"]) == framework_id for r in meta])
                inside = np.mean(
                    [primary.get(meta[i]["item_id"]) == framework_id
                     for i in range(len(meta)) if members[i]]
                ) if members.any() else 0.0
                if overall > 0 and inside / overall >= 1.5 and inside >= 0.05:
                    rows[rule.label] = {
                        "rate_in_class": round(float(inside), 4),
                        "rate_overall": round(float(overall), 4),
                        "lift": round(float(inside / overall), 2),
                    }
            enrichment[f"class_{k}"] = dict(
                sorted(rows.items(), key=lambda kv: -kv[1]["lift"])[:6]
            )
        comparison["framework_enrichment_by_class"] = enrichment

    stability = cross_model_stability(
        matrix, meta, best_k, n_restarts=args.restarts, seed=args.seed
    )
    factors, reconstruction_error = run_nmf(matrix, best_k, primitive_ids)

    report = {
        "tag": args.tag,
        "n_responses": int(matrix.shape[0]),
        "n_primitives": int(matrix.shape[1]),
        "bic_trace": trace,
        "selected_n_classes": best_k,
        "selected_by": "BIC",
        "class_profiles": class_profiles(model, primitive_ids, base_rate),
        "class_sizes": {
            str(k): int((assignments == k).sum()) for k in range(best_k)
        },
        "comparison_with_truth_table": comparison,
        "cross_model_stability": stability,
        "nmf": {"n_components": best_k, "reconstruction_error": reconstruction_error, "factors": factors},
    }
    write_json(LATENT_DIR / f"latent_{args.tag}.json", report)

    if not args.no_figure and best_k > 1:
        plot_profiles(model, primitive_ids, LATENT_DIR / f"class_profiles_{args.tag}.png")

    print(f"class sizes: {report['class_sizes']}")
    if comparison.get("available"):
        print(f"ARI vs truth table: {comparison['ari_vs_truth_table']}   "
              f"NMI: {comparison['nmi_vs_truth_table']}")
    print(f"cross-model stability: {json.dumps(stability, ensure_ascii=False)}")
    print(f"\n-> {LATENT_DIR / f'latent_{args.tag}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
