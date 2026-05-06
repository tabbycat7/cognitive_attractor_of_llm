"""Visualize TCAV experiment results.

Generates:
1. Probe accuracy per layer  (bar chart)
2. TCAV score distributions   (box plot)
3. t-SNE scatter               (2-D projection of train activations)
4. CAV projection heatmap      (train: ``<train-heatmap-dir>/{model}_cav_heatmap.<fmt>``;
                                 test: ``cav_heatmap_test.<fmt>`` in ``output_dir``)

All figures default to **PDF** (vector); use ``--format png`` for raster output.

Usage (standalone):
    python -m tcav.visualize \
        --activations-dir ./outputs/activations \
        --probes-dir ./outputs/probes \
        --eval-dir ./outputs/eval \
        --output-dir ./outputs/figures

One-shot plots for all preset runs (``outputs_bayes``, ``outputs_eut``, ``outputs_nash``,
``outputs_signal`` under the TCAV project root), saved under ``<tcav-root>/figures/<run>/``::

    python -m tcav.visualize --plot-all-saved
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Mitigate Windows threadpoolctl / BLAS issues during sklearn neighbor search (t-SNE).
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "font.size": 20,
    "axes.labelsize": 30,
    "axes.titlesize": 30,
    "xtick.labelsize": 25,
    "ytick.labelsize": 25,
    "legend.fontsize": 18,
})

TIMES_NEW_ROMAN = FontProperties(family="Times New Roman", size=22)

# CAV heatmap-only typography (larger than global rcParams).
HEATMAP_LABEL_PT = 58
HEATMAP_TICK_PT = 54
HEATMAP_FONT_LABEL = FontProperties(family="Times New Roman", size=HEATMAP_LABEL_PT)
HEATMAP_FONT_TICK = FontProperties(family="Times New Roman", size=HEATMAP_TICK_PT)

# Directory that contains ``tcav/`` (i.e. the TCAV checkout with ``outputs_*`` folders).
TCAV_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Preset data roots (relative to ``TCAV_PROJECT_ROOT``) → subfolder under ``figures/``.
PLOT_ALL_SAVED_RUNS: tuple[tuple[str, str], ...] = (
    ("outputs_bayes", "bayes"),
    ("outputs_eut", "eut"),
    ("outputs_nash", "nash"),
    ("outputs_signal", "signal"),
)

# CAV heatmaps: at most this many positive and this many negative columns (faster, readable).
HEATMAP_MAX_SAMPLES_PER_CLASS = 200

# Training-set CAV heatmaps go under this folder name (see ``infer_model_tag`` for filenames).
TRAIN_HEATMAP_SUBDIR_NAME = "cav_heatmap_train"

DEFAULT_FIGURE_FORMAT = "pdf"
_VALID_FIGURE_FORMATS = frozenset({"pdf", "png"})


def _save_figure(fig: plt.Figure, output_path: Path, figure_format: str) -> Path:
    """Write ``fig`` to ``output_path`` with extension ``.{figure_format}``."""
    fmt = figure_format.lower()
    if fmt not in _VALID_FIGURE_FORMATS:
        raise ValueError(f"figure_format must be one of {_VALID_FIGURE_FORMATS}, got {figure_format!r}")
    path = output_path.with_suffix(f".{fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=fmt)
    return path


def infer_model_tag(figures_dir: str | Path) -> str:
    """Short tag for filenames, e.g. ``outputs_bayes/figures`` → ``bayes``."""
    parent = Path(figures_dir).resolve().parent.name
    if parent.startswith("outputs_"):
        return parent[len("outputs_") :]
    return parent or "model"


def plot_probe_accuracy(
    probes_dir: str | Path,
    output_dir: str | Path,
    figure_format: str = DEFAULT_FIGURE_FORMAT,
) -> None:
    """Bar chart: cross-validated probe accuracy for each layer."""
    probes_dir = Path(probes_dir)
    summary = json.loads((probes_dir / "summary.json").read_text("utf-8"))

    layers = [d["layer_idx"] for d in summary]
    means = [d["accuracy_mean"] for d in summary]
    stds = [d["accuracy_std"] for d in summary]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(layers)), means, yerr=stds, capsize=4,
                  color="#4C72B0", edgecolor="white", alpha=0.85)

    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([f"L{l}" for l in layers])
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("5-Fold CV Accuracy")
    ax.axhline(0.5, ls="--", color="grey", alpha=0.6, label="chance level")
    ax.set_ylim(0.3, 1.05)
    ax.legend()

    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{m:.2f}", ha="center", va="bottom", fontsize=16)

    fig.tight_layout()
    out = _save_figure(fig, Path(output_dir) / "probe_accuracy", figure_format)
    plt.close(fig)
    print(f"[viz] Saved {out}")


def plot_tcav_scores(
    eval_dir: str | Path,
    output_dir: str | Path,
    figure_format: str = DEFAULT_FIGURE_FORMAT,
) -> None:
    """Box plot: TCAV score distributions (positive vs negative) per layer."""
    eval_dir = Path(eval_dir)
    summary = json.loads((eval_dir / "eval_summary.json").read_text("utf-8"))

    layers = [d["layer_idx"] for d in summary]
    fig, ax = plt.subplots(figsize=(14, 6))

    positions_pos = []
    positions_neg = []
    data_pos = []
    data_neg = []

    for i, d in enumerate(summary):
        npz = np.load(eval_dir / f"scores_layer_{d['layer_idx']}.npz")
        data_pos.append(npz["scores_pos"])
        data_neg.append(npz["scores_neg"])
        positions_pos.append(i * 3)
        positions_neg.append(i * 3 + 1)

    bp_pos = ax.boxplot(data_pos, positions=positions_pos, widths=0.8,
                        patch_artist=True, showmeans=True)
    bp_neg = ax.boxplot(data_neg, positions=positions_neg, widths=0.8,
                        patch_artist=True, showmeans=True)

    for box in bp_pos["boxes"]:
        box.set_facecolor("#E07B54")
        box.set_alpha(0.8)
    for box in bp_neg["boxes"]:
        box.set_facecolor("#4C72B0")
        box.set_alpha(0.8)

    for i, d in enumerate(summary):
        if d["significant_p005"]:
            y_max = max(
                max(data_pos[i]) if len(data_pos[i]) else 0,
                max(data_neg[i]) if len(data_neg[i]) else 0,
            )
            ax.text(i * 3 + 0.5, y_max + 0.02, "*",
                    ha="center", fontsize=24, fontweight="bold", color="red")

    tick_positions = [i * 3 + 0.5 for i in range(len(layers))]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([f"L{l}" for l in layers])
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("TCAV score (L2-norm act · CAV, ≈ cosine)")
    ax.legend([bp_pos["boxes"][0], bp_neg["boxes"][0]],
              ["Positive (+)", "Negative (−)"], loc="upper left")

    fig.tight_layout()
    out = _save_figure(fig, Path(output_dir) / "tcav_scores", figure_format)
    plt.close(fig)
    print(f"[viz] Saved {out}")


def plot_tsne(
    activations_dir: str | Path,
    output_dir: str | Path,
    layer_idx: int | None = None,
    figure_format: str = DEFAULT_FIGURE_FORMAT,
) -> None:
    """2-D t-SNE visualisation of training activations (pos vs neg)."""
    from sklearn.manifold import TSNE

    activations_dir = Path(activations_dir)
    from tcav.extract import ActivationExtractor
    pos_acts = ActivationExtractor.load(activations_dir / "positive")
    neg_acts = ActivationExtractor.load(activations_dir / "negative")

    common = sorted(set(pos_acts) & set(neg_acts))
    if not common:
        print("[viz] No common layers found for t-SNE; skipping.")
        return

    if layer_idx is not None and layer_idx in common:
        target_layers = [layer_idx]
    else:
        target_layers = [common[len(common) // 2]]

    for idx in target_layers:
        X = np.concatenate([pos_acts[idx], neg_acts[idx]], axis=0).astype(np.float32)
        y = np.array(
            [1] * len(pos_acts[idx]) + [0] * len(neg_acts[idx]),
            dtype=np.int32,
        )

        perplexity = min(30, len(X) - 1)
        tsne_kw: dict = dict(
            n_components=2,
            perplexity=perplexity,
            random_state=42,
            init="pca",
            learning_rate="auto",
        )
        try:
            tsne = TSNE(**tsne_kw, n_jobs=1)
        except TypeError:
            tsne = TSNE(**tsne_kw)
        try:
            X_2d = tsne.fit_transform(X)
        except Exception as exc:
            print(f"[viz] t-SNE failed for layer {idx} ({exc!r}); skipping.")
            continue

        fig, ax = plt.subplots(figsize=(10, 8))
        for label, name, colour, marker in [
            (1, "Positive (+)", "#E07B54", "o"),
            (0, "Negative (−)", "#4C72B0", "s"),
        ]:
            mask = y == label
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                       c=colour, marker=marker, s=80, alpha=0.75,
                       edgecolors="white", linewidths=0.5, label=name)

        ax.legend()
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")

        fig.tight_layout()
        out = _save_figure(fig, Path(output_dir) / f"tsne_layer_{idx}", figure_format)
        plt.close(fig)
        print(f"[viz] Saved {out}")


def plot_layer_heatmap(
    activations_dir: str | Path,
    probes_dir: str | Path,
    train_heatmap_dir: str | Path,
    model_tag: str,
    figure_format: str = DEFAULT_FIGURE_FORMAT,
) -> None:
    """Heatmap: L2-normalized activation · CAV across layers (cap per class: ``HEATMAP_MAX_SAMPLES_PER_CLASS``).

    Saved as ``{train_heatmap_dir}/{model_tag}_cav_heatmap.<fmt>`` (training set only).
    """
    from tcav.evaluate import compute_tcav_scores
    from tcav.extract import ActivationExtractor

    activations_dir = Path(activations_dir)
    probes_dir = Path(probes_dir)
    pos_acts = ActivationExtractor.load(activations_dir / "positive")
    neg_acts = ActivationExtractor.load(activations_dir / "negative")
    common = sorted(set(pos_acts) & set(neg_acts))

    cap = HEATMAP_MAX_SAMPLES_PER_CLASS
    n_pos = min(cap, len(pos_acts[common[0]]))
    n_neg = min(cap, len(neg_acts[common[0]]))

    all_scores = []
    layer_labels = []
    for idx in common:
        cav_path = probes_dir / f"cav_layer_{idx}.npy"
        if not cav_path.exists():
            continue
        cav = np.load(cav_path)
        X = np.concatenate(
            [pos_acts[idx][:n_pos], neg_acts[idx][:n_neg]],
            axis=0,
        )
        scores = compute_tcav_scores(X, cav)
        all_scores.append(scores)
        layer_labels.append(f"L{idx}")

    if not all_scores:
        return
    mat = np.array(all_scores)  # (n_layers, n_samples)

    import matplotlib.ticker as ticker
    fig, ax = plt.subplots(figsize=(22, 12))
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r",
                   vmin=-np.abs(mat).max(), vmax=np.abs(mat).max())
    
    step_y = max(1, len(layer_labels) // 10)
    ax.set_yticks(range(0, len(layer_labels), step_y))
    ax.set_yticklabels([layer_labels[i] for i in range(0, len(layer_labels), step_y)])
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.tick_params(axis="both", which="major", labelsize=HEATMAP_TICK_PT)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontproperties(HEATMAP_FONT_TICK)
    
    ax.axvline(n_pos - 0.5, color="black", ls="--", lw=2.0)
    ax.set_xlabel("Samples  (left: positive | right: negative)", fontproperties=HEATMAP_FONT_LABEL)
    ax.set_ylabel("Layer", fontproperties=HEATMAP_FONT_LABEL)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04, label="Normalized CAV projection")
    cbar.ax.yaxis.label.set_fontproperties(HEATMAP_FONT_LABEL)
    cbar.ax.tick_params(labelsize=HEATMAP_TICK_PT)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontproperties(HEATMAP_FONT_TICK)
    fig.tight_layout()

    safe_tag = model_tag.replace("/", "_").replace("\\", "_") or "model"
    out = _save_figure(fig, Path(train_heatmap_dir) / f"{safe_tag}_cav_heatmap", figure_format)
    plt.close(fig)
    print(f"[viz] Saved {out}")


def plot_test_cav_heatmap(
    activations_dir: str | Path,
    probes_dir: str | Path,
    output_dir: str | Path,
    figure_format: str = DEFAULT_FIGURE_FORMAT,
) -> None:
    """Same layout as train heatmap, but for **test** activations and ``labels.npy``.

    Columns: up to ``HEATMAP_MAX_SAMPLES_PER_CLASS`` samples with ``label==1``, then up to
    the same count with ``label==0`` (reordered). Vertical dashed line separates the two
    groups when both are non-empty.
    """
    from tcav.evaluate import compute_tcav_scores
    from tcav.extract import ActivationExtractor

    activations_dir = Path(activations_dir)
    probes_dir = Path(probes_dir)
    test_dir = activations_dir / "test"
    labels_path = test_dir / "labels.npy"

    if not labels_path.is_file():
        print("[viz] No activations/test/labels.npy; skipping test CAV heatmap.")
        return

    labels = np.load(labels_path).astype(np.int64)
    test_acts = ActivationExtractor.load(test_dir)
    if not test_acts:
        print("[viz] No test layer activations; skipping test CAV heatmap.")
        return

    # label 1 first, then label 0 (same left/right convention as train heatmap)
    order = np.argsort(-labels, kind="stable")
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))

    cap = HEATMAP_MAX_SAMPLES_PER_CLASS
    sel_pos = min(n_pos, cap)
    sel_neg = min(n_neg, cap)
    subset_order = np.concatenate(
        [order[:sel_pos], order[n_pos : n_pos + sel_neg]],
    )

    all_scores: list[np.ndarray] = []
    layer_labels: list[str] = []
    for idx in sorted(test_acts):
        cav_path = probes_dir / f"cav_layer_{idx}.npy"
        if not cav_path.exists():
            continue
        cav = np.load(cav_path)
        X = test_acts[idx][subset_order]
        all_scores.append(compute_tcav_scores(X, cav))
        layer_labels.append(f"L{idx}")

    if not all_scores:
        print("[viz] No matching CAV files for test layers; skipping test CAV heatmap.")
        return

    mat = np.array(all_scores)

    import matplotlib.ticker as ticker
    fig, ax = plt.subplots(figsize=(22, 12))
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r",
                   vmin=-np.abs(mat).max(), vmax=np.abs(mat).max())
    
    step_y = max(1, len(layer_labels) // 10)
    ax.set_yticks(range(0, len(layer_labels), step_y))
    ax.set_yticklabels([layer_labels[i] for i in range(0, len(layer_labels), step_y)])
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.tick_params(axis="both", which="major", labelsize=HEATMAP_TICK_PT)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontproperties(HEATMAP_FONT_TICK)
    
    if sel_pos > 0 and sel_neg > 0:
        ax.axvline(sel_pos - 0.5, color="black", ls="--", lw=2.0)
    ax.set_xlabel("Test samples  (left: label=1 | right: label=0)", fontproperties=HEATMAP_FONT_LABEL)
    ax.set_ylabel("Layer", fontproperties=HEATMAP_FONT_LABEL)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04, label="L2-norm activation · CAV")
    cbar.ax.yaxis.label.set_fontproperties(HEATMAP_FONT_LABEL)
    cbar.ax.tick_params(labelsize=HEATMAP_TICK_PT)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontproperties(HEATMAP_FONT_TICK)
    fig.tight_layout()

    out = _save_figure(fig, Path(output_dir) / "cav_heatmap_test", figure_format)
    plt.close(fig)
    print(f"[viz] Saved {out}")


def generate_all(
    activations_dir: str | Path,
    probes_dir: str | Path,
    eval_dir: str | Path,
    output_dir: str | Path,
    tsne_layer: int | None = None,
    model_tag: str | None = None,
    train_heatmap_dir: str | Path | None = None,
    figure_format: str = DEFAULT_FIGURE_FORMAT,
) -> None:
    """Generate all plots.

    Training CAV heatmap is written under ``train_heatmap_dir`` (default:
    ``<output_dir>/cav_heatmap_train``) as ``{model_tag}_cav_heatmap.<fmt>``.
    """
    out = Path(output_dir)
    tag = model_tag if model_tag is not None else infer_model_tag(out)
    hm_dir = Path(train_heatmap_dir) if train_heatmap_dir is not None else (
        out / TRAIN_HEATMAP_SUBDIR_NAME
    )
    plot_probe_accuracy(probes_dir, output_dir, figure_format=figure_format)
    plot_tcav_scores(eval_dir, output_dir, figure_format=figure_format)
    plot_tsne(activations_dir, output_dir, layer_idx=tsne_layer, figure_format=figure_format)
    plot_layer_heatmap(activations_dir, probes_dir, hm_dir, tag, figure_format=figure_format)
    plot_test_cav_heatmap(activations_dir, probes_dir, output_dir, figure_format=figure_format)


def plot_all_saved(
    tcav_root: Path | None = None,
    figures_root: Path | None = None,
    tsne_layer: int | None = None,
    figure_format: str = DEFAULT_FIGURE_FORMAT,
) -> None:
    """Plot every preset run that has ``activations``, ``probes``, and ``eval`` on disk.

    Output layout: ``<figures_root>/<run_slug>/`` (default ``<tcav-root>/figures/...``).
    """
    root = Path(tcav_root) if tcav_root is not None else TCAV_PROJECT_ROOT
    fig_root = Path(figures_root) if figures_root is not None else (root / "figures")
    train_hm_root = fig_root / TRAIN_HEATMAP_SUBDIR_NAME

    for data_dir_name, run_slug in PLOT_ALL_SAVED_RUNS:
        base = root / data_dir_name
        act = base / "activations"
        probes = base / "probes"
        ev = base / "eval"
        summary = probes / "summary.json"
        eval_summary = ev / "eval_summary.json"
        if not act.is_dir() or not probes.is_dir() or not ev.is_dir():
            print(f"[viz] Skip {data_dir_name}: missing activations/probes/eval under {base}")
            continue
        if not summary.is_file():
            print(f"[viz] Skip {data_dir_name}: no {summary}")
            continue
        if not eval_summary.is_file():
            print(f"[viz] Skip {data_dir_name}: no {eval_summary}")
            continue

        out_dir = fig_root / run_slug
        print(f"[viz] Plotting {base} -> {out_dir}")
        generate_all(
            act,
            probes,
            ev,
            out_dir,
            tsne_layer=tsne_layer,
            model_tag=run_slug,
            train_heatmap_dir=train_hm_root,
            figure_format=figure_format,
        )


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize TCAV results.")
    parser.add_argument(
        "--plot-all-saved",
        action="store_true",
        help="Plot outputs_bayes, outputs_eut, outputs_nash, outputs_signal under "
             "--tcav-root; other plots under --figures-root/<run>/; training CAV heatmaps "
             f"under --figures-root/{TRAIN_HEATMAP_SUBDIR_NAME}/{{bayes,eut,...}}_cav_heatmap.<fmt>",
    )
    parser.add_argument(
        "--tcav-root",
        type=Path,
        default=None,
        help="Project root containing outputs_* (default: parent of the tcav package).",
    )
    parser.add_argument(
        "--figures-root",
        type=Path,
        default=None,
        help="Parent directory for batch figures (default: <tcav-root>/figures).",
    )
    parser.add_argument("--activations-dir", default="./outputs/activations")
    parser.add_argument("--probes-dir", default="./outputs/probes")
    parser.add_argument("--eval-dir", default="./outputs/eval")
    parser.add_argument("--output-dir", default="./outputs/figures")
    parser.add_argument(
        "--model-tag",
        default=None,
        help="Short name for training heatmap file (default: inferred from parent of output-dir, "
             "e.g. outputs_bayes/figures -> bayes).",
    )
    parser.add_argument(
        "--train-heatmap-dir",
        type=Path,
        default=None,
        help="Folder for training CAV heatmap only (default: <output-dir>/cav_heatmap_train).",
    )
    parser.add_argument("--tsne-layer", type=int, default=None,
                        help="Layer index for t-SNE (default: middle layer)")
    parser.add_argument(
        "--format",
        dest="figure_format",
        choices=sorted(_VALID_FIGURE_FORMATS),
        default=DEFAULT_FIGURE_FORMAT,
        help=f"Output file format for all figures (default: {DEFAULT_FIGURE_FORMAT}).",
    )
    args = parser.parse_args()

    if args.plot_all_saved:
        tcav_root = args.tcav_root
        if tcav_root is None:
            tcav_root = TCAV_PROJECT_ROOT
        figures_root = args.figures_root
        if figures_root is None:
            figures_root = Path(tcav_root) / "figures"
        plot_all_saved(
            tcav_root=tcav_root,
            figures_root=figures_root,
            tsne_layer=args.tsne_layer,
            figure_format=args.figure_format,
        )
        print(f"[viz] Batch complete. Figures under {figures_root}")
        print(f"[viz] Training CAV heatmaps: {Path(figures_root) / TRAIN_HEATMAP_SUBDIR_NAME}")
        return 0

    generate_all(
        activations_dir=args.activations_dir,
        probes_dir=args.probes_dir,
        eval_dir=args.eval_dir,
        output_dir=args.output_dir,
        tsne_layer=args.tsne_layer,
        model_tag=args.model_tag,
        train_heatmap_dir=args.train_heatmap_dir,
        figure_format=args.figure_format,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
