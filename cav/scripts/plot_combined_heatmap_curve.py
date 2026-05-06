"""Combined heatmap + mean score curve figure for TCAV analysis.

Generates a single figure per concept (bayes, nash, signal, eut) with:
  - Top panel: mean CAV projection curve across layers (smoothed)
  - Bottom panel: transposed heatmap (x=layer, y=samples, color=CAV projection)

Both panels share the x-axis (layer index).

Usage::

    python scripts/plot_combined_heatmap_curve.py --plot-all

Output: ``<TCAV>/figures/combined/{bayes,nash,signal,eut}_combined.<fmt>``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline

# ---------------------------------------------------------------------------
# rcParams: centralised typography for easy adjustment
# ---------------------------------------------------------------------------
FIGURE_SIZE = (20, 10)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "figure.figsize": FIGURE_SIZE,
    "font.size": 45,
    "axes.labelsize": 50,
    "axes.titlesize": 45,
    "xtick.labelsize": 50,
    "ytick.labelsize": 50,
    "legend.fontsize": 40,
})

# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------
TCAV_PROJECT_ROOT = Path(__file__).resolve().parent.parent

PRESET_RUNS: tuple[tuple[str, str, str], ...] = (
    ("outputs_bayes", "bayes", "summary_bayesian_inference.json"),
    ("outputs_eut", "eut", "summary_expected_utility_theory.json"),
    ("outputs_nash", "nash", "summary_nash_equilibrium.json"),
    ("outputs_signal", "signal", "summary_signaling_game.json"),
)

DEFAULT_OUTPUT_SUBDIR = Path("figures") / "combined"
VALID_FORMATS = frozenset({"pdf", "png"})
HEATMAP_MAX_SAMPLES_PER_CLASS = 200


def _nice_tick_step(max_value: int, target_intervals: int = 4) -> int:
    """Return a readable integer tick step for one side of the sample axis."""
    if max_value <= 0:
        return 1
    raw_step = max_value / max(target_intervals, 1)
    magnitude = 10 ** np.floor(np.log10(raw_step))
    for multiplier in (1, 2, 5, 10):
        step = int(multiplier * magnitude)
        if step >= raw_step:
            return max(step, 1)
    return max(int(10 * magnitude), 1)


def _relative_sample_ticks(n_pos: int, n_neg: int) -> tuple[list[int], list[str]]:
    """Tick labels count away from the positive/negative boundary on each side."""
    step = _nice_tick_step(max(n_pos, n_neg))
    positions = {n_pos}

    for distance in range(step, n_pos + 1, step):
        positions.add(n_pos - distance)
    positions.add(0)

    for distance in range(step, n_neg + 1, step):
        positions.add(n_pos + distance)
    positions.add(n_pos + n_neg)

    ticks = sorted(positions)
    labels = [str(abs(tick - n_pos)) for tick in ticks]
    return ticks, labels


def _load_activations(path: Path) -> dict[int, np.ndarray]:
    result: dict[int, np.ndarray] = {}
    for f in sorted(path.glob("layer_*.npy")):
        idx = int(f.stem.split("_")[1])
        result[idx] = np.load(f)
    return result


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return (x / norms).astype(np.float32, copy=False)


def _compute_scores(activations: np.ndarray, cav: np.ndarray) -> np.ndarray:
    a = _l2_normalize_rows(activations)
    c = np.asarray(cav, dtype=np.float32).reshape(-1)
    return a @ c


def plot_combined(
    summary_json: Path,
    activations_dir: Path,
    probes_dir: Path,
    output_path: Path,
    figure_format: str = "pdf",
) -> bool:
    """Generate combined heatmap + curve figure. Returns True on success."""
    if not summary_json.is_file():
        print(f"[combined] Skip: not found {summary_json}")
        return False
    if not activations_dir.is_dir():
        print(f"[combined] Skip: no activations dir {activations_dir}")
        return False
    if not probes_dir.is_dir():
        print(f"[combined] Skip: no probes dir {probes_dir}")
        return False

    # --- Load mean score curve data ---
    with summary_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    layers_curve = [item["layer_idx"] for item in data["layers"]]
    score_means = [item["mean_score"] for item in data["layers"]]

    # --- Load heatmap data ---
    pos_acts = _load_activations(activations_dir / "positive")
    neg_acts = _load_activations(activations_dir / "negative")
    common_layers = sorted(set(pos_acts) & set(neg_acts))

    if not common_layers:
        print("[combined] No common layers between pos/neg activations.")
        return False

    cap = HEATMAP_MAX_SAMPLES_PER_CLASS
    n_pos = min(cap, len(pos_acts[common_layers[0]]))
    n_neg = min(cap, len(neg_acts[common_layers[0]]))

    all_scores: list[np.ndarray] = []
    heatmap_layers: list[int] = []
    for idx in common_layers:
        cav_path = probes_dir / f"cav_layer_{idx}.npy"
        if not cav_path.exists():
            continue
        cav = np.load(cav_path)
        X = np.concatenate([pos_acts[idx][:n_pos], neg_acts[idx][:n_neg]], axis=0)
        scores = _compute_scores(X, cav)
        all_scores.append(scores)
        heatmap_layers.append(idx)

    if not all_scores:
        print("[combined] No scores computed.")
        return False

    mat = np.array(all_scores)  # (n_layers, n_samples)

    # --- Create combined figure (single panel: heatmap + overlaid curve) ---
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    fig.subplots_adjust(left=0.10, right=0.89, top=0.94, bottom=0.10)

    # ===== Heatmap (transposed: x=layer, y=samples) =====
    mat_T = mat.T  # (n_samples, n_layers)
    vmax = np.abs(mat_T).max()

    im = ax.imshow(
        mat_T, aspect="auto", cmap="RdBu_r",
        vmin=-vmax, vmax=vmax,
        extent=[heatmap_layers[0], heatmap_layers[-1], mat_T.shape[0], 0],
        interpolation="nearest",
    )

    ax.axhline(n_pos, color="white", ls="--", lw=2.5, zorder=3)
    ax.set_xlabel("Layer")
    ax.spines["top"].set_visible(False)

    # ===== Overlay: mean score curve =====
    ax2 = ax.twinx()

    layers_np = np.array(layers_curve, dtype=np.float64)
    scores_np = np.array(score_means, dtype=np.float64)
    x_new = np.linspace(layers_np.min(), layers_np.max(), 300)
    spline = make_interp_spline(layers_np, scores_np, k=3)
    y_smooth = spline(x_new)

    ax2.plot(x_new, y_smooth, linestyle="-", color="white", linewidth=5.0, zorder=8)
    ax2.plot(
        x_new, y_smooth, linestyle="-", color="#3B0A57", linewidth=8.0,
        zorder=9, label="Human Dilemma",
    )

    marker_indices = [
        i for i, L in enumerate(layers_curve)
        if (L % 5 == 0) or L == 0 or L == layers_curve[-1]
    ]
    marker_indices = sorted(set(marker_indices))
    marker_layers = layers_np[marker_indices]
    marker_scores = scores_np[marker_indices]

    ax2.plot(
        marker_layers, marker_scores,
        marker="o", linestyle="", color="#2A9D8F",
        markersize=10, markerfacecolor="#2A9D8F",
        markeredgecolor="white", markeredgewidth=1.5, zorder=10,
    )

    # --- Swap axes: curve (ax2) on left, heatmap samples (ax) on right ---
    # Heatmap y-axis → right
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    sample_ticks, sample_tick_labels = _relative_sample_ticks(n_pos, n_neg)
    ax.set_yticks(sample_ticks)
    ax.set_yticklabels(sample_tick_labels)
    ax.set_ylabel("Samples (negative | positive)")
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(True)

    # Curve y-axis → left
    ax2.yaxis.tick_left()
    ax2.yaxis.set_label_position("left")
    ax2.set_ylabel("Mean CAV projection")
    ax2.spines["left"].set_visible(True)
    ax2.spines["right"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    _y_off = ax2.yaxis.get_offset_text()
    _y_off.set_fontsize(22)
    _y_off.set_fontweight("bold")

    ax2.legend(
        loc="upper right",
        framealpha=0.85,
        edgecolor="none",
        bbox_to_anchor=(0.98, 0.98),
    )

    # Colorbar (far right, after the samples axis)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.14)
    cbar.set_label("Training-set CAV Projection", fontsize=plt.rcParams["axes.labelsize"])
    cbar.ax.tick_params(labelsize=plt.rcParams["xtick.labelsize"] - 4)

    # --- Save ---
    fmt = figure_format.lower()
    if fmt not in VALID_FORMATS:
        raise ValueError(f"Unsupported format {figure_format!r}")
    out = output_path.with_suffix(f".{fmt}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format=fmt, bbox_inches="tight")
    plt.close(fig)
    print(f"[combined] Saved {out}")
    return True


def plot_all_presets(
    tcav_root: Path,
    output_dir: Path,
    figure_format: str = "pdf",
) -> int:
    """Plot all four preset runs. Returns number of successful plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    for outputs_name, slug, summary_name in PRESET_RUNS:
        base = tcav_root / outputs_name
        summary_json = base / "canonical_projection" / summary_name
        activations_dir = base / "activations"
        probes_dir = base / "probes"
        out_path = output_dir / f"{slug}_combined"

        if plot_combined(summary_json, activations_dir, probes_dir, out_path, figure_format):
            n_ok += 1

    print(f"[combined] Wrote {n_ok} / {len(PRESET_RUNS)} figures under {output_dir}")
    return n_ok


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot combined CAV heatmap + mean score curve."
    )
    parser.add_argument(
        "--plot-all", action="store_true",
        help="Plot all four preset runs (bayes, eut, nash, signal).",
    )
    parser.add_argument(
        "--tcav-root", type=Path, default=TCAV_PROJECT_ROOT,
        help="TCAV project root containing outputs_*.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help=f"Output directory (default: <tcav-root>/{DEFAULT_OUTPUT_SUBDIR.as_posix()}).",
    )
    parser.add_argument(
        "--format", choices=sorted(VALID_FORMATS), default="pdf",
        help="Figure format (default: pdf).",
    )
    args = parser.parse_args()

    tcav_root = args.tcav_root.resolve()
    out_dir = args.output_dir if args.output_dir else (tcav_root / DEFAULT_OUTPUT_SUBDIR)

    if args.plot_all:
        plot_all_presets(tcav_root, out_dir, figure_format=args.format)
        return 0

    parser.error("Use --plot-all to generate all four combined figures.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
