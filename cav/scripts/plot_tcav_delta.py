"""Plot TCAV mean score vs layer (canonical projection summary JSON).

Single file::

    python scripts/plot_tcav_delta.py --json outputs_nash/canonical_projection/summary_nash_equilibrium.json

All four preset runs (same layout as ``tcav.visualize`` batch), outputs in one folder::

    python scripts/plot_tcav_delta.py --plot-all

Default output directory: ``<TCAV>/figures/tcav_delta/`` with files
``{bayes,eut,nash,signal}_tcav_mean_score_curve.pdf``.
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

# TCAV checkout root (parent of ``scripts/``).
TCAV_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# (outputs folder name, short slug for output filename, summary JSON basename)
PRESET_RUNS: tuple[tuple[str, str, str], ...] = (
    ("outputs_bayes", "bayes", "summary_bayesian_inference.json"),
    ("outputs_eut", "eut", "summary_expected_utility_theory.json"),
    ("outputs_nash", "nash", "summary_nash_equilibrium.json"),
    ("outputs_signal", "signal", "summary_signaling_game.json"),
)

DEFAULT_OUTPUT_SUBDIR = Path("figures") / "tcav_delta"
VALID_FORMATS = frozenset({"pdf", "png"})

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "axes.unicode_minus": False,
        "font.size": 50,
        "axes.labelsize": 50,
        "axes.titlesize": 50,
        "xtick.labelsize": 50,
        "ytick.labelsize": 50,
        "figure.dpi": 150,
    }
)


def plot_tcav_delta(
    json_path: str | Path,
    output_path: str | Path,
    figure_format: str = "pdf",
) -> bool:
    """Read summary JSON and save mean-score curve. Returns True if written."""
    json_path = Path(json_path)
    if not json_path.is_file():
        print(f"[plot_tcav_delta] Skip: not found {json_path}")
        return False

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    layers = [item["layer_idx"] for item in data["layers"]]
    score_diffs = [item["mean_score"] for item in data["layers"]]

    search_end = min(len(score_diffs), 55)
    valid_scores = score_diffs[:search_end]
    max_idx = int(np.argmax(valid_scores))
    max_delta = score_diffs[max_idx]

    threshold = max_delta * 0.5

    left_idx = max_idx
    while left_idx > 0 and score_diffs[left_idx] > threshold:
        left_idx -= 1
    if score_diffs[left_idx] <= threshold and left_idx < max_idx:
        left_idx += 1

    right_idx = max_idx
    while right_idx < len(score_diffs) - 1 and score_diffs[right_idx] > threshold:
        right_idx += 1
    if score_diffs[right_idx] <= threshold and right_idx > max_idx:
        right_idx -= 1

    golden_start = layers[left_idx]
    golden_end = layers[right_idx]

    fig, ax = plt.subplots(figsize=(14, 8), dpi=150)

    layers_np = np.array(layers, dtype=np.float64)
    score_diffs_np = np.array(score_diffs, dtype=np.float64)
    x_new = np.linspace(layers_np.min(), layers_np.max(), 300)
    spline = make_interp_spline(layers_np, score_diffs_np, k=3)
    y_smooth = spline(x_new)

    line_color = "#2C3E50"
    marker_color = "#E74C3C"
    zone_color = "#F39C12"

    marker_indices = [
        i
        for i, L in enumerate(layers)
        if (golden_start - 3 <= L <= golden_end + 3) or (L % 3 == 0) or L == 0 or L == layers[-1]
    ]
    marker_indices = sorted(set(marker_indices))
    marker_layers = layers_np[marker_indices]
    marker_scores = score_diffs_np[marker_indices]

    ax.plot(x_new, y_smooth, linestyle="-", color=line_color, linewidth=3.0)
    ax.plot(
        marker_layers,
        marker_scores,
        marker="o",
        linestyle="",
        color=line_color,
        markersize=15,
        markerfacecolor=marker_color,
        markeredgecolor="white",
        markeredgewidth=2.0,
        zorder=5,
    )

    ax.axvspan(golden_start, golden_end, color=zone_color, alpha=0.2)
    ax.axhline(0, color="black", linewidth=1.8, alpha=0.8, zorder=3)

    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean CAV projection")
    ax.grid(True, linestyle="--", color="#BDC3C7", alpha=0.7, zorder=0)
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    # Multiplier like "1e-2" next to the y-axis (matplotlib offset text).
    _y_off = ax.yaxis.get_offset_text()
    _y_off.set_fontsize(40)
    _y_off.set_fontweight("bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#7F8C8D")
    ax.spines["bottom"].set_color("#7F8C8D")
    ax.tick_params(axis="both", which="major", labelsize=45)

    fig.tight_layout()

    fmt = figure_format.lower()
    if fmt not in VALID_FORMATS:
        raise ValueError(f"Unsupported format {figure_format!r}, use {VALID_FORMATS}")
    out = Path(output_path).with_suffix(f".{fmt}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format=fmt)
    plt.close(fig)
    print(f"[plot_tcav_delta] Saved {out}")
    return True


def plot_all_presets(
    tcav_root: Path,
    output_dir: Path,
    figure_format: str = "pdf",
) -> int:
    """Plot all four ``outputs_*`` summaries into ``output_dir``. Returns number saved."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    for outputs_name, slug, summary_name in PRESET_RUNS:
        jp = tcav_root / outputs_name / "canonical_projection" / summary_name
        out = output_dir / f"{slug}_tcav_mean_score_curve"
        if plot_tcav_delta(jp, out, figure_format=figure_format):
            n_ok += 1
    print(f"[plot_tcav_delta] Wrote {n_ok} / {len(PRESET_RUNS)} curves under {output_dir}")
    return n_ok


def _infer_slug_from_json_path(json_path: Path) -> str:
    parent = json_path.resolve().parent.parent.name
    if parent.startswith("outputs_"):
        return parent[len("outputs_") :]
    return json_path.stem.replace("summary_", "") or "curve"


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot TCAV canonical mean score vs layer.")
    parser.add_argument(
        "--plot-all",
        action="store_true",
        help="Plot all four preset runs (outputs_bayes, outputs_eut, outputs_nash, outputs_signal).",
    )
    parser.add_argument(
        "--tcav-root",
        type=Path,
        default=TCAV_PROJECT_ROOT,
        help="TCAV project root containing outputs_* (default: parent of scripts/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Directory for outputs (default: <tcav-root>/{DEFAULT_OUTPUT_SUBDIR.as_posix()}).",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Single summary JSON (canonical_projection/summary_*.json).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Single output file path (extension set by --format).",
    )
    parser.add_argument(
        "--format",
        choices=sorted(VALID_FORMATS),
        default="pdf",
        help="Figure format (default: pdf).",
    )
    args = parser.parse_args()

    tcav_root = Path(args.tcav_root).resolve()
    out_dir = args.output_dir
    if out_dir is None:
        out_dir = tcav_root / DEFAULT_OUTPUT_SUBDIR

    if args.plot_all:
        plot_all_presets(tcav_root, out_dir, figure_format=args.format)
        return 0

    if args.json is None:
        parser.error("Provide --json for a single plot, or use --plot-all.")

    json_path = Path(args.json)
    if args.output is not None:
        single_out = args.output
    else:
        slug = _infer_slug_from_json_path(json_path)
        single_out = Path(out_dir) / f"{slug}_tcav_mean_score_curve"

    Path(single_out).parent.mkdir(parents=True, exist_ok=True)
    if not plot_tcav_delta(json_path, single_out, figure_format=args.format):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
