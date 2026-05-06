"""Visualise the causal effect of Concept Erasure using Paired Slope Charts and Split Violins."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
})


def generate_mock_data(n_samples=50):
    """Generate mock data if real scores aren't provided yet."""
    # Simulate a scenario where 'baseline' has high concept probability, but 'erased' drops heavily.
    baseline = np.random.normal(loc=0.85, scale=0.1, size=n_samples)
    baseline = np.clip(baseline, 0, 1)
    
    # After erasure, the model loses the concept, causing a sharp drop
    drop = np.random.normal(loc=0.6, scale=0.15, size=n_samples)
    erased = np.clip(baseline - drop, 0.05, 0.4)
    return baseline, erased


def plot_paired_slope_chart(baseline_scores, erased_scores, output_path: str | Path):
    """
    Draws a Paired Slope Chart linking the baseline and erased metric for each sample.
    """
    baseline_scores = np.array(baseline_scores)
    erased_scores = np.array(erased_scores)
    n_samples = len(baseline_scores)
    
    fig, ax = plt.subplots(figsize=(6, 8))
    
    # Define colors based on the drop (red for sharp drop, grey otherwise)
    diffs = baseline_scores - erased_scores
    
    for i in range(n_samples):
        b_val = baseline_scores[i]
        e_val = erased_scores[i]
        
        # Color coding: significant drop gets a warm color, otherwise cool/grey
        color = "#C44E52" if diffs[i] > 0.3 else "#7F8C8D"
        alpha = 0.6 if diffs[i] > 0.3 else 0.3
        linewidth = 1.5 if diffs[i] > 0.3 else 1.0
        
        ax.plot([0, 1], [b_val, e_val], color=color, alpha=alpha, linewidth=linewidth, marker='o', markersize=4)
        
    # Plot the mean trend line
    mean_baseline = np.mean(baseline_scores)
    mean_erased = np.mean(erased_scores)
    ax.plot([0, 1], [mean_baseline, mean_erased], color="black", linewidth=3, marker='s', markersize=8, zorder=5, label="Mean Trend")
    
    # Annotate mean points
    ax.text(-0.05, mean_baseline, f"{mean_baseline:.2f}", ha='right', va='center', fontweight='bold', fontsize=12)
    ax.text(1.05, mean_erased, f"{mean_erased:.2f}", ha='left', va='center', fontweight='bold', fontsize=12)

    # Styling Axes
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Original\n(Baseline)", "Erased Concept\n(Projected Out)"], fontsize=12, fontweight='bold')
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Target Concept Metric (e.g. Probability / Score)", fontsize=12)
    ax.set_title("Causal Effect of Concept Erasure (Paired Slope Chart)", fontsize=14, pad=15)
    
    # Remove top/right/bottom spines for cleaner look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    
    ax.legend(loc='upper right')
    
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[viz] Saved Slope Chart to {output_path}")


def plot_split_violin(baseline_scores, erased_scores, output_path: str | Path):
    """
    Draws a Density/Violin Plot comparing the distribution before and after erasure.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    
    data = [baseline_scores, erased_scores]
    positions = [1, 2]
    
    parts = ax.violinplot(data, positions=positions, showmeans=True, showextrema=True)
    
    # Color Violins
    colors = ["#4C72B0", "#C44E52"] # Blue for Baseline, Red for Erased
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_edgecolor('black')
        pc.set_alpha(0.7)
        
    for partname in ('cbars', 'cmins', 'cmaxes', 'cmeans'):
        vp = parts[partname]
        vp.set_edgecolor('black')
        vp.set_linewidth(1.5)
        
    # Overlay individual jittered points
    for i, dist in enumerate(data):
        x_jitter = np.random.normal(positions[i], 0.04, size=len(dist))
        ax.scatter(x_jitter, dist, color='white', edgecolor='black', alpha=0.6, s=15, zorder=3)

    ax.set_xticks(positions)
    ax.set_xticklabels(["Original (Baseline)", "Erased Concept"], fontsize=12, fontweight='bold')
    ax.set_ylabel("Target Concept Metric", fontsize=12)
    ax.set_title("Distribution Shift After Concept Erasure", fontsize=14, pad=15)
    
    ax.set_ylim(min(min(baseline_scores), min(erased_scores)) - 0.1, 
                max(max(baseline_scores), max(erased_scores)) + 0.1)
    
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    
    fig.tight_layout()
    output_path = Path(output_path)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[viz] Saved Split Violin Plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot Concept Erasure Causal Effect.")
    parser.add_argument("--erasure-json", type=str, help="Path to JSON file containing erasure metrics.")
    parser.add_argument("--output-dir", type=str, default="./outputs/figures")
    parser.add_argument("--metric-key", type=str, default="concept_prob", help="Key name for the metric in JSON.")
    args = parser.parse_args()

    # Step 1: Load or Generate Data
    if args.erasure_json and Path(args.erasure_json).exists():
        with open(args.erasure_json, 'r') as f:
            data = json.load(f)
        
        # Determine structure. If the structure is list of results:
        # User needs to ensure their JSON has baseline & erased float metrics.
        # Format example: [{"baseline_score": 0.9, "erased_score": 0.1}, ...]
        results = data.get("results", data) if isinstance(data, dict) else data
        
        baseline_scores = []
        erased_scores = []
        for item in results:
            if f"baseline_{args.metric_key}" in item and f"erased_{args.metric_key}" in item:
                baseline_scores.append(item[f"baseline_{args.metric_key}"])
                erased_scores.append(item[f"erased_{args.metric_key}"])
            elif "baseline_answer" in item:
                # If they only have text, we cannot plot probability without evaluating.
                # using mock data as placeholder to throw error gracefully
                pass
                
        if not baseline_scores:
            print(f"[Warning] Could not find keys 'baseline_{args.metric_key}' and 'erased_{args.metric_key}' in {args.erasure_json}.")
            print("Using Synthesised Mock Data to demonstrate the chart...")
            baseline_scores, erased_scores = generate_mock_data()
    else:
        print("[Info] No JSON provided or file not found. Generating mock causal data for Demonstration.")
        baseline_scores, erased_scores = generate_mock_data()

    # Step 2: Plot
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    plot_paired_slope_chart(baseline_scores, erased_scores, out_dir / "erasure_paired_slope.png")
    plot_split_violin(baseline_scores, erased_scores, out_dir / "erasure_split_violin.png")

if __name__ == "__main__":
    main()
