#!/usr/bin/env python3
"""
TCAV Pipeline — Signaling Game concept probing on Gemma-4-31B-IT
=================================================================

Full pipeline:
    1. Extract activations  (positive / negative / test)
    2. Train linear probes  (per-layer cross-validated linear SVM)
    3. Extract CAVs          (concept activation vectors)
    4. Evaluate TCAV scores  (project test activations onto CAVs)
    5. Visualize results     (accuracy curve, box plots, t-SNE, heatmap)

Usage
-----
    # Run full pipeline from scratch
    python run_tcav.py --model-path ./gemma-4-31b-it

    # Probe all decoder layers
    python run_tcav.py --all-layers

    # Skip extraction (reuse cached activations)
    python run_tcav.py --skip-extract

    # Enable Logit Lens decoding (default: off)
    python run_tcav.py --run-logit-lens

    # Only run visualisation (everything else already computed)
    python run_tcav.py --only-viz

    # Run iterative LEACE (find all concept directions via deflation)
    python run_tcav.py --skip-extract --run-iterative-leace --iter-leace-layers 15 25 35
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch


def _slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_") or "unknown"


def check_gpu() -> None:
    """Warn if GPU memory might be insufficient."""
    if not torch.cuda.is_available():
        print("[WARN] No CUDA GPU detected. Extraction will be extremely slow.")
        return
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        total_memory = getattr(props, "total_memory", None)
        if total_memory is None:
            total_memory = getattr(props, "total_mem", 0)
        total = total_memory / 1024**3
        used = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        print(f"[INFO] GPU {i}: {total:.1f} GB total, "
              f"{used:.1f} GB allocated, {reserved:.1f} GB reserved")


def step_extract(args: argparse.Namespace) -> None:
    """Step 1: extract activations."""
    from tcav.dataset import load_dataset_for_pipeline
    from tcav.extract import ActivationExtractor

    ds, test, dataset_source = load_dataset_for_pipeline(args.dataset)
    if not test:
        raise ValueError(
            "Dataset has no test split. Add a non-empty 'test' array in dataset JSON."
        )
    print(f"[pipeline] Using dataset: {dataset_source}")

    extractor = ActivationExtractor(
        model_path=args.model_path,
        target_layers=args.layers,
        all_layers=args.all_layers,
        pooling=args.pooling,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
    )
    extractor.load_model()

    act_dir = Path(args.output_dir) / "activations"

    print(f"\n{'='*60}")
    print(f" Extracting positive examples  ({len(ds.positive)} texts)")
    print(f"{'='*60}")
    pos = extractor.extract(ds.positive)
    ActivationExtractor.save(pos, act_dir / "positive")

    print(f"\n{'='*60}")
    print(f" Extracting negative examples  ({len(ds.negative)} texts)")
    print(f"{'='*60}")
    neg = extractor.extract(ds.negative)
    ActivationExtractor.save(neg, act_dir / "negative")

    test_texts = [s.text for s in test]
    print(f"\n{'='*60}")
    print(f" Extracting test examples  ({len(test_texts)} texts)")
    print(f"{'='*60}")
    tst = extractor.extract(test_texts)
    ActivationExtractor.save(tst, act_dir / "test")

    labels = np.array([s.label for s in test], dtype=np.int32)
    np.save(act_dir / "test" / "labels.npy", labels)

    del extractor.model, extractor.processor
    del pos, neg, tst
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n[pipeline] Extraction complete. Model unloaded to free memory.\n")


def step_train(args: argparse.Namespace) -> dict:
    """Step 2-3: train probes and extract CAVs."""
    from tcav.probe import train_all_layers, save_results

    act_dir = Path(args.output_dir) / "activations"
    probes_dir = Path(args.output_dir) / "probes"

    print(f"\n{'='*60}")
    print(f" Training linear probes & extracting CAVs")
    print(f"{'='*60}")
    results = train_all_layers(
        pos_dir=act_dir / "positive",
        neg_dir=act_dir / "negative",
        n_folds=args.n_folds,
        C=args.C,
        max_iter=args.max_iter,
    )
    save_results(results, probes_dir)

    print("\n[pipeline] Probe summary:")
    for idx, res in sorted(results.items()):
        marker = " ✓" if res.accuracy_mean > 0.65 else ""
        print(f"  Layer {idx:>3d}:  "
              f"accuracy = {res.accuracy_mean:.3f} ± {res.accuracy_std:.3f}{marker}")

    return {idx: res.to_dict() for idx, res in results.items()}


def _load_questions_by_canonical_name(
    json_path: str | Path,
    canonical_name: str,
) -> list[str]:
    source = Path(json_path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    theories = payload.get("theories", [])
    target = canonical_name.strip().lower()
    for theory in theories:
        name = str(theory.get("canonical_name", "")).strip().lower()
        if name != target:
            continue
        questions = []
        for item in theory.get("questions", []):
            text = str(item.get("question", "")).strip()
            if text:
                questions.append(text)
        return questions
    return []


def step_project_canonical_questions(args: argparse.Namespace) -> None:
    """Project theory-specific questions onto trained CAV probes."""
    if not args.projection_canonical_name:
        return

    from tcav.evaluate import compute_tcav_scores
    from tcav.extract import ActivationExtractor

    probes_dir = Path(args.output_dir) / "probes"
    if not probes_dir.exists():
        raise FileNotFoundError(f"Probe directory not found: {probes_dir}")

    proj_dir = Path(args.output_dir) / "canonical_projection"
    proj_dir.mkdir(parents=True, exist_ok=True)

    names = [n.strip() for n in args.projection_canonical_name if n.strip()]
    if not names:
        print("[projection] Empty canonical names, skip projection step.")
        return

    print(f"\n{'='*60}")
    print(" Projecting canonical questions onto trained probes")
    print(f"{'='*60}")
    print(f"[projection] Source file: {Path(args.theory_json).resolve()}")
    print(f"[projection] Canonical names: {names}")

    extractor = ActivationExtractor(
        model_path=args.model_path,
        target_layers=args.layers,
        all_layers=args.all_layers,
        pooling=args.pooling,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
    )
    extractor.load_model()

    try:
        for canonical_name in names:
            questions = _load_questions_by_canonical_name(args.theory_json, canonical_name)
            if not questions:
                print(f"[projection] No questions found for canonical_name='{canonical_name}', skipping.")
                continue

            print(
                f"[projection] Extracting activations for '{canonical_name}' "
                f"({len(questions)} questions)"
            )
            acts = extractor.extract(questions)

            slug = _slugify(canonical_name)
            per_layer_summary: list[dict] = []
            for layer_idx in sorted(acts):
                cav_path = probes_dir / f"cav_layer_{layer_idx}.npy"
                if not cav_path.exists():
                    print(f"[projection] Missing CAV for layer {layer_idx}, skipping layer.")
                    continue

                cav = np.load(cav_path)
                scores = compute_tcav_scores(acts[layer_idx], cav)
                np.savez(
                    proj_dir / f"scores_{slug}_layer_{layer_idx}.npz",
                    scores=scores.astype(np.float32),
                )
                per_layer_summary.append(
                    {
                        "layer_idx": layer_idx,
                        "n_questions": int(scores.shape[0]),
                        "mean_score": float(np.mean(scores)),
                        "std_score": float(np.std(scores)),
                        "min_score": float(np.min(scores)),
                        "max_score": float(np.max(scores)),
                    }
                )

            out_json = proj_dir / f"summary_{slug}.json"
            out_json.write_text(
                json.dumps(
                    {
                        "canonical_name": canonical_name,
                        "source_file": str(Path(args.theory_json)),
                        "n_questions": len(questions),
                        "layers": per_layer_summary,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[projection] Saved summary → {out_json}")
    finally:
        del extractor.model, extractor.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def step_evaluate(args: argparse.Namespace) -> dict:
    """Step 4: TCAV evaluation."""
    from tcav.evaluate import evaluate_all_layers, save_results

    act_dir = Path(args.output_dir) / "activations"
    probes_dir = Path(args.output_dir) / "probes"
    eval_dir = Path(args.output_dir) / "eval"

    print(f"\n{'='*60}")
    print(f" Evaluating TCAV scores on test set")
    print(f"{'='*60}")
    results = evaluate_all_layers(
        test_dir=act_dir / "test",
        probes_dir=probes_dir,
    )
    save_results(results, eval_dir)

    print("\n[pipeline] Evaluation summary:")
    for idx, res in sorted(results.items()):
        sig = "  *** SIGNIFICANT" if res.significant else ""
        print(f"  Layer {idx:>3d}:  "
              f"Δscore = {res.mean_pos - res.mean_neg:+.4f}  "
              f"(p = {res.p_value:.4f}){sig}")

    return {idx: res.to_dict() for idx, res in results.items()}


def step_intervene(args: argparse.Namespace) -> None:
    """Causal intervention: inject CAV into forward pass and observe steering."""
    from tcav.intervene import (
        CausalIntervention,
        DEFAULT_ALPHAS,
        DEFAULT_NEUTRAL_PROMPTS,
        save_results,
        print_comparison_table,
    )

    print(f"\n{'='*60}")
    print(f" Causal Intervention: h_new = h_original + α · v_signaling_game")
    print(f"{'='*60}")

    layer = args.intervene_layer
    alphas = args.intervene_alpha if args.intervene_alpha else DEFAULT_ALPHAS

    interv = CausalIntervention(
        model_path=args.model_path,
        probes_dir=str(Path(args.output_dir) / "probes"),
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
    )
    interv.load_model()

    results = interv.run_experiment(
        prompts=DEFAULT_NEUTRAL_PROMPTS,
        layer_idx=layer,
        alphas=alphas,
        max_new_tokens=256,
        temperature=0.0,
        strategy="prefill",
    )

    out_dir = Path(args.output_dir) / "intervention"
    save_results(results, out_dir / "intervention_results.json")
    print_comparison_table(results)

    del interv.model, interv.processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def step_erase(args: argparse.Namespace) -> None:
    """Concept erasure: project hidden states onto CAV nullspace."""
    from tcav.erase import ConceptErasure, save_results, print_summary

    print(f"\n{'='*60}")
    print(f" Concept Erasure: h_new = h − (h · v) · v")
    print(f"{'='*60}")

    layer = args.erase_layer

    eraser = ConceptErasure(
        model_path=args.model_path,
        probes_dir=str(Path(args.output_dir) / "probes"),
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
    )
    eraser.load_model()

    experiment = eraser.run_experiment(
        layer_indices=layer,
        strategy="prefill",
        max_new_tokens=512,
    )

    out_dir = Path(args.output_dir) / "erasure"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_results(experiment, out_dir / "erasure.json")
    print_summary(experiment)

    del eraser.model, eraser.processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def step_iterative_leace(args: argparse.Namespace) -> dict:
    """Iterative LEACE: repeatedly probe → erase → re-probe until concept is gone."""
    from tcav.erase import (
        IterativeLeaceEraser,
        save_iterative_leace_results,
        ConceptErasure,
        save_results as save_erase_results,
        print_summary as print_erase_summary,
    )

    act_dir = Path(args.output_dir) / "activations"
    out_dir = Path(args.output_dir) / "iterative_leace"

    layers = args.iter_leace_layers
    if layers is None:
        probes_dir = Path(args.output_dir) / "probes"
        if probes_dir.exists():
            layer_files = sorted(probes_dir.glob("cav_layer_*.npy"))
            layers = [
                int(f.stem.replace("cav_layer_", ""))
                for f in layer_files
            ]
        if not layers:
            raise ValueError(
                "No layers specified for iterative LEACE and no trained "
                "probes found. Use --iter-leace-layers or run training first."
            )

    print(f"\n{'='*60}")
    print(f" Iterative LEACE: probe → erase → re-probe")
    print(f" Layers:    {layers}")
    print(f" Max iter:  {args.iter_leace_max_iter}")
    print(f" Threshold: {args.iter_leace_threshold}")
    print(f" Shrinkage: {args.iter_leace_shrinkage}")
    print(f"{'='*60}")

    results: dict[int, IterativeLeaceEraser] = {}
    for layer_idx in layers:
        eraser = IterativeLeaceEraser.fit_from_cached(
            activations_dir=act_dir,
            layer_idx=layer_idx,
            max_iter=args.iter_leace_max_iter,
            accuracy_threshold=args.iter_leace_threshold,
            shrinkage=args.iter_leace_shrinkage,
        )
        results[layer_idx] = eraser

    save_iterative_leace_results(results, out_dir)

    print(f"\n{'='*60}")
    print(f" Iterative LEACE Summary")
    print(f"{'='*60}")
    for layer_idx, eraser in sorted(results.items()):
        n = eraser.n_directions
        if eraser.iterations:
            first_acc = eraser.iterations[0].probe_accuracy
            last_acc = eraser.iterations[-1].probe_accuracy
            print(f"  Layer {layer_idx:>3d}:  {n} directions erased  "
                  f"(accuracy {first_acc:.3f} → {last_acc:.3f})")
        else:
            print(f"  Layer {layer_idx:>3d}:  0 directions (already below threshold)")

    if args.iter_leace_run_erasure:
        print(f"\n{'='*60}")
        print(f" Running concept erasure experiment with composite projectors")
        print(f"{'='*60}")

        erase_layers = [
            lidx for lidx, er in results.items()
            if er.n_directions > 0
        ]
        if not erase_layers:
            print("[iterative-leace] No layers had concept directions. "
                  "Skipping erasure experiment.")
        else:
            ce = ConceptErasure(
                model_path=args.model_path,
                probes_dir=str(out_dir),
                device_map=args.device_map,
                torch_dtype=args.torch_dtype,
            )
            ce.load_model()

            layer_leace = {
                lidx: results[lidx].to_leace_eraser()
                for lidx in erase_layers
            }

            experiment = ce.run_experiment(
                layer_indices=erase_layers,
                method="leace",
                strategy="prefill",
                max_new_tokens=512,
                precomputed_leace=layer_leace,
            )

            erase_out = out_dir / "erasure_experiment"
            erase_out.mkdir(parents=True, exist_ok=True)
            tag = "_".join(map(str, erase_layers))
            save_erase_results(experiment, erase_out / f"erasure_iter_leace_{tag}.json")
            print_erase_summary(experiment)

            del ce.model, ce.processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return {idx: er.summary_dict() for idx, er in results.items()}


def step_logit_lens(args: argparse.Namespace) -> None:
    """Step 5: Logit Lens — decode CAVs into vocabulary space."""
    from tcav.logit_lens import run_logit_lens

    probes_dir = Path(args.output_dir) / "probes"
    lens_dir = Path(args.output_dir) / "logit_lens"

    print(f"\n{'='*60}")
    print(f" Logit Lens: decoding CAV directions into vocabulary")
    print(f"{'='*60}")
    try:
        run_logit_lens(
            model_path=args.model_path,
            probes_dir=probes_dir,
            output_dir=lens_dir,
            top_k=30,
        )
    except FileNotFoundError as exc:
        print(f"[logit-lens] Skipped — {exc}")


def step_visualize(args: argparse.Namespace) -> None:
    """Step 6: generate all plots."""
    from tcav.visualize import generate_all

    base = Path(args.output_dir)
    fig_dir = base / "figures"

    print(f"\n{'='*60}")
    print(f" Generating visualizations")
    print(f"{'='*60}")
    generate_all(
        activations_dir=base / "activations",
        probes_dir=base / "probes",
        eval_dir=base / "eval",
        output_dir=fig_dir,
    )
    print(f"[pipeline] All figures saved to {fig_dir}")


def print_final_report(output_dir: str | Path) -> None:
    """Print a summary of all generated artefacts."""
    output_dir = Path(output_dir)
    print(f"\n{'='*60}")
    print(f" TCAV Pipeline Complete")
    print(f"{'='*60}")
    print(f"\n Generated artefacts:")
    for p in sorted(output_dir.rglob("*")):
        if p.is_file():
            size = p.stat().st_size
            if size > 1024 * 1024:
                sz = f"{size / 1024 / 1024:.1f} MB"
            elif size > 1024:
                sz = f"{size / 1024:.1f} KB"
            else:
                sz = f"{size} B"
            print(f"   {p.relative_to(output_dir)}  ({sz})")

    probes_summary = output_dir / "probes" / "summary.json"
    if probes_summary.exists():
        data = json.loads(probes_summary.read_text("utf-8"))
        best = max(data, key=lambda d: d["accuracy_mean"])
        print(f"\n Best probing layer: Layer {best['layer_idx']}  "
              f"(accuracy = {best['accuracy_mean']:.3f})")

    eval_summary = output_dir / "eval" / "eval_summary.json"
    if eval_summary.exists():
        data = json.loads(eval_summary.read_text("utf-8"))
        sig_layers = [d for d in data if d["significant_p005"]]
        if sig_layers:
            print(f" Significant TCAV layers (p < 0.05): "
                  f"{[d['layer_idx'] for d in sig_layers]}")
        else:
            print(" No layer reached p < 0.05 significance on the test set.")
            print(" (This may improve with more test samples.)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TCAV pipeline for signaling-game concept probing.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model-path", default="./gemma-4-31b-it",
                        help="Path to local Gemma model directory")
    parser.add_argument("--output-dir", default="./outputs",
                        help="Root directory for all outputs (default: ./outputs)")
    parser.add_argument(
        "--dataset",
        default="./data/signaling_game_dataset.json",
        help=(
            "Dataset JSON path. If file doesn't exist, a default dataset JSON "
            "will be created automatically."
        ),
    )
    layer_mode = parser.add_mutually_exclusive_group()
    layer_mode.add_argument(
        "--layers",
        nargs="*",
        type=int,
        default=None,
        help="Layer indices to probe (default: 5 15 25 30 35 40 45 50 55)",
    )
    layer_mode.add_argument(
        "--all-layers",
        action="store_true",
        help="Probe all decoder layers",
    )
    parser.add_argument("--pooling", default="last_token",
                        choices=["last_token", "mean"])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--C", type=float, default=1.0,
                        help="Regularization strength for linear SVM probe")
    parser.add_argument(
        "--max-iter",
        type=int,
        default=10000,
        help="Maximum iterations for LinearSVC probe training",
    )
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto",
                        choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument(
        "--projection-canonical-name",
        action="append",
        default=[],
        help=(
            "Canonical theory name in theory JSON. For each name, extract all "
            "its questions and project onto trained probes. "
            "Can be passed multiple times."
        ),
    )
    parser.add_argument(
        "--theory-json",
        default="./data/google-gemma-4-31b-it.json",
        help="Theory JSON file that contains theories[].canonical_name and questions.",
    )
    parser.add_argument(
        "--run-logit-lens",
        action="store_true",
        help="Run Logit Lens decoding step (default: disabled)",
    )
    parser.add_argument(
        "--run-intervention",
        action="store_true",
        help="Run causal intervention step (default: disabled)",
    )
    parser.add_argument(
        "--intervene-layer",
        type=int,
        default=16,
        help="Target layer for causal intervention (default: 16)",
    )
    parser.add_argument(
        "--intervene-alpha",
        nargs="*",
        type=float,
        default=None,
        help="Alpha values for intervention (default: 0 5 10 20 40 60)",
    )
    parser.add_argument(
        "--run-erasure",
        action="store_true",
        help="Run concept erasure step (default: disabled)",
    )
    parser.add_argument(
        "--erase-layer",
        type=int,
        default=16,
        help="Target layer for concept erasure (default: 16)",
    )

    # -- Iterative LEACE --
    parser.add_argument(
        "--run-iterative-leace",
        action="store_true",
        help="Run iterative LEACE deflation (default: disabled)",
    )
    parser.add_argument(
        "--iter-leace-layers",
        nargs="*",
        type=int,
        default=None,
        help=(
            "Layer indices for iterative LEACE. If omitted, uses all "
            "layers that have trained probes."
        ),
    )
    parser.add_argument(
        "--iter-leace-max-iter",
        type=int,
        default=20,
        help="Maximum deflation rounds per layer (default: 20)",
    )
    parser.add_argument(
        "--iter-leace-threshold",
        type=float,
        default=0.55,
        help=(
            "Stop when probe accuracy drops below this value "
            "(default: 0.55, i.e. near chance level)"
        ),
    )
    parser.add_argument(
        "--iter-leace-shrinkage",
        type=float,
        default=1e-4,
        help="Tikhonov regularisation for each LEACE step (default: 1e-4)",
    )
    parser.add_argument(
        "--iter-leace-run-erasure",
        action="store_true",
        help=(
            "After iterative LEACE, run a full erasure experiment "
            "with the composite projectors (loads the model)."
        ),
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-extract", action="store_true",
                      help="Skip activation extraction (reuse cached files)")
    mode.add_argument("--only-viz", action="store_true",
                      help="Only regenerate visualizations")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.time()

    print("=" * 60)
    print(" TCAV Pipeline for Concept Probing")
    print(" Model: Gemma-4-31B-IT")
    print(f" Output: {Path(args.output_dir).resolve()}")
    if args.all_layers:
        print(" Layers: all decoder layers")
    elif args.layers:
        print(f" Layers: {args.layers}")
    else:
        print(" Layers: default subset [5, 15, 25, 30, 35, 40, 45, 50, 55]")
    print("=" * 60)

    check_gpu()

    if args.only_viz:
        step_visualize(args)
        print_final_report(args.output_dir)
        return 0

    if not args.skip_extract:
        step_extract(args)

    step_train(args)
    step_project_canonical_questions(args)
    step_evaluate(args)
    if args.run_intervention:
        step_intervene(args)
    else:
        print("[pipeline] Skip causal intervention by default. "
              "Use --run-intervention to enable.")
    if args.run_erasure:
        step_erase(args)
    else:
        print("[pipeline] Skip concept erasure by default. "
              "Use --run-erasure to enable.")
    if args.run_iterative_leace:
        step_iterative_leace(args)
    else:
        print("[pipeline] Skip iterative LEACE by default. "
              "Use --run-iterative-leace to enable.")
    if args.run_logit_lens:
        step_logit_lens(args)
    else:
        print("[pipeline] Skip Logit Lens decoding by default. "
              "Use --run-logit-lens to enable.")
    step_visualize(args)
    print_final_report(args.output_dir)

    elapsed = time.time() - t0
    print(f"\n Total wall time: {elapsed / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
