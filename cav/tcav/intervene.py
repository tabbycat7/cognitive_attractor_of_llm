"""Causal Intervention — inject CAV vectors into forward pass to steer generation.

Gold-standard validation for concept vectors: if a CAV truly encodes
"signaling game", then adding it to the model's hidden states should
causally steer the model toward generating signaling-game-related content,
even from a completely unrelated prompt.

Three injection strategies are supported:

  1. "prefill"  — inject ONCE during the initial prompt processing only.
     This is the recommended mode: the model "sees" the concept direction
     baked into its representation of the prompt, then generates freely.

  2. "every_step" — inject at every generation step (original behaviour).
     Warning: the CAV accumulates ~N_tokens times; use very small alpha.

  3. "first_k" — inject during prefill + first K generation steps only.

Alpha semantics:
    delta = alpha * cav_unit            (||cav|| = 1, so ||delta|| = alpha)
  The mean residual-stream norm ||h|| is printed for reference so you can
  gauge what fraction of the activation your perturbation represents.
  For this model ||h|| ≈ 200-300; good starting alphas are 5-50 (≈2-20%).

Usage:
    python -m tcav.intervene --model-path ./gemma-4-31b-it
    python -m tcav.intervene --layer 16 --alpha 0 5 10 20 40
    python -m tcav.intervene --layer 16 --strategy every_step --alpha 0 2 5
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


DEFAULT_NEUTRAL_PROMPTS = [
    "The weather is lovely today. Xiaoming went out to buy some apples.",
    "It's the weekend. Xiaohong is walking in the park with a friend.",
    "Every morning Mr. Zhang stops by the café downstairs for a latte.",
    "Spring has arrived; cherry blossoms on campus look beautiful.",
    "Li Hua is studying for tomorrow's math exam and opens his textbook.",
]

DEFAULT_ALPHAS = [0, 5, 10, 20, 40, 60]

SYSTEM_PROMPT = (
    "You are a helpful assistant. Respond in clear English unless the user asks "
    "otherwise."
)
CONTINUATION_INSTRUCTION = (
    "Continue this story in two or three short paragraphs."
)


def _resolve_dtype(name: str) -> Any:
    return {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def find_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    accessors = [
        lambda m: m.model.language_model.layers,
        lambda m: m.language_model.layers,
        lambda m: m.model.layers,
        lambda m: m.model.decoder.layers,
        lambda m: m.transformer.h,
    ]
    for fn in accessors:
        try:
            layers = fn(model)
            if hasattr(layers, "__len__") and len(layers) > 0:
                return layers
        except AttributeError:
            continue
    raise RuntimeError("Cannot locate decoder layers in model.")


class CausalIntervention:
    """Inject a CAV direction into a specific decoder layer during generation."""

    def __init__(
        self,
        model_path: str | Path,
        probes_dir: str | Path = "./outputs/probes",
        device_map: str = "auto",
        torch_dtype: str = "auto",
    ) -> None:
        self.model_path = Path(model_path).resolve()
        self.probes_dir = Path(probes_dir).resolve()
        self.device_map = device_map
        self.torch_dtype = torch_dtype

        self.model: Any = None
        self.processor: Any = None
        self._layers: torch.nn.ModuleList | None = None

    def load_model(self) -> None:
        from transformers import AutoModelForCausalLM, AutoProcessor

        print(f"[intervene] Loading processor from {self.model_path} ...")
        self.processor = AutoProcessor.from_pretrained(
            str(self.model_path), local_files_only=True,
        )

        print(f"[intervene] Loading model (device_map={self.device_map}, "
              f"dtype={self.torch_dtype}) ...")
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            device_map=self.device_map,
            torch_dtype=_resolve_dtype(self.torch_dtype),
        )
        self.model.eval()

        self._layers = find_decoder_layers(self.model)
        print(f"[intervene] {len(self._layers)} decoder layers found.")

    def load_cav(self, layer_idx: int) -> np.ndarray:
        cav_path = self.probes_dir / f"cav_layer_{layer_idx}.npy"
        if not cav_path.exists():
            raise FileNotFoundError(
                f"CAV not found: {cav_path}. Run the probe step first."
            )
        cav = np.load(cav_path)
        norm = np.linalg.norm(cav)
        print(f"[intervene] Loaded CAV for layer {layer_idx}  "
              f"(dim={cav.shape[0]}, norm={norm:.4f})")
        return cav

    def _build_prompt(self, text: str, with_instruction: bool = True) -> str:
        if with_instruction:
            content = f"{text}\n\n{CONTINUATION_INSTRUCTION}"
        else:
            content = text
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        try:
            return self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        except Exception:
            return text

    @torch.no_grad()
    def measure_residual_norm(
        self, text: str, layer_idx: int,
    ) -> float:
        """Run a single forward pass and measure mean ||h|| at the target layer."""
        captured: dict[str, torch.Tensor] = {}

        def hook_fn(_m: Any, _i: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            captured["h"] = h.detach()

        handle = self._layers[layer_idx].register_forward_hook(hook_fn)
        try:
            prompt = self._build_prompt(text)
            inputs = self.processor(text=prompt, return_tensors="pt")
            device = getattr(self.model, "device", None)
            if device is not None:
                inputs = {
                    k: v.to(device) if hasattr(v, "to") else v
                    for k, v in inputs.items()
                }
            self.model(**inputs)
            h = captured["h"].float()
            return float(h.norm(dim=-1).mean().item())
        finally:
            handle.remove()

    @staticmethod
    def _make_steering_hook(
        cav_tensor: torch.Tensor,
        alpha: float,
        strategy: str = "prefill",
        first_k: int = 5,
    ):
        """Return a forward hook that adds α·CAV to hidden states.

        Parameters
        ----------
        cav_tensor  : (D,) unit-norm concept vector
        alpha       : raw scaling coefficient; ||delta|| = alpha
        strategy    : "prefill" | "every_step" | "first_k"
        first_k     : generation steps to inject (only for "first_k")
        """
        call_count = [0]

        def hook_fn(module: Any, input: Any, output: Any):
            h = output[0] if isinstance(output, tuple) else output
            seq_len = h.shape[1]
            call_count[0] += 1

            is_prefill = seq_len > 1
            step = call_count[0]

            should_inject = False
            if strategy == "prefill":
                should_inject = is_prefill
            elif strategy == "every_step":
                should_inject = True
            elif strategy == "first_k":
                should_inject = is_prefill or (step <= first_k + 1)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            if not should_inject:
                return output

            device = h.device
            dtype = h.dtype
            v = cav_tensor.to(device=device, dtype=dtype)

            delta = alpha * v
            h = h + delta.unsqueeze(0).unsqueeze(0)

            if isinstance(output, tuple):
                return (h,) + output[1:]
            return h

        return hook_fn

    @torch.no_grad()
    def generate(
        self,
        text: str,
        layer_idx: int,
        cav: np.ndarray,
        alpha: float,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        strategy: str = "prefill",
        first_k: int = 5,
        with_instruction: bool = True,
    ) -> str:
        """Generate text with optional CAV injection."""
        if self.model is None:
            raise RuntimeError("Call load_model() first.")

        cav_tensor = torch.from_numpy(cav).float()

        if alpha != 0:
            hook_fn = self._make_steering_hook(
                cav_tensor, alpha,
                strategy=strategy,
                first_k=first_k,
            )
            handle = self._layers[layer_idx].register_forward_hook(hook_fn)
        else:
            handle = None

        try:
            prompt = self._build_prompt(text, with_instruction=with_instruction)
            inputs = self.processor(text=prompt, return_tensors="pt")
            input_len = inputs["input_ids"].shape[-1]

            device = getattr(self.model, "device", None)
            if device is not None:
                inputs = {
                    k: v.to(device) if hasattr(v, "to") else v
                    for k, v in inputs.items()
                }

            gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
            if temperature > 0:
                gen_kwargs.update({
                    "do_sample": True,
                    "temperature": temperature,
                    "top_p": top_p,
                })
            else:
                gen_kwargs["do_sample"] = False

            output_ids = self.model.generate(**inputs, **gen_kwargs)
            new_ids = output_ids[0][input_len:]

            tokenizer = getattr(self.processor, "tokenizer", None) or self.processor
            text_out = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            return text_out

        finally:
            if handle is not None:
                handle.remove()

    def run_experiment(
        self,
        prompts: list[str],
        layer_idx: int = 16,
        alphas: list[float] | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        strategy: str = "prefill",
        first_k: int = 5,
    ) -> list[dict]:
        """Run the full causal intervention experiment."""
        if alphas is None:
            alphas = DEFAULT_ALPHAS

        cav = self.load_cav(layer_idx)

        print(f"[intervene] Measuring residual stream norm at layer {layer_idx} ...")
        norms = []
        for p in prompts[:3]:
            n = self.measure_residual_norm(p, layer_idx)
            norms.append(n)
        h_norm = float(np.mean(norms))
        print(f"[intervene] Mean ||h|| at layer {layer_idx} = {h_norm:.1f}")
        for a in alphas:
            if a > 0:
                print(f"[intervene]   α={a:<6} → ||delta||/||h|| = {a/h_norm*100:.1f}%")

        results: list[dict] = []

        total = len(prompts) * len(alphas)
        print(f"\n[intervene] Running {total} generations "
              f"({len(prompts)} prompts × {len(alphas)} alphas) "
              f"on layer {layer_idx}")
        print(f"[intervene] Strategy: {strategy}"
              + (f" (first_k={first_k})" if strategy == "first_k" else ""))
        print(f"[intervene] Temperature: {temperature}")
        print(f"[intervene] Max new tokens: {max_new_tokens}\n")

        for p_idx, prompt in enumerate(prompts):
            print(f"{'='*70}")
            print(f"  Prompt [{p_idx+1}/{len(prompts)}]: {prompt}")
            print(f"{'='*70}")

            for alpha in alphas:
                t0 = time.time()
                output = self.generate(
                    text=prompt,
                    layer_idx=layer_idx,
                    cav=cav,
                    alpha=alpha,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    strategy=strategy,
                    first_k=first_k,
                )
                elapsed = time.time() - t0

                if alpha == 0:
                    tag = "BASELINE"
                else:
                    pct = alpha / h_norm * 100
                    tag = f"α={alpha} ({pct:.1f}% of ||h||)"
                print(f"\n  [{tag}] (layer={layer_idx}, {elapsed:.1f}s)")
                print(f"  {'-'*60}")
                for line in output.split('\n'):
                    print(f"  | {line}")
                print(f"  {'-'*60}\n")

                results.append({
                    "prompt": prompt,
                    "layer_idx": layer_idx,
                    "alpha": alpha,
                    "strategy": strategy,
                    "h_norm": round(h_norm, 1),
                    "perturbation_pct": round(alpha / h_norm * 100, 2) if alpha else 0,
                    "temperature": temperature,
                    "max_new_tokens": max_new_tokens,
                    "output": output,
                    "elapsed_seconds": round(elapsed, 2),
                })

        return results


def save_results(results: list[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "causal_intervention",
        "description": (
            "Inject signaling-game CAV vector into model hidden states "
            "during generation to test causal effect of the concept direction."
        ),
        "formula": "h_new = h_original + α · v_signaling_game  (||v||=1)",
        "n_trials": len(results),
        "results": results,
    }

    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[intervene] Results saved → {output_path}")


def print_comparison_table(results: list[dict]) -> None:
    """Print a concise comparison table grouped by prompt."""
    prompts = []
    seen = set()
    for r in results:
        p = r["prompt"]
        if p not in seen:
            prompts.append(p)
            seen.add(p)

    for prompt in prompts:
        print(f"\n{'='*70}")
        print(f"  Prompt: {prompt}")
        print(f"{'='*70}")
        trials = [r for r in results if r["prompt"] == prompt]
        for t in trials:
            alpha = t["alpha"]
            output = t["output"]
            pct = t.get("perturbation_pct", 0)
            if alpha == 0:
                tag = "BASELINE     "
            else:
                tag = f"α={alpha:<4} ({pct:>4.1f}%)"
            preview = output[:120].replace('\n', ' ')
            if len(output) > 120:
                preview += "..."
            print(f"  [{tag}]  {preview}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Causal Intervention: inject CAV into model forward pass "
            "to validate concept vectors."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Default: prefill-only, layer 16, alpha 0-60\n"
            "  python -m tcav.intervene\n\n"
            "  # Custom alpha range\n"
            "  python -m tcav.intervene --layer 16 --alpha 0 5 10 20 40\n\n"
            "  # Multiple layers\n"
            "  python -m tcav.intervene --layer 16 24 25 30\n\n"
            "  # Every-step mode (needs small alpha because it accumulates)\n"
            "  python -m tcav.intervene --strategy every_step --alpha 0 2 5\n"
        ),
    )
    parser.add_argument("--model-path", default="./gemma-4-31b-it")
    parser.add_argument("--probes-dir", default="./outputs/probes")
    parser.add_argument("--output-dir", default="./outputs/intervention")

    parser.add_argument(
        "--prompt", nargs="*", default=None,
        help="Custom neutral prompts. If not set, uses built-in defaults.",
    )
    parser.add_argument(
        "--layer", nargs="+", type=int, default=[16],
        metavar="L",
        help="Decoder layer(s) for injection (default: 16)",
    )
    parser.add_argument(
        "--multi-layer", nargs="*", type=int, default=None,
        metavar="L",
        help="Alias for --layer. If set, overrides --layer.",
    )
    parser.add_argument(
        "--alpha", nargs="*", type=float, default=None,
        help=(
            "Scaling coefficients (raw). ||delta|| = alpha. "
            "Mean ||h|| is printed for reference so you can gauge the "
            "perturbation fraction. Default: 0 5 10 20 40 60"
        ),
    )
    parser.add_argument(
        "--strategy", default="prefill",
        choices=["prefill", "every_step", "first_k"],
        help=(
            "When to inject. 'prefill' = once during prompt encoding "
            "(recommended). 'every_step' = at every generation step "
            "(cumulative, needs tiny alpha). 'first_k' = prefill + first "
            "K generation steps. Default: prefill."
        ),
    )
    parser.add_argument(
        "--first-k", type=int, default=5,
        help="Steps to inject for 'first_k' strategy (default: 5)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="Sampling temperature. 0 = greedy (default: 0 for reproducibility)",
    )
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto",
                        choices=["auto", "float16", "bfloat16", "float32"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    prompts = args.prompt if args.prompt else DEFAULT_NEUTRAL_PROMPTS
    alphas = args.alpha if args.alpha else DEFAULT_ALPHAS
    layers = args.multi_layer if args.multi_layer else list(args.layer)

    if 0 not in alphas:
        alphas = [0] + alphas

    print("=" * 70)
    print("  Causal Intervention Experiment")
    print("  h_new = h_original + α · v_signaling_game")
    print("=" * 70)
    print(f"  Model:       {args.model_path}")
    print(f"  Probes:      {args.probes_dir}")
    print(f"  Layers:      {layers}")
    print(f"  Alphas:      {alphas}")
    print(f"  Strategy:    {args.strategy}"
          + (f" (first_k={args.first_k})" if args.strategy == "first_k" else ""))
    print(f"  Prompts:     {len(prompts)} neutral texts")
    print(f"  Temperature: {args.temperature}")
    print("=" * 70)

    interv = CausalIntervention(
        model_path=args.model_path,
        probes_dir=args.probes_dir,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
    )
    interv.load_model()

    all_results: list[dict] = []

    for layer_idx in layers:
        print(f"\n\n{'#'*70}")
        print(f"#  Layer {layer_idx}")
        print(f"{'#'*70}")

        results = interv.run_experiment(
            prompts=prompts,
            layer_idx=layer_idx,
            alphas=alphas,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            strategy=args.strategy,
            first_k=args.first_k,
        )
        all_results.extend(results)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_results(all_results, out_dir / "intervention_results.json")

    print("\n\n")
    print("=" * 70)
    print("  COMPARISON SUMMARY")
    print("=" * 70)
    print_comparison_table(all_results)

    del interv.model, interv.processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\n[intervene] Done. Full results → {out_dir / 'intervention_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
