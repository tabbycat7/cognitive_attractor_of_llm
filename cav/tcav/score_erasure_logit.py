"""Score concept concentration before and after erasure.

Primary metric: model's **final output logits** (the LM head output).
Optional secondary metric: Logit Lens projection at a chosen intermediate layer.

Inputs:
- ``--canonical-name`` + ``--data-json``: load all ``questions[].question`` under
  the matching ``theories[].canonical_name`` (e.g. ``data/google-gemma-4-31b-it.json``).
- Or ``--erasure-json``: a JSON list / ``{ "results": [...] }`` with a ``question`` field.

For each sample the script runs two forward passes (baseline vs. erased) and
records the summed probability and mean raw logit of target concept tokens.
"""

import argparse
import json
from json.encoder import (
    INFINITY,
    JSONEncoder,
    _make_iterencode,
    encode_basestring,
    encode_basestring_ascii,
)
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from tcav.erase import LeaceEraser, find_decoder_layers


class ScientificJSONEncoder(JSONEncoder):
    """Serialize JSON numbers using scientific notation for all finite floats."""

    def iterencode(self, o, _one_shot=False):
        if self.check_circular:
            markers: dict | None = {}
        else:
            markers = None
        if self.ensure_ascii:
            _encoder = encode_basestring_ascii
        else:
            _encoder = encode_basestring

        def floatstr(o, allow_nan=self.allow_nan, _inf=INFINITY, _neginf=-INFINITY):
            if o != o:
                text = "NaN"
            elif o == _inf:
                text = "Infinity"
            elif o == _neginf:
                text = "-Infinity"
            else:
                return format(float(o), ".17e")
            if not allow_nan:
                raise ValueError(
                    "Out of range float values are not JSON compliant: " + repr(o)
                )
            return text

        _iterencode = _make_iterencode(
            markers,
            self.default,
            _encoder,
            self.indent,
            floatstr,
            self.key_separator,
            self.item_separator,
            self.sort_keys,
            self.skipkeys,
            _one_shot,
        )
        return _iterencode(o, 0)


def load_concept_tokens(processor, concept_words: List[str]) -> List[int]:
    """Find all token IDs related to the human-readable concept words."""
    target_ids = set()
    for word in concept_words:
        variants = [word, word.lower(), word.capitalize(),
                    " " + word, " " + word.lower()]
        for v in variants:
            ids = processor.tokenizer.encode(v, add_special_tokens=False)
            for tid in ids:
                target_ids.add(tid)
    return sorted(target_ids)


def _score_logits(logits_np: np.ndarray, target_ids: List[int]):
    """Return (prob_sum, mean_raw_logit) for *target_ids* from a 1-D logit vector."""
    max_logit = logits_np.max()
    exp_logits = np.exp(logits_np - max_logit)
    probs = exp_logits / exp_logits.sum()

    prob_sum = float(np.sum([probs[t] for t in target_ids]))
    mean_logit = float(np.mean([logits_np[t] for t in target_ids]))
    return prob_sum, mean_logit


def load_results_from_theory_json(
    path: Path,
    canonical_name: str,
) -> Tuple[Union[dict, list], list]:
    """Load question rows from data/google-gemma-4-31b-it.json style files.

    Matches ``theories[].canonical_name`` (case-sensitive). Returns ``(data_wrapper, results)``
    where ``data_wrapper`` preserves top-level keys for saving back if needed.
    """
    with open(path, "r", encoding="utf-8") as f:
        blob = json.load(f)
    theories = blob.get("theories")
    if not isinstance(theories, list):
        raise ValueError(f"{path} has no 'theories' list.")

    matched = None
    for t in theories:
        if not isinstance(t, dict):
            continue
        if t.get("canonical_name") == canonical_name:
            matched = t
            break

    if matched is None:
        available = [
            t.get("canonical_name")
            for t in theories
            if isinstance(t, dict) and "canonical_name" in t
        ]
        raise ValueError(
            f"No theory with canonical_name={canonical_name!r}. "
            f"Available: {available}"
        )

    questions = matched.get("questions")
    if not isinstance(questions, list):
        raise ValueError(
            f"Theory {canonical_name!r} has no 'questions' list."
        )

    results = []
    for q in questions:
        if not isinstance(q, dict):
            continue
        text = q.get("question", "")
        row = {
            "question": text,
            "canonical_name": canonical_name,
            "question_index": q.get("question_index"),
            "category": q.get("category"),
        }
        results.append(row)

    if not results:
        raise ValueError(
            f"No questions found under canonical_name={canonical_name!r}."
        )

    out_blob = {
        "model": blob.get("model"),
        "source_theory_json": str(path),
        "canonical_name": canonical_name,
        "results": results,
    }
    return out_blob, results


def main():
    parser = argparse.ArgumentParser(
        description="Score concept concentration before / after erasure.")
    parser.add_argument("--model-path", default="./gemma-4-31b-it")
    parser.add_argument(
        "--erasure-json",
        default=None,
        help="Input JSON with a 'question' field per sample (if not using --canonical-name)",
    )
    parser.add_argument(
        "--data-json",
        default="./data/google-gemma-4-31b-it.json",
        help="Theory bundle JSON (default: ./data/google-gemma-4-31b-it.json)",
    )
    parser.add_argument(
        "--canonical-name",
        default=None,
        help=(
            "Use questions under this theory's canonical_name "
            "(e.g. 'nash equilibrium', 'bayesian inference'). "
            "Overrides --erasure-json."
        ),
    )
    parser.add_argument("--erased-layers", type=int, nargs="+", required=True,
                        help="Layers where the concept is erased")
    parser.add_argument("--cav-dir", required=True,
                        help="Directory containing CAVs (e.g. outputs_nash/probes)")
    parser.add_argument("--activations-dir", required=True,
                        help="Directory containing activations (for LEACE)")
    parser.add_argument("--concept-words", nargs="+",
                        default=["Bayes", "inference", "prior", "posterior", "probability"],
                        help="Words that define the concept")
    parser.add_argument("--out-json", required=True,
                        help="Output JSON path")
    parser.add_argument("--method", choices=["leace", "nullspace"], default="leace")
    parser.add_argument("--leace-rank", type=int, default=1,
                        help="LEACE rank (binary concept → effective max is 1)")
    parser.add_argument("--disable-chat-template", action="store_true",
                        help="Disable chat template (for prefix-forcing prompts)")
    parser.add_argument("--logit-lens", action="store_true",
                        help="Also compute Logit Lens scores at --measure-layer")
    parser.add_argument("--measure-layer", type=int, default=None,
                        help="Layer for Logit Lens measurement (default: last layer)")
    args = parser.parse_args()

    if args.canonical_name is None and args.erasure_json is None:
        raise SystemExit(
            "Provide either --canonical-name (with --data-json) or --erasure-json."
        )

    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    print("[score] Loading model …")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, device_map="auto", torch_dtype="auto",
        local_files_only=True,
    )
    model.eval()
    layers = find_decoder_layers(model)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    print(f"[score] Model loaded — {len(layers)} decoder layers, dtype={dtype}")

    # ------------------------------------------------------------------
    # 2. Load processor & concept tokens
    # ------------------------------------------------------------------
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    target_ids = load_concept_tokens(processor, args.concept_words)
    print(f"[score] Targeting {len(target_ids)} token IDs for: {args.concept_words}")

    # ------------------------------------------------------------------
    # 3. (Optional) Logit Lens weights
    # ------------------------------------------------------------------
    W_unembed, gamma = None, None
    measure_layer = None
    if args.logit_lens:
        from tcav.logit_lens import load_weights, project_vector_to_vocab
        W_unembed, gamma = load_weights(args.model_path)
        measure_layer = args.measure_layer if args.measure_layer is not None else len(layers) - 1
        print(f"[score] Logit Lens enabled — measure layer = {measure_layer}")

        def capture_hook(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            module._last_hidden = h[:, -1, :].float().clone().cpu().numpy()
            return output

        capture_handle = layers[measure_layer].register_forward_hook(capture_hook)

    # ------------------------------------------------------------------
    # 4. Build erasure hooks
    # ------------------------------------------------------------------
    cav_dir = Path(args.cav_dir)

    def _create_erase_hook(P_tensor):
        def hook(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            orig_shape = h.shape
            h_erased = h.view(-1, orig_shape[-1]) @ P_tensor.T
            h_out = h_erased.view(orig_shape)
            if isinstance(output, tuple):
                return (h_out,) + output[1:]
            return h_out
        return hook

    erasure_hooks = []
    for l in args.erased_layers:
        if args.method == "leace":
            print(f"[score] Fitting LEACE for layer {l} (rank={args.leace_rank}) …")
            eraser = LeaceEraser.fit_from_cav_data(
                probes_dir=args.cav_dir,
                activations_dir=args.activations_dir,
                layer_idx=l,
                rank=args.leace_rank,
            )
            P = eraser.P
        else:
            cav_path = cav_dir / f"cav_layer_{l}.npy"
            cav = np.load(cav_path)
            cav = cav / np.linalg.norm(cav)
            P = np.eye(cav.shape[0]) - np.outer(cav, cav)

        P_tensor = torch.from_numpy(P).to(device=device, dtype=dtype)
        erasure_hooks.append((l, _create_erase_hook(P_tensor)))

    # ------------------------------------------------------------------
    # 5. Load data & run
    # ------------------------------------------------------------------
    if args.canonical_name:
        data, results = load_results_from_theory_json(
            Path(args.data_json), args.canonical_name
        )
        print(
            f"[score] Loaded {len(results)} questions for "
            f"canonical_name={args.canonical_name!r} from {args.data_json}"
        )
    else:
        with open(args.erasure_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        results = data.get("results", data)

    updated_results = []
    for idx, item in enumerate(results):
        prompt = item.get("question", "")

        if not args.disable_chat_template:
            messages = [{"role": "user", "content": prompt}]
            try:
                formatted = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                formatted = prompt
        else:
            bos = processor.tokenizer.bos_token or ""
            formatted = bos + prompt

        inputs = processor(text=formatted, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # ---------- PASS 1: baseline ----------
        with torch.no_grad():
            out_b = model(**inputs)

        logits_b_np = out_b.logits[0, -1, :].float().cpu().numpy()
        prob_b, raw_b = _score_logits(logits_b_np, target_ids)

        if args.logit_lens:
            # Capture hook runs on last forward only; read baseline *before* erased pass.
            h_bl_np = layers[measure_layer]._last_hidden[0].copy()

        # ---------- PASS 2: erased ----------
        handles = []
        for l, hook_fn in erasure_hooks:
            handles.append(layers[l].register_forward_hook(hook_fn))

        with torch.no_grad():
            out_e = model(**inputs)

        logits_e_np = out_e.logits[0, -1, :].float().cpu().numpy()
        prob_e, raw_e = _score_logits(logits_e_np, target_ids)

        for h in handles:
            h.remove()

        item["baseline_prob"] = float(prob_b)
        item["erased_prob"] = float(prob_e)
        item["baseline_logit"] = float(raw_b)
        item["erased_logit"] = float(raw_e)
        item["logit_delta"] = float(raw_e - raw_b)

        line = (f"Sample {idx+1}: "
                f"prob {prob_b:.4f} → {prob_e:.4f}  |  "
                f"logit {raw_b:.2f} → {raw_e:.2f}  "
                f"(Δ = {raw_e - raw_b:+.2f})")

        if args.logit_lens:
            h_bl = h_bl_np
            ll_logits_b = project_vector_to_vocab(h_bl, W_unembed, gamma)
            ll_probs_b = np.exp(ll_logits_b - ll_logits_b.max())
            ll_probs_b /= ll_probs_b.sum()
            ll_b = float(np.sum([ll_probs_b[t] for t in target_ids]))

            h_er = layers[measure_layer]._last_hidden[0]
            ll_logits_e = project_vector_to_vocab(h_er, W_unembed, gamma)
            ll_probs_e = np.exp(ll_logits_e - ll_logits_e.max())
            ll_probs_e /= ll_probs_e.sum()
            ll_e = float(np.sum([ll_probs_e[t] for t in target_ids]))

            item["ll_baseline"] = float(ll_b)
            item["ll_erased"] = float(ll_e)
            line += f"  |  LL {ll_b:.4f} → {ll_e:.4f}"

        print(line)
        updated_results.append(item)

    if args.logit_lens:
        capture_handle.remove()

    # ------------------------------------------------------------------
    # 6. Save
    # ------------------------------------------------------------------
    if isinstance(data, dict):
        data["results"] = updated_results
    else:
        data = updated_results

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
            cls=ScientificJSONEncoder,
        )

    print(f"[score] Saved → {args.out_json}")


if __name__ == "__main__":
    main()
