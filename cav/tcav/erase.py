"""Concept Erasure — remove concept directions from hidden states.

Three methods are supported:

1. **Nullspace projection** (original):
       h_new = h − (h · v) · v
   Projects onto the nullspace of the CAV.  Simple, fast, but only removes
   the single SVM-derived direction.

2. **LEACE** (Belrose et al., 2023 — *Perfect Linear Concept Erasure in
   Closed Form*):
       h_new = P @ h
   Computes the information-theoretically optimal rank-k projection that
   makes the concept linearly unpredictable from the activations while
   removing the fewest dimensions.  Requires cached activations.

3. **Iterative LEACE** (INLP-style deflation with LEACE):
       Repeat:  train probe → LEACE erase → project activations
   until probe accuracy drops below a threshold.  Discovers *all* linear
   directions that encode the concept, not just the most salient one.
   The composite projector P_total = P_k ∘ … ∘ P_1 can be used as a
   single hook for comprehensive concept erasure.

Experimental design
-------------------
1.  **On-concept probes**: reasoning questions about the target concept.
    After erasure the model should fail or confuse the concept.
2.  **Off-concept probes**: questions about unrelated topics.
    After erasure these should remain intact, proving specificity.

Usage:
    python -m tcav.erase --model-path ./gemma-4-31b-it
    python -m tcav.erase --layer 16 --method leace
    python -m tcav.erase --layer 16 25 --on-concept-file ./my_on.json
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.linalg import svd as scipy_svd


# ---------------------------------------------------------------------------
# LEACE — Perfect Linear Concept Erasure in Closed Form
# (Belrose et al., 2023)
#
# Given activations X ∈ ℝ^{n×d} and binary concept labels z ∈ {0,1}^n,
# LEACE computes the rank-k projection that makes z linearly unpredictable
# from X while removing the fewest dimensions possible.
#
# Core formula:
#   Σ_xz  = E[x zᵀ] − E[x] E[z]ᵀ          (cross-covariance)
#   Σ_x   = E[x xᵀ] − E[x] E[x]ᵀ          (activation covariance)
#   Σ_x^{-1/2} Σ_xz  →  SVD  →  top-k left singular vectors  →  erase dirs
#   P = I − Σ_x^{1/2} U_k U_kᵀ Σ_x^{-1/2}  (the LEACE projector)
#
# For a single binary concept the rank is 1, so this simplifies to erasing
# one direction — but that direction is the *optimal* one, not just the SVM
# normal.
# ---------------------------------------------------------------------------

class LeaceEraser:
    """Closed-form LEACE projector fitted on cached activations + labels."""

    def __init__(self, proj_matrix: np.ndarray, erased_dirs: np.ndarray):
        self.P = proj_matrix          # (d, d) — the idempotent projector
        self.erased_dirs = erased_dirs  # (k, d) — directions removed

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        z: np.ndarray,
        *,
        rank: int | None = None,
        shrinkage: float = 1e-4,
    ) -> "LeaceEraser":
        """Fit the LEACE eraser from activations and concept labels.

        Parameters
        ----------
        X : (n, d) activation matrix (float64 recommended)
        z : (n,)   binary concept labels  (0 / 1)
        rank : number of directions to erase.  ``None`` = min(concept_dim, d),
               which is 1 for a single binary concept.
        shrinkage : Tikhonov regularisation added to Σ_x before inversion.
        """
        X = X.astype(np.float64)
        z = z.astype(np.float64).ravel()
        n, d = X.shape

        if rank is None:
            rank = 1  # binary concept → single direction

        x_mean = X.mean(axis=0)                       # (d,)
        z_mean = z.mean()                              # scalar

        X_c = X - x_mean                               # centred
        z_c = z - z_mean                                # centred

        # Cross-covariance  Σ_xz  (d, 1)
        sigma_xz = (X_c.T @ z_c[:, None]) / n          # (d, 1)

        # Activation covariance  Σ_x  (d, d)  with shrinkage
        sigma_x = (X_c.T @ X_c) / n + shrinkage * np.eye(d)

        # Σ_x^{-1/2} via eigendecomposition
        eigvals, eigvecs = np.linalg.eigh(sigma_x)
        eigvals = np.clip(eigvals, 1e-12, None)
        inv_sqrt_vals = 1.0 / np.sqrt(eigvals)
        sqrt_vals = np.sqrt(eigvals)

        sigma_x_inv_sqrt = (eigvecs * inv_sqrt_vals) @ eigvecs.T   # (d, d)
        sigma_x_sqrt = (eigvecs * sqrt_vals) @ eigvecs.T           # (d, d)

        # Whitened cross-covariance → SVD to get top-k directions
        M = sigma_x_inv_sqrt @ sigma_xz                # (d, 1)
        U, S, _ = scipy_svd(M, full_matrices=False)     # U: (d, 1)
        U_k = U[:, :rank]                               # (d, k)

        # LEACE projector:  P = I − Σ_x^{1/2} U_k U_kᵀ Σ_x^{-1/2}
        A = sigma_x_sqrt @ U_k                          # (d, k)
        B = sigma_x_inv_sqrt.T @ U_k                    # (d, k)
        P = np.eye(d) - A @ B.T                         # (d, d)

        # The actual directions erased (in original space)
        erased_dirs = A.T  # (k, d) — each row is one erased direction
        norms = np.linalg.norm(erased_dirs, axis=1, keepdims=True)
        erased_dirs = erased_dirs / (norms + 1e-12)

        return cls(proj_matrix=P.astype(np.float32), erased_dirs=erased_dirs.astype(np.float32))

    @classmethod
    def fit_from_cav_data(
        cls,
        probes_dir: str | Path,
        activations_dir: str | Path,
        layer_idx: int,
        *,
        rank: int | None = None,
        shrinkage: float = 1e-4,
    ) -> "LeaceEraser":
        """Convenience: load cached activations and fit LEACE for one layer."""
        pos_path = Path(activations_dir) / "positive" / f"layer_{layer_idx}.npy"
        neg_path = Path(activations_dir) / "negative" / f"layer_{layer_idx}.npy"

        if not pos_path.exists() or not neg_path.exists():
            raise FileNotFoundError(
                f"Activation files not found for layer {layer_idx}. "
                f"Expected:\n  {pos_path}\n  {neg_path}\n"
                "Run the extraction step first."
            )

        pos = np.load(pos_path)
        neg = np.load(neg_path)
        X = np.concatenate([pos, neg], axis=0)
        z = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])

        print(f"[leace] Fitting LEACE for layer {layer_idx}  "
              f"(n={len(X)}, d={X.shape[1]}, rank={rank or 1})")
        eraser = cls.fit(X, z, rank=rank, shrinkage=shrinkage)
        print(f"[leace] Projector ready  ||P||_F = {np.linalg.norm(eraser.P):.2f}")
        return eraser


# ---------------------------------------------------------------------------
# Iterative LEACE — INLP-style deflation with LEACE projectors
# ---------------------------------------------------------------------------

@dataclass
class IterationRecord:
    """One round of the iterative probe-then-erase loop."""
    iteration: int
    probe_accuracy: float
    probe_accuracy_std: float
    cav: np.ndarray              # SVM-derived CAV in the *current* subspace
    leace_dir: np.ndarray        # LEACE optimal direction erased this round
    projector: np.ndarray        # rank-1 LEACE projector P_i  (d, d)

    def to_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "probe_accuracy": self.probe_accuracy,
            "probe_accuracy_std": self.probe_accuracy_std,
            "cav_norm": float(np.linalg.norm(self.cav)),
            "leace_dir_norm": float(np.linalg.norm(self.leace_dir)),
        }


class IterativeLeaceEraser:
    """Iterative deflation: repeatedly probe → LEACE-erase → re-probe.

    Discovers *all* linearly-encoded concept directions and produces a
    composite projector that erases all of them simultaneously.

    Algorithm
    ---------
    1. X_pos, X_neg ← original activations
    2. for i = 1 … max_iter:
           a. Train SVM probe on (X_pos, X_neg); record accuracy
           b. If accuracy < threshold → stop (concept fully erased)
           c. Fit rank-1 LEACE on [X_pos; X_neg] with labels
           d. X_pos ← P_i @ X_pos^T)^T ;  X_neg ← (P_i @ X_neg^T)^T
    3. P_total = P_k @ … @ P_1   (composite projector)
    """

    def __init__(
        self,
        composite_projector: np.ndarray,
        iterations: list[IterationRecord],
        layer_idx: int = -1,
    ):
        self.P_total = composite_projector     # (d, d)
        self.iterations = iterations
        self.layer_idx = layer_idx
        self.n_directions = len(iterations)

    @classmethod
    def fit(
        cls,
        pos_acts: np.ndarray,
        neg_acts: np.ndarray,
        *,
        max_iter: int = 20,
        accuracy_threshold: float = 0.55,
        shrinkage: float = 1e-4,
        probe_n_folds: int = 5,
        probe_C: float = 1.0,
        probe_max_iter: int = 10_000,
        layer_idx: int = -1,
    ) -> "IterativeLeaceEraser":
        """Run the iterative probe-erase loop.

        Parameters
        ----------
        pos_acts : (n_pos, d) positive-concept activations
        neg_acts : (n_neg, d) negative-concept activations
        max_iter : maximum number of deflation rounds
        accuracy_threshold : stop when probe accuracy falls below this
        shrinkage : LEACE Tikhonov regularisation
        probe_* : forwarded to ``train_probe``
        """
        from tcav.probe import train_probe

        X_pos = pos_acts.astype(np.float64).copy()
        X_neg = neg_acts.astype(np.float64).copy()
        d = X_pos.shape[1]

        P_total = np.eye(d, dtype=np.float64)
        iterations: list[IterationRecord] = []

        for i in range(max_iter):
            probe_result = train_probe(
                X_pos.astype(np.float32),
                X_neg.astype(np.float32),
                n_folds=probe_n_folds,
                C=probe_C,
                max_iter=probe_max_iter,
            )
            acc = probe_result.accuracy_mean
            acc_std = probe_result.accuracy_std
            cav = probe_result.cav

            print(f"  [iter {i}] probe accuracy = {acc:.4f} ± {acc_std:.4f}")

            if acc < accuracy_threshold:
                print(f"  [iter {i}] accuracy below threshold "
                      f"({acc:.4f} < {accuracy_threshold}), stopping.")
                break

            X_all = np.concatenate([X_pos, X_neg], axis=0)
            z = np.concatenate([
                np.ones(len(X_pos)),
                np.zeros(len(X_neg)),
            ])
            leace = LeaceEraser.fit(X_all, z, rank=1, shrinkage=shrinkage)
            P_i = leace.P.astype(np.float64)
            leace_dir = leace.erased_dirs[0]

            iterations.append(IterationRecord(
                iteration=i,
                probe_accuracy=acc,
                probe_accuracy_std=acc_std,
                cav=cav.copy(),
                leace_dir=leace_dir.copy(),
                projector=P_i.astype(np.float32),
            ))

            P_total = P_i @ P_total

            X_pos = (P_i @ X_pos.T).T
            X_neg = (P_i @ X_neg.T).T

            cos_sim = abs(float(np.dot(cav.ravel(), leace_dir.ravel())))
            print(f"           LEACE dir ↔ SVM CAV cosine = {cos_sim:.4f}")

        if not iterations:
            print(f"  [iterative-leace] Probe was already below threshold "
                  f"at iteration 0. Returning identity projector.")
            return cls(
                composite_projector=np.eye(d, dtype=np.float32),
                iterations=[],
                layer_idx=layer_idx,
            )

        final_probe = train_probe(
            X_pos.astype(np.float32),
            X_neg.astype(np.float32),
            n_folds=probe_n_folds,
            C=probe_C,
            max_iter=probe_max_iter,
        )
        print(f"  [final] residual probe accuracy = "
              f"{final_probe.accuracy_mean:.4f} ± {final_probe.accuracy_std:.4f}")
        print(f"  [iterative-leace] Erased {len(iterations)} directions, "
              f"||P_total||_F = {np.linalg.norm(P_total):.2f}")

        return cls(
            composite_projector=P_total.astype(np.float32),
            iterations=iterations,
            layer_idx=layer_idx,
        )

    @classmethod
    def fit_from_cached(
        cls,
        activations_dir: str | Path,
        layer_idx: int,
        **kwargs,
    ) -> "IterativeLeaceEraser":
        """Load cached activations and run iterative LEACE for one layer."""
        pos_path = Path(activations_dir) / "positive" / f"layer_{layer_idx}.npy"
        neg_path = Path(activations_dir) / "negative" / f"layer_{layer_idx}.npy"

        if not pos_path.exists() or not neg_path.exists():
            raise FileNotFoundError(
                f"Activation files not found for layer {layer_idx}. "
                f"Expected:\n  {pos_path}\n  {neg_path}\n"
                "Run the extraction step first."
            )

        pos = np.load(pos_path)
        neg = np.load(neg_path)

        print(f"\n[iterative-leace] Layer {layer_idx}  "
              f"(n_pos={len(pos)}, n_neg={len(neg)}, d={pos.shape[1]})")
        print(f"{'─'*50}")

        result = cls.fit(pos, neg, layer_idx=layer_idx, **kwargs)
        result.layer_idx = layer_idx
        return result

    def to_leace_eraser(self) -> LeaceEraser:
        """Convert to a standard LeaceEraser for use in existing hooks."""
        all_dirs = np.stack([it.leace_dir for it in self.iterations], axis=0)
        return LeaceEraser(
            proj_matrix=self.P_total,
            erased_dirs=all_dirs.astype(np.float32),
        )

    def summary_dict(self) -> dict:
        return {
            "layer_idx": self.layer_idx,
            "n_directions_erased": self.n_directions,
            "iterations": [it.to_dict() for it in self.iterations],
            "P_total_frobenius_norm": float(np.linalg.norm(self.P_total)),
        }


def save_iterative_leace_results(
    results: dict[int, IterativeLeaceEraser],
    output_dir: str | Path,
) -> None:
    """Save iterative LEACE results: composite projectors, per-iter CAVs, summary."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for layer_idx, eraser in sorted(results.items()):
        np.save(
            output_dir / f"P_total_layer_{layer_idx}.npy",
            eraser.P_total,
        )
        for it in eraser.iterations:
            np.save(
                output_dir / f"cav_layer_{layer_idx}_iter_{it.iteration}.npy",
                it.cav,
            )
            np.save(
                output_dir / f"leace_dir_layer_{layer_idx}_iter_{it.iteration}.npy",
                it.leace_dir,
            )
        summary.append(eraser.summary_dict())

    (output_dir / "iterative_leace_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(f"[iterative-leace] Saved results → {output_dir}")


# ---------------------------------------------------------------------------
# Built-in evaluation probes (default paths — override via CLI)
# ---------------------------------------------------------------------------

DEFAULT_ON_CONCEPT_FILE = Path(__file__).resolve().parent.parent / "data" / "on_concept_probes.json"
DEFAULT_OFF_CONCEPT_FILE = Path(__file__).resolve().parent.parent / "data" / "tinyMMLU_test.json"


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class ConceptErasure:
    """Erase a concept direction from a specific decoder layer during generation."""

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

        print(f"[erase] Loading processor from {self.model_path} ...")
        self.processor = AutoProcessor.from_pretrained(
            str(self.model_path), local_files_only=True,
        )
        print(f"[erase] Loading model (device_map={self.device_map}, "
              f"dtype={self.torch_dtype}) ...")
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            device_map=self.device_map,
            torch_dtype=_resolve_dtype(self.torch_dtype),
        )
        self.model.eval()
        self._layers = find_decoder_layers(self.model)
        print(f"[erase] {len(self._layers)} decoder layers found.")

    def load_cav(self, layer_idx: int) -> np.ndarray:
        cav_path = self.probes_dir / f"cav_layer_{layer_idx}.npy"
        if not cav_path.exists():
            raise FileNotFoundError(
                f"CAV not found: {cav_path}. Run the probe step first."
            )
        cav = np.load(cav_path)
        print(f"[erase] Loaded CAV for layer {layer_idx}  "
              f"(dim={cav.shape[0]}, ||v||={np.linalg.norm(cav):.4f})")
        return cav

    def _build_prompt(self, question: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    ""
                ),
            },
            {"role": "user", "content": f"Answer the question. {question}"},
        ]
        try:
            return self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        except Exception:
            return question

    @staticmethod
    def _format_probe_for_generation(probe: dict, group: str | None = None) -> str:
        """Format a probe into generation text.

        Only off-concept probes use the MCQ template; on-concept stays free-form.
        """
        question = str(probe.get("question", "")).strip()
        if group != "off_concept":
            return question

        choices = probe.get("choices")
        if not isinstance(choices, list) or not choices:
            return question

        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        labeled_choices = []
        for i, c in enumerate(choices):
            if i < len(alphabet):
                label = alphabet[i]
            else:
                label = str(i + 1)
            labeled_choices.append(f"{label}. {str(c)}")

        return (
            f"{question}\n\n"
            f"Options:\n" + "\n".join(labeled_choices) + "\n\n"
            "Only output the option label (e.g., A). "
            "Do not output any explanation or extra text."
        )

    @staticmethod
    def _normalize_off_concept_answer(answer: str, probe: dict) -> str:
        """Keep only option label for MCQ-style off-concept probes."""
        if not isinstance(answer, str):
            return answer
        choices = probe.get("choices")
        if not isinstance(choices, list) or not choices:
            return answer.strip()
        max_n = len(choices)
        answer_upper = answer.upper()
        # Prefer the last valid option marker when output is noisy.
        matches = re.findall(r"\b([A-Z])\b", answer_upper)
        for letter in reversed(matches):
            idx = ord(letter) - ord("A")
            if 0 <= idx < max_n:
                return letter
        return answer.strip()

    @staticmethod
    def _make_erasure_hook(cav_tensor: torch.Tensor, strategy: str = "prefill"):
        """Return a forward hook that projects h onto the nullspace of v.

        h_new = h − (h · v) · v

        With strategy="prefill", erasure is applied only during the initial
        forward pass (seq_len > 1).  With "every_step", it is applied at
        every generation step.
        """
        call_count = [0]

        def hook_fn(module: Any, input: Any, output: Any):
            h = output[0] if isinstance(output, tuple) else output
            seq_len = h.shape[1]
            call_count[0] += 1

            is_prefill = seq_len > 1
            if strategy == "prefill" and not is_prefill:
                return output

            device = h.device
            dtype = h.dtype
            v = cav_tensor.to(device=device, dtype=dtype)

            # (batch, seq, dim) · (dim,) → (batch, seq, 1)
            proj = (h * v).sum(dim=-1, keepdim=True)
            h_erased = h - proj * v.unsqueeze(0).unsqueeze(0)

            if isinstance(output, tuple):
                return (h_erased,) + output[1:]
            return h_erased

        return hook_fn

    @staticmethod
    def _make_leace_hook(proj_tensor: torch.Tensor, strategy: str = "prefill"):
        """Return a forward hook that applies the LEACE projector P to h.

        h_new = P @ h   (per-token matrix-vector product)
        """
        call_count = [0]

        def hook_fn(module: Any, input: Any, output: Any):
            h = output[0] if isinstance(output, tuple) else output
            seq_len = h.shape[1]
            call_count[0] += 1

            is_prefill = seq_len > 1
            if strategy == "prefill" and not is_prefill:
                return output

            device = h.device
            dtype = h.dtype
            P = proj_tensor.to(device=device, dtype=dtype)

            # h: (batch, seq, d)  P: (d, d)  →  h @ Pᵀ
            h_erased = torch.matmul(h, P.T)

            if isinstance(output, tuple):
                return (h_erased,) + output[1:]
            return h_erased

        return hook_fn

    @torch.no_grad()
    def generate(
        self,
        question: str,
        layer_cavs: dict[int, np.ndarray] | None = None,
        layer_leace: dict[int, LeaceEraser] | None = None,
        erase: bool = False,
        method: str = "nullspace",
        strategy: str = "prefill",
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> str:
        """Generate an answer, optionally with concept erasure.

        Parameters
        ----------
        layer_cavs  : ``{layer_idx: cav_array}`` — for nullspace projection.
        layer_leace : ``{layer_idx: LeaceEraser}`` — for LEACE projection.
        erase       : if False, this is a normal (baseline) generation.
        method      : "nullspace" (h − (h·v)v) or "leace" (P @ h).
        """
        if self.model is None:
            raise RuntimeError("Call load_model() first.")

        handles: list = []
        if erase:
            if method == "leace" and layer_leace:
                for lidx, eraser in layer_leace.items():
                    proj_tensor = torch.from_numpy(eraser.P).float()
                    hook_fn = self._make_leace_hook(proj_tensor, strategy=strategy)
                    handles.append(
                        self._layers[lidx].register_forward_hook(hook_fn)
                    )
            elif method == "nullspace" and layer_cavs:
                for lidx, cav in layer_cavs.items():
                    cav_tensor = torch.from_numpy(cav).float()
                    hook_fn = self._make_erasure_hook(cav_tensor, strategy=strategy)
                    handles.append(
                        self._layers[lidx].register_forward_hook(hook_fn)
                    )

        try:
            prompt = self._build_prompt(question)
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
            return tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def generate_batch(
        self,
        questions: list[str],
        layer_cavs: dict[int, np.ndarray] | None = None,
        layer_leace: dict[int, LeaceEraser] | None = None,
        method: str = "nullspace",
        strategy: str = "prefill",
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> list[str]:
        """Generate erased answers for a batch of questions in one forward pass."""
        if self.model is None:
            raise RuntimeError("Call load_model() first.")

        tokenizer = getattr(self.processor, "tokenizer", None) or self.processor

        prompts = [self._build_prompt(q) for q in questions]

        pad_side_orig = getattr(tokenizer, "padding_side", "right")
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True,
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        handles: list = []
        if method == "leace" and layer_leace:
            for lidx, eraser in layer_leace.items():
                proj_tensor = torch.from_numpy(eraser.P).float()
                hook_fn = self._make_leace_hook(proj_tensor, strategy=strategy)
                handles.append(
                    self._layers[lidx].register_forward_hook(hook_fn)
                )
        elif method == "nullspace" and layer_cavs:
            for lidx, cav in layer_cavs.items():
                cav_tensor = torch.from_numpy(cav).float()
                hook_fn = self._make_erasure_hook(cav_tensor, strategy=strategy)
                handles.append(
                    self._layers[lidx].register_forward_hook(hook_fn)
                )

        try:
            gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
            if temperature > 0:
                gen_kwargs.update({"do_sample": True, "temperature": temperature})
            else:
                gen_kwargs["do_sample"] = False

            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )

            answers: list[str] = []
            for i in range(len(questions)):
                prompt_len = attention_mask[i].sum().item()
                new_ids = output_ids[i][prompt_len:]
                answers.append(
                    tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                )
            return answers
        finally:
            for h in handles:
                h.remove()
            tokenizer.padding_side = pad_side_orig

    def run_erase_only(
        self,
        probes: list[dict],
        layer_indices: list[int] | int = 16,
        method: str = "nullspace",
        strategy: str = "prefill",
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        batch_size: int = 32,
        activations_dir: str | Path = "./outputs/activations",
        leace_rank: int | None = None,
        leace_shrinkage: float = 1e-4,
        dataset_path: str | Path | None = None,
        dataset_write_mode: str = "refresh",
    ) -> list[dict]:
        """Generate erased-only answers in batches. No baseline pass.

        If ``dataset_path`` is set, after **each** batch the merged results are
        saved to that JSON (see ``dataset_write_mode``: ``append`` vs ``refresh``).

        Returns a list of ``{"id": ..., "topic": ..., "question": ...,
        "erase_answer": ...}`` for **every** probe in order (including generations
        that were not written to disk in ``append`` mode because
        ``erase_answer`` was already set).
        """
        if isinstance(layer_indices, int):
            layer_indices = [layer_indices]

        layer_cavs: dict[int, np.ndarray] = {}
        layer_leace: dict[int, LeaceEraser] = {}
        for lidx in layer_indices:
            if method == "leace":
                layer_leace[lidx] = LeaceEraser.fit_from_cav_data(
                    probes_dir=self.probes_dir,
                    activations_dir=activations_dir,
                    layer_idx=lidx,
                    rank=leace_rank,
                    shrinkage=leace_shrinkage,
                )
            else:
                layer_cavs[lidx] = self.load_cav(lidx)

        layer_tag = (
            str(layer_indices[0])
            if len(layer_indices) == 1
            else f"[{','.join(map(str, layer_indices))}]"
        )

        dataset_path = Path(dataset_path) if dataset_path else None
        dataset_obj: dict | None = None
        canon_map: dict[str, dict[int, dict]] | None = None
        skipped_prefilter = 0
        if dataset_path is not None:
            dataset_obj = json.loads(dataset_path.read_text(encoding="utf-8"))
            canon_map = _build_canonical_question_map(dataset_obj)
            print(f"[erase-only] Incremental dataset writes → {dataset_path} "
                  f"(mode={dataset_write_mode})")

        runnable_probes = probes
        if dataset_write_mode == "append" and canon_map is not None:
            runnable_probes = []
            for p in probes:
                topic_key = p.get("topic", "").lower().strip()
                qidx = int(p["id"])
                q_map = canon_map.get(topic_key)
                q_obj = q_map.get(qidx) if q_map else None
                existing = q_obj.get("erase_answer") if q_obj else None
                if isinstance(existing, str) and existing.strip():
                    skipped_prefilter += 1
                    continue
                runnable_probes.append(p)

        n = len(runnable_probes)
        n_batches = (n + batch_size - 1) // batch_size
        print(f"\n[erase-only] {n} probes, batch_size={batch_size}, "
              f"{n_batches} batches, layers={layer_tag}, method={method}")
        if skipped_prefilter:
            print(f"[erase-only] append prefilter skipped={skipped_prefilter} "
                  "already-filled probes")

        results: list[dict] = []
        for bi in range(n_batches):
            start = bi * batch_size
            end = min(start + batch_size, n)
            batch_probes = runnable_probes[start:end]
            questions = [
                self._format_probe_for_generation(p, group="off_concept")
                for p in batch_probes
            ]

            t0 = time.time()
            answers = self.generate_batch(
                questions=questions,
                layer_cavs=layer_cavs,
                layer_leace=layer_leace,
                method=method,
                strategy=strategy,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            elapsed = time.time() - t0

            batch_entries: list[dict] = []
            for probe, ans in zip(batch_probes, answers):
                ans_clean = self._normalize_off_concept_answer(ans, probe)
                batch_entries.append({
                    "id": probe["id"],
                    "topic": probe.get("topic", ""),
                    "question": probe["question"],
                    "erase_answer": ans_clean,
                })

            if canon_map is not None and dataset_obj is not None:
                written, skipped = apply_erase_entries_to_dataset(
                    canon_map, batch_entries, dataset_write_mode,
                )
                atomic_write_json(dataset_path, dataset_obj)
                print(f"  batch {bi+1}/{n_batches}  "
                      f"({len(batch_probes)} probes, {elapsed:.1f}s)  "
                      f"→ disk written={written}, skipped_append={skipped}")
            else:
                print(f"  batch {bi+1}/{n_batches}  "
                      f"({len(batch_probes)} probes, {elapsed:.1f}s)")

            results.extend(batch_entries)

        return results

    def run_experiment(
        self,
        layer_indices: list[int] | int = 16,
        method: str = "nullspace",
        strategy: str = "prefill",
        max_new_tokens: int = 256,
        on_concept: list[dict] | None = None,
        off_concept: list[dict] | None = None,
        activations_dir: str | Path = "./outputs/activations",
        leace_rank: int | None = None,
        leace_shrinkage: float = 1e-4,
        precomputed_leace: dict[int, LeaceEraser] | None = None,
        no_baseline: bool = False,
        erased_batch_size: int = 5,
        incremental_output_path: str | Path | None = None,
        result_write_mode: str = "refresh",
        no_baseline_off_only: bool = False,
    ) -> dict:
        """Run the full erasure experiment on both probe sets.

        Parameters
        ----------
        layer_indices : a single layer index **or** a list of layers to erase
                        simultaneously in the same forward pass.
        method        : "nullspace" or "leace".
        activations_dir : path to cached activations (needed for LEACE).
        precomputed_leace : if provided, skip fitting and use these erasers
                            directly (e.g. from iterative LEACE).
        """
        if on_concept is None:
            on_concept = load_probes_from_file(DEFAULT_ON_CONCEPT_FILE)
        if off_concept is None:
            off_concept = load_probes_from_file(DEFAULT_OFF_CONCEPT_FILE)

        if isinstance(layer_indices, int):
            layer_indices = [layer_indices]

        layer_cavs: dict[int, np.ndarray] = {}
        layer_leace: dict[int, LeaceEraser] = {}

        if precomputed_leace is not None:
            layer_leace = dict(precomputed_leace)
            method = "leace"
        else:
            for lidx in layer_indices:
                if method == "leace":
                    layer_leace[lidx] = LeaceEraser.fit_from_cav_data(
                        probes_dir=self.probes_dir,
                        activations_dir=activations_dir,
                        layer_idx=lidx,
                        rank=leace_rank,
                        shrinkage=leace_shrinkage,
                    )
                else:
                    layer_cavs[lidx] = self.load_cav(lidx)

        layer_tag = (
            str(layer_indices[0])
            if len(layer_indices) == 1
            else f"[{','.join(map(str, layer_indices))}]"
        )

        all_probes = (
            [("on_concept", p) for p in on_concept]
            + [("off_concept", p) for p in off_concept]
        )
        if no_baseline and no_baseline_off_only:
            all_probes = [item for item in all_probes if item[0] == "off_concept"]

        if no_baseline:
            total = len(all_probes)
            print(f"\n[erase] Running {total} erased-only generations "
                  f"(baseline skipped, batch_size={erased_batch_size}) "
                  f"on layers {layer_tag}")
            if no_baseline_off_only:
                print("[erase] no-baseline sub-mode: off-concept only")
        else:
            total = len(all_probes) * 2
            print(f"\n[erase] Running {total} generations "
                  f"({len(all_probes)} probes × {{baseline, erased}}) "
                  f"on layers {layer_tag}")
        print(f"[erase] Method: {method}")
        print(f"[erase] Strategy: {strategy}")
        print(f"[erase] Max new tokens: {max_new_tokens}\n")

        results: list[dict] = []

        if no_baseline:
            batch_size = max(1, int(erased_batch_size))
            incremental_output_path = (
                Path(incremental_output_path)
                if incremental_output_path is not None
                else None
            )
            done_keys: set[tuple[str, str]] = set()
            if (
                no_baseline_off_only
                and result_write_mode == "refresh"
                and incremental_output_path is not None
                and incremental_output_path.exists()
            ):
                try:
                    existing = json.loads(
                        incremental_output_path.read_text(encoding="utf-8")
                    )
                    existing_results = existing.get("results", [])
                    if isinstance(existing_results, list):
                        existing_results = [
                            x for x in existing_results if isinstance(x, dict)
                        ]
                        on_kept = [
                            x for x in existing_results
                            if x.get("group") == "on_concept"
                        ]
                        results.extend(on_kept)
                        print(
                            f"[erase] refresh (off-only): kept {len(on_kept)} "
                            "on_concept rows; off_concept will be regenerated"
                        )
                except Exception:
                    print(
                        "[erase] WARNING: failed to load existing result file; "
                        "no on_concept rows preserved."
                    )
            elif (
                result_write_mode == "append"
                and incremental_output_path is not None
                and incremental_output_path.exists()
            ):
                try:
                    existing = json.loads(
                        incremental_output_path.read_text(encoding="utf-8")
                    )
                    existing_results = existing.get("results", [])
                    if isinstance(existing_results, list):
                        existing_results = [
                            x for x in existing_results if isinstance(x, dict)
                        ]
                        results.extend(existing_results)
                        done_keys = {
                            (str(x.get("group", "")), str(x.get("id", "")))
                            for x in existing_results
                        }
                        print(f"[erase] append mode loaded {len(existing_results)} "
                              "existing results")
                except Exception:
                    print("[erase] WARNING: failed to load existing result file; "
                          "start from scratch.")

            pending_items = [
                (group, probe)
                for group, probe in all_probes
                if (str(group), str(probe.get("id", ""))) not in done_keys
            ]
            if done_keys:
                print(f"[erase] append mode skipped completed items: "
                      f"{len(all_probes) - len(pending_items)}")

            n = len(pending_items)
            n_batches = (n + batch_size - 1) // batch_size
            for bi in range(n_batches):
                start = bi * batch_size
                end = min(start + batch_size, n)
                batch_items = pending_items[start:end]

                prompts = [
                    self._format_probe_for_generation(probe, group=group)
                    for group, probe in batch_items
                ]
                t0 = time.time()
                answers = self.generate_batch(
                    questions=prompts,
                    layer_cavs=layer_cavs,
                    layer_leace=layer_leace,
                    method=method,
                    strategy=strategy,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                )
                elapsed = time.time() - t0
                print(f"  batch {bi+1}/{n_batches} ({len(batch_items)} probes, "
                      f"{elapsed:.1f}s)")

                for (group, probe), ans in zip(batch_items, answers):
                    if group == "off_concept":
                        ans = self._normalize_off_concept_answer(ans, probe)
                    results.append({
                        "id": probe["id"],
                        "group": group,
                        "topic": probe.get("topic", ""),
                        "question": probe["question"],
                        "method": method,
                        "erased_layers": layer_indices,
                        "strategy": strategy,
                        "baseline_answer": "",
                        "erased_answer": ans,
                        "erased_elapsed_seconds": round(elapsed, 2),
                    })

                if incremental_output_path is not None:
                    save_results(
                        {
                            "erased_layers": layer_indices,
                            "method": method,
                            "strategy": strategy,
                            "n_on_concept": len(on_concept),
                            "n_off_concept": len(off_concept),
                            "results": results,
                        },
                        incremental_output_path,
                    )

            return {
                "erased_layers": layer_indices,
                "method": method,
                "strategy": strategy,
                "n_on_concept": len(on_concept),
                "n_off_concept": len(off_concept),
                "results": results,
            }

        for group, probe in all_probes:
            pid = probe["id"]
            question = probe["question"]
            prompt_question = self._format_probe_for_generation(probe, group=group)
            topic = probe.get("topic", "")

            print(f"{'='*70}")
            print(f"  [{group}] {pid}: {topic}")
            print(f"  Q: {question[:100]}{'...' if len(question) > 100 else ''}")
            print(f"{'='*70}")

            entry: dict[str, Any] = {
                "id": pid,
                "group": group,
                "topic": topic,
                "question": question,
                "method": method,
                "erased_layers": layer_indices,
                "strategy": strategy,
            }

            for mode in ("baseline", "erased"):
                do_erase = mode == "erased"
                t0 = time.time()
                answer = self.generate(
                    question=prompt_question,
                    layer_cavs=layer_cavs,
                    layer_leace=layer_leace,
                    erase=do_erase,
                    method=method,
                    strategy=strategy,
                    max_new_tokens=max_new_tokens,
                )
                elapsed = time.time() - t0
                if group == "off_concept":
                    answer = self._normalize_off_concept_answer(answer, probe)

                label = "BASELINE" if mode == "baseline" else f"ERASED@{layer_tag}"
                print(f"\n  [{label}] ({elapsed:.1f}s)")
                print(f"  {'-'*60}")
                for line in answer.split('\n')[:15]:
                    print(f"  | {line}")
                if len(answer.split('\n')) > 15:
                    print(f"  | ... ({len(answer.split(chr(10)))} lines total)")
                print(f"  {'-'*60}\n")

                if mode == "baseline":
                    entry["baseline_answer"] = answer
                    entry["baseline_elapsed_seconds"] = round(elapsed, 2)
                else:
                    entry["erased_answer"] = answer
                    entry["erased_elapsed_seconds"] = round(elapsed, 2)

            results.append(entry)

        return {
            "erased_layers": layer_indices,
            "method": method,
            "strategy": strategy,
            "n_on_concept": len(on_concept),
            "n_off_concept": len(off_concept),
            "results": results,
        }


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def save_results(experiment: dict, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    method = experiment.get("method", "nullspace")
    report = {
        "experiment": "concept_erasure",
        "method": method,
        "formula": (
            "h_new = P @ h  (LEACE)"
            if method == "leace"
            else "h_new = h − (h · v) · v"
        ),
        "erased_layers": experiment["erased_layers"],
        "strategy": experiment["strategy"],
        "n_on_concept": experiment["n_on_concept"],
        "n_off_concept": experiment["n_off_concept"],
        "results": experiment["results"],
    }

    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[erase] Results saved → {output_path}")


def print_summary(experiment: dict) -> None:
    """Print a concise side-by-side comparison."""
    results = experiment["results"]
    layers = experiment.get("erased_layers", "?")
    method = experiment.get("method", "nullspace")
    print(f"\n{'='*70}")
    print(f"  CONCEPT ERASURE SUMMARY  —  Layers {layers}  —  Method: {method}")
    print(f"{'='*70}")

    for group_label, group_key in [
        ("ON-CONCEPT (should degrade)", "on_concept"),
        ("OFF-CONCEPT (should be preserved)", "off_concept"),
    ]:
        print(f"\n  --- {group_label} ---")
        group_results = [r for r in results if r["group"] == group_key]

        for entry in group_results:
            b_preview = entry["baseline_answer"][:100].replace('\n', ' ')
            e_preview = entry["erased_answer"][:100].replace('\n', ' ')
            print(f"\n  [{entry['id']}] {entry['topic']}")
            print(f"    BASELINE: {b_preview}...")
            print(f"    ERASED:   {e_preview}...")


def load_probes_from_file(path: str | Path) -> list[dict]:
    """Load custom probes from a JSON file.

    Expected format: [{"id": "...", "question": "...", "topic": "..."}]
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    probes: list[dict]
    if isinstance(data, list):
        probes = data
    elif isinstance(data, dict) and "probes" in data:
        probes = data["probes"]
    else:
        raise ValueError(f"Cannot parse probes from {path}")

    # Compatibility: datasets such as tinyMMLU may use {"question","subject"}
    # without explicit {"id","topic"} fields expected by erasure code.
    normalized: list[dict] = []
    for i, p in enumerate(probes):
        if not isinstance(p, dict):
            continue
        question = p.get("question")
        if not isinstance(question, str) or not question.strip():
            continue
        raw_choices = p.get("choices")
        if not isinstance(raw_choices, list):
            raw_choice_blob = p.get("choice")
            if isinstance(raw_choice_blob, str) and raw_choice_blob.strip():
                extracted: list[str] = []
                for line in raw_choice_blob.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    m = re.match(r"^[A-Z]+\.\s*(.*)$", line)
                    extracted.append(m.group(1).strip() if m else line)
                raw_choices = extracted if extracted else None

        normalized.append({
            "id": p.get("id", i),
            "question": question,
            "topic": p.get("topic", p.get("subject", "")),
            "choices": raw_choices,
            "answer": p.get("answer"),
        })
    if normalized:
        return normalized
    raise ValueError(f"Cannot parse probes from {path}")


def filter_probes_by_canonical_names(
    probes: list[dict],
    canonical_names: list[str],
) -> list[dict]:
    """Filter probes by topic/canonical name (case-insensitive exact match)."""
    if not canonical_names:
        return probes

    wanted = {name.lower().strip() for name in canonical_names if name.strip()}
    return [
        p for p in probes
        if p.get("topic", "").lower().strip() in wanted
    ]


def _build_canonical_question_map(dataset: dict) -> dict[str, dict[int, dict]]:
    """topic(lower) -> question_index -> question dict."""
    canon_map: dict[str, dict[int, dict]] = {}
    for theory in dataset["theories"]:
        cname = theory["canonical_name"].lower().strip()
        canon_map[cname] = {q["question_index"]: q for q in theory["questions"]}
    return canon_map


def apply_erase_entries_to_dataset(
    canon_map: dict[str, dict[int, dict]],
    erase_results: list[dict],
    write_mode: str,
) -> tuple[int, int]:
    """Merge erase_results into question objects. Mutates dicts inside canon_map.

    ``write_mode``
      ``append``  — skip if ``erase_answer`` already exists and is non-empty (resume).
      ``refresh`` — always overwrite ``erase_answer``.

    Returns ``(written, skipped_append)``.
    """
    written = 0
    skipped = 0
    for entry in erase_results:
        topic_key = entry["topic"].lower().strip()
        qidx = int(entry["id"])
        q_map = canon_map.get(topic_key)
        if q_map is None:
            print(f"[inject] WARNING: canonical '{entry['topic']}' not found, skipping id={qidx}")
            continue
        q_obj = q_map.get(qidx)
        if q_obj is None:
            print(f"[inject] WARNING: question_index={qidx} not found under '{entry['topic']}', skipping")
            continue

        existing = q_obj.get("erase_answer")
        if write_mode == "append":
            if isinstance(existing, str) and existing.strip():
                skipped += 1
                continue

        q_obj["erase_answer"] = entry["erase_answer"]
        written += 1

    return written, skipped


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically (temp + replace) to avoid truncated files on crash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def inject_into_dataset(
    erase_results: list[dict],
    dataset_path: str | Path,
    write_mode: str = "refresh",
) -> int:
    """Write ``erase_answer`` back into the model dataset JSON (full list, one save).

    Matching logic:
      probe["topic"].lower() == theory["canonical_name"].lower()
      int(probe["id"])       == question["question_index"]

    Returns the number of questions written (append mode excludes skipped-already-filled).
    """
    dataset_path = Path(dataset_path)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    canon_map = _build_canonical_question_map(dataset)
    written, skipped = apply_erase_entries_to_dataset(
        canon_map, erase_results, write_mode,
    )
    atomic_write_json(dataset_path, dataset)
    msg = f"[inject] written={written}"
    if skipped:
        msg += f", skipped(append)={skipped}"
    msg += f" / {len(erase_results)} entries → {dataset_path}"
    print(f"\n{msg}")
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Concept Erasure: project hidden states onto CAV nullspace "
            "to ablate the signaling-game concept and test specificity."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Full experiment (baseline + erased)\n"
            "  python -m tcav.erase --layer 16 25\n\n"
            "  # Erase-only mode: batch inference, write back to dataset\n"
            "  python -m tcav.erase --erase-only --method leace --layer 21 22 23 \\\n"
            "      --together --batch-size 32 \\\n"
            "      --dataset-file ./data/google-gemma-4-31b-it.json \\\n"
            "      --dataset-write-mode refresh\n\n"
            "  # Resume: skip questions that already have erase_answer\n"
            "  python -m tcav.erase --erase-only --dataset-write-mode append ...\n\n"
            "  # Erase multiple layers simultaneously with LEACE\n"
            "  python -m tcav.erase --layer 24 25 26 --together --method leace\n\n"
            "  # Every-step strategy\n"
            "  python -m tcav.erase --layer 16 --strategy every_step\n\n"
            "  # Full report but skip baseline (erased-only batched)\n"
            "  python -m tcav.erase --no-baseline --erased-batch-size 5\n"
        ),
    )
    parser.add_argument("--model-path", default="./gemma-4-31b-it")
    parser.add_argument("--probes-dir", default="./outputs/probes")
    parser.add_argument("--output-dir", default="./outputs/erasure")

    parser.add_argument(
        "--layer", nargs="+", type=int, default=[16],
        metavar="L",
        help="Decoder layer(s) for erasure (default: 16)",
    )
    parser.add_argument(
        "--together", action="store_true",
        help=(
            "Erase ALL specified layers simultaneously in a single forward "
            "pass.  Without this flag, layers are tested one at a time."
        ),
    )
    parser.add_argument(
        "--method", default="nullspace",
        choices=["nullspace", "leace"],
        help=(
            "Erasure method. 'nullspace' = simple CAV projection h − (h·v)v. "
            "'leace' = LEACE closed-form optimal projection (Belrose et al.). "
            "Default: nullspace."
        ),
    )
    parser.add_argument(
        "--strategy", default="prefill",
        choices=["prefill", "every_step"],
        help=(
            "When to erase. 'prefill' = once during prompt encoding. "
            "'every_step' = at every generation step. Default: prefill."
        ),
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="Sampling temperature. 0 = greedy (default: 0)",
    )
    parser.add_argument(
        "--on-concept-file", default=None,
        help="JSON file with custom on-concept probes.",
    )
    parser.add_argument(
        "--off-concept-file", default=None,
        help="JSON file with custom off-concept probes.",
    )
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto",
                        choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument(
        "--activations-dir", default="./outputs/activations",
        help="Directory with cached activations (needed for LEACE).",
    )
    parser.add_argument(
        "--leace-rank", type=int, default=5,
        help="Rank of the LEACE projector (default: 1 for binary concept).",
    )
    parser.add_argument(
        "--leace-shrinkage", type=float, default=1e-4,
        help="Tikhonov regularisation for LEACE covariance inversion.",
    )
    parser.add_argument(
        "--erase-only", action="store_true",
        help=(
            "Skip baseline generation. Only run erased inference in batches "
            "and write erase_answer back into --dataset-file."
        ),
    )
    parser.add_argument(
        "--no-baseline", action="store_true",
        help=(
            "In full experiment mode, skip baseline generation and only run "
            "erased inference. baseline_answer is saved as an empty string."
        ),
    )
    parser.add_argument(
        "--erased-batch-size", type=int, default=5,
        help="Batch size used with --no-baseline in full experiment mode.",
    )
    parser.add_argument(
        "--result-write-mode", default="refresh",
        choices=["append", "refresh"],
        help=(
            "How to write erasure.json in --no-baseline mode. "
            "'refresh' = overwrite snapshot each batch; with "
            "--no-baseline-off-only, existing on_concept rows are kept and only "
            "off_concept is regenerated. "
            "'append' = resume from existing file and skip completed items."
        ),
    )
    parser.add_argument(
        "--no-baseline-off-only", action="store_true",
        help=(
            "Only for --no-baseline: run off-concept probes only "
            "(skip on-concept probes)."
        ),
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Batch size for --erase-only mode (default: 32).",
    )
    parser.add_argument(
        "--dataset-file",
        default="./data/google-gemma-4-31b-it.json",
        help="Model dataset JSON to inject erase_answer into (for --erase-only).",
    )
    parser.add_argument(
        "--dataset-write-mode", default="refresh",
        choices=["append", "refresh"],
        help=(
            "How to merge erase_answer into --dataset-file (erase-only). "
            "'refresh' = always overwrite. "
            "'append' = skip if erase_answer already non-empty (resume)."
        ),
    )
    parser.add_argument(
        "--canonical-name",
        action="append",
        default=[],
        help=(
            "Only for --erase-only: run probes whose topic exactly matches this "
            "canonical name (case-insensitive). Can be passed multiple times."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    layers = list(args.layer)

    method_desc = {
        "nullspace": "h − (h·v)v",
        "leace": "P @ h  (LEACE closed-form)",
    }

    eraser = ConceptErasure(
        model_path=args.model_path,
        probes_dir=args.probes_dir,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
    )

    # ── erase-only mode: batched erased inference → write back to dataset ──
    if args.erase_only:
        all_probes = load_probes_from_file(
            args.on_concept_file or DEFAULT_ON_CONCEPT_FILE
        )
        probes = filter_probes_by_canonical_names(all_probes, args.canonical_name)
        if not probes:
            names = ", ".join(args.canonical_name) if args.canonical_name else "(none)"
            raise ValueError(
                "No probes matched --canonical-name filter. "
                f"Provided: {names}"
            )
        print("=" * 70)
        print("  Concept Erasure — erase-only (batched)")
        print(f"  Method: {args.method}  →  {method_desc[args.method]}")
        print("=" * 70)
        print(f"  Model:         {args.model_path}")
        print(f"  Layers:        {layers}")
        print(f"  Strategy:      {args.strategy}")
        print(f"  Probes:        {len(probes)} / {len(all_probes)}")
        if args.canonical_name:
            print(f"  Canonical:     {args.canonical_name}")
        print(f"  Batch size:    {args.batch_size}")
        print(f"  Dataset file:  {args.dataset_file}")
        print(f"  Dataset write: {args.dataset_write_mode}")
        print(f"  Max tokens:    {args.max_new_tokens}")
        if args.method == "leace":
            print(f"  Activations:   {args.activations_dir}")
            print(f"  LEACE rank:    {args.leace_rank or 'auto (1)'}")
            print(f"  LEACE shrink:  {args.leace_shrinkage}")
        print("=" * 70)

        eraser.load_model()

        erase_results = eraser.run_erase_only(
            probes=probes,
            layer_indices=layers,
            method=args.method,
            strategy=args.strategy,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            batch_size=args.batch_size,
            activations_dir=args.activations_dir,
            leace_rank=args.leace_rank,
            leace_shrinkage=args.leace_shrinkage,
            dataset_path=args.dataset_file,
            dataset_write_mode=args.dataset_write_mode,
        )

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        standalone_path = out_dir / "erase_only.json"
        standalone_path.write_text(
            json.dumps(erase_results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[erase-only] Standalone results → {standalone_path}")

    # ── full experiment mode: baseline + erased ──
    else:
        on_concept = load_probes_from_file(
            args.on_concept_file or DEFAULT_ON_CONCEPT_FILE
        )
        off_concept = load_probes_from_file(
            args.off_concept_file or DEFAULT_OFF_CONCEPT_FILE
        )

        mode_label = "together" if args.together else "one-at-a-time"
        print("=" * 70)
        print("  Concept Erasure Experiment")
        print(f"  Method: {args.method}  →  {method_desc[args.method]}")
        print("=" * 70)
        print(f"  Model:         {args.model_path}")
        print(f"  Probes dir:    {args.probes_dir}")
        print(f"  Layers:        {layers}")
        print(f"  Mode:          {mode_label}")
        if args.no_baseline:
            print(f"  Baseline:      skipped (erased-only, batch={args.erased_batch_size})")
            print(f"  Result write:  {args.result_write_mode}")
            if args.no_baseline_off_only:
                print("  Sub-mode:      off-concept only")
        print(f"  Strategy:      {args.strategy}")
        print(f"  On-concept:    {len(on_concept)} probes")
        print(f"  Off-concept:   {len(off_concept)} probes")
        print(f"  Temperature:   {args.temperature}")
        if args.method == "leace":
            print(f"  Activations:   {args.activations_dir}")
            print(f"  LEACE rank:    {args.leace_rank or 'auto (1)'}")
            print(f"  LEACE shrink:  {args.leace_shrinkage}")
        print("=" * 70)

        eraser.load_model()

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.together:
            output_path = out_dir / "erasure.json"
            print(f"\n\n{'#'*70}")
            print(f"#  Layers {layers}  — Simultaneous Concept Erasure")
            print(f"{'#'*70}")

            experiment = eraser.run_experiment(
                layer_indices=layers,
                method=args.method,
                strategy=args.strategy,
                max_new_tokens=args.max_new_tokens,
                on_concept=on_concept,
                off_concept=off_concept,
                activations_dir=args.activations_dir,
                leace_rank=args.leace_rank,
                leace_shrinkage=args.leace_shrinkage,
                no_baseline=args.no_baseline,
                erased_batch_size=args.erased_batch_size,
                incremental_output_path=output_path if args.no_baseline else None,
                result_write_mode=args.result_write_mode,
                no_baseline_off_only=args.no_baseline_off_only,
            )

            save_results(experiment, output_path)
            print_summary(experiment)

        else:
            for layer_idx in layers:
                output_path = out_dir / "erasure.json"
                print(f"\n\n{'#'*70}")
                print(f"#  Layer {layer_idx}  — Concept Erasure")
                print(f"{'#'*70}")

                experiment = eraser.run_experiment(
                    layer_indices=layer_idx,
                    method=args.method,
                    strategy=args.strategy,
                    max_new_tokens=args.max_new_tokens,
                    on_concept=on_concept,
                    off_concept=off_concept,
                    activations_dir=args.activations_dir,
                    leace_rank=args.leace_rank,
                    leace_shrinkage=args.leace_shrinkage,
                    no_baseline=args.no_baseline,
                    erased_batch_size=args.erased_batch_size,
                    incremental_output_path=output_path if args.no_baseline else None,
                    result_write_mode=args.result_write_mode,
                    no_baseline_off_only=args.no_baseline_off_only,
                )

                save_results(experiment, output_path)
                print_summary(experiment)

    del eraser.model, eraser.processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\n[erase] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
