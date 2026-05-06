"""Logit Lens on activations — decode layer representations into vocabulary space.

For each layer activation vector we optionally apply the model's final
RMSNorm, then multiply by the unembedding (= tied embedding) matrix:

    logits = W_unembed  @  RMSNorm(activation, gamma)

The result is a full-vocabulary logit vector.  Sorting by value reveals
which tokens this layer representation **promotes** (high logits) or
**suppresses** (low logits).

Reference
---------
nostalgebraist, "interpreting GPT: the logit lens" (2020).

Usage (standalone)::

    python -m tcav.logit_lens \\
        --model-path ./gemma-4-31b-it \\
        --activations-dir ./outputs/activations \\
        --split test \\
        --output-dir ./outputs/logit_lens
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.sans-serif": ["SimHei", "DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
})

# ------------------------------------------------------------------
# Weight loading — only reads 2 tensors from safetensors, NOT the
# whole model.  Peak RAM ≈ vocab_size × hidden_dim × 2 (bfloat16).
# ------------------------------------------------------------------

_EMBED_CANDIDATES = [
    "model.language_model.embed_tokens.weight",   # Gemma-4 (VLM wrapper)
    "model.embed_tokens.weight",                   # standard LLM
    "lm_head.weight",                              # untied models
]
_NORM_CANDIDATES = [
    "model.language_model.norm.weight",            # Gemma-4
    "model.norm.weight",                           # standard LLM
]


def _resolve_keys(weight_map: dict[str, str]) -> tuple[str, str | None]:
    """Return (embed_key, norm_key|None) from the safetensors weight map."""
    embed_key: str | None = None
    for k in _EMBED_CANDIDATES:
        if k in weight_map:
            embed_key = k
            break
    if embed_key is None:
        raise FileNotFoundError(
            f"Cannot find embedding weight.  Tried: {_EMBED_CANDIDATES}"
        )

    norm_key: str | None = None
    for k in _NORM_CANDIDATES:
        if k in weight_map:
            norm_key = k
            break

    return embed_key, norm_key


def load_weights(
    model_path: str | Path,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Load unembedding matrix and (optionally) final-norm gamma.

    Returns
    -------
    W_unembed : (vocab_size, hidden_dim)  — kept in original dtype
    gamma     : (hidden_dim,) or None
    """
    from safetensors import safe_open

    model_path = Path(model_path)
    index_path = model_path / "model.safetensors.index.json"
    single_path = model_path / "model.safetensors"

    if index_path.exists():
        wmap: dict[str, str] = json.loads(index_path.read_text("utf-8"))["weight_map"]
    elif single_path.exists():
        wmap = {}
        with safe_open(str(single_path), framework="pt") as f:
            for k in f.keys():
                wmap[k] = single_path.name
    else:
        raise FileNotFoundError(f"No safetensors files found in {model_path}")

    embed_key, norm_key = _resolve_keys(wmap)

    shards_needed: set[str] = {wmap[embed_key]}
    if norm_key is not None:
        shards_needed.add(wmap[norm_key])

    tensors: dict[str, torch.Tensor] = {}
    for shard in shards_needed:
        with safe_open(str(model_path / shard), framework="pt") as f:
            if embed_key in f.keys():
                tensors[embed_key] = f.get_tensor(embed_key)
            if norm_key and norm_key in f.keys():
                tensors[norm_key] = f.get_tensor(norm_key)

    W = tensors[embed_key]
    gamma = tensors.get(norm_key) if norm_key else None

    print(f"[logit-lens] Loaded {embed_key}  shape={tuple(W.shape)}  dtype={W.dtype}")
    if gamma is not None:
        print(f"[logit-lens] Loaded {norm_key}  shape={tuple(gamma.shape)}")
    else:
        print("[logit-lens] Final-norm weight not found; using raw projection.")

    return W, gamma


# ------------------------------------------------------------------
# Core computation
# ------------------------------------------------------------------

def _rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = torch.sqrt(torch.mean(x ** 2) + eps)
    return (x / rms) * gamma


def project_vector_to_vocab(
    vec: np.ndarray,
    W: torch.Tensor,
    gamma: torch.Tensor | None,
    chunk_size: int = 16384,
) -> np.ndarray:
    """Compute ``logits = W @ RMSNorm(vec, gamma)`` memory-efficiently.

    Returns logits as float32 numpy array of shape ``(vocab_size,)``.
    """
    vec_t = torch.from_numpy(vec).float()

    if gamma is not None:
        vec_normed = _rms_norm(vec_t, gamma.float())
    else:
        vec_normed = vec_t

    V = W.shape[0]
    logits = torch.empty(V, dtype=torch.float32)
    for start in range(0, V, chunk_size):
        end = min(start + chunk_size, V)
        logits[start:end] = W[start:end].float() @ vec_normed

    return logits.numpy()


def decode_vector_to_vocab(
    vec: np.ndarray,
    W: torch.Tensor,
    gamma: torch.Tensor | None,
    tokenizer,
    top_k: int = 30,
) -> dict:
    """Return dicts of top promoted and top suppressed tokens."""
    logits = project_vector_to_vocab(vec, W, gamma)
    ranking = np.argsort(logits)[::-1]

    def _clean_token_text(tok: str) -> str:
        # Normalize common tokenizer boundary markers.
        tok = tok.replace("▁", " ").replace("Ġ", " ")
        # Remove control/format characters that render as gibberish.
        tok = "".join(
            ch for ch in tok
            if unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Co", "Cn"}
        )
        # Collapse whitespace for compact display.
        tok = re.sub(r"\s+", " ", tok).strip()
        return tok

    def _is_noisy_token(tok: str) -> bool:
        if not tok:
            return True
        if len(tok) == 1 and not tok.isalnum() and tok not in {".", ",", "?", "!", ":", ";"}:
            return True
        # Too many replacement chars / mojibake indicators.
        if "�" in tok:
            return True
        allowed_punct = set(".,!?;:'\"-_/()[]{}<>@#%&*+=~`|\\")
        useful = sum(ch.isalnum() or ("\u4e00" <= ch <= "\u9fff") for ch in tok)
        punct = sum(ch in allowed_punct for ch in tok)
        # Keep tokens that contain linguistic chars; drop pure noisy symbol chunks.
        return useful == 0 and punct < max(1, len(tok) // 2)

    def _to_entries(indices: np.ndarray) -> list[dict]:
        entries = []
        for idx in indices:
            tok_id = int(idx)
            tok_str = tokenizer.decode([tok_id], skip_special_tokens=False)
            tok_str = _clean_token_text(tok_str)
            if _is_noisy_token(tok_str):
                continue
            entries.append({
                "rank": len(entries) + 1,
                "token_id": tok_id,
                "token": tok_str,
                "logit": round(float(logits[tok_id]), 4),
            })
            if len(entries) >= top_k:
                break
        return entries

    sample_k = min(len(ranking), max(top_k * 12, 200))
    return {
        "promoted": _to_entries(ranking[:sample_k]),
        "suppressed": _to_entries(ranking[::-1][:sample_k]),
    }


# ------------------------------------------------------------------
# Full analysis
# ------------------------------------------------------------------

def _aggregate_activations(arr: np.ndarray, reduce: str) -> np.ndarray:
    """Reduce layer activations into one vector (D,)."""
    if arr.ndim == 1:
        return arr.astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected activation shape (N, D) or (D,), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("Activation array is empty.")

    if reduce == "mean":
        return arr.mean(axis=0).astype(np.float32)
    if reduce == "last":
        return arr[-1].astype(np.float32)
    raise ValueError(f"Unknown reduce method: {reduce}")


def run_logit_lens(
    model_path: str | Path,
    activations_dir: str | Path,
    output_dir: str | Path,
    top_k: int = 30,
    split: str = "test",
    reduce: str = "mean",
) -> dict[int, dict]:
    """Decode every layer's activations into vocabulary space.

    Saves ``logit_lens_report.json`` and ``logit_lens_promoted.png``.
    """
    from transformers import AutoTokenizer

    model_path = Path(model_path)
    activations_dir = Path(activations_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_dir = activations_dir / split
    layer_files = sorted(split_dir.glob("layer_*.npy"))
    if not layer_files and activations_dir.exists():
        # Fallback for flat layouts that store layer_*.npy directly.
        layer_files = sorted(activations_dir.glob("layer_*.npy"))

    if not layer_files:
        print("[logit-lens] No layer activation files found in", split_dir)
        return {}

    W, gamma = load_weights(model_path)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)

    results: dict[int, dict] = {}
    for layer_file in layer_files:
        layer_idx = int(layer_file.stem.split("_")[-1])
        acts = np.load(layer_file)
        vec = _aggregate_activations(acts, reduce=reduce)

        if vec.shape[0] != W.shape[1]:
            print(f"[logit-lens] Layer {layer_idx}: activation dim {vec.shape[0]} != "
                  f"model dim {W.shape[1]}; skipping.")
            continue

        decoded = decode_vector_to_vocab(vec, W, gamma, tokenizer, top_k)
        results[layer_idx] = decoded

        top5 = ", ".join(
            f"\"{e['token'].strip()}\" ({e['logit']:+.2f})"
            for e in decoded["promoted"][:5]
        )
        print(f"[logit-lens] Layer {layer_idx:>3d}  top-5: {top5}")

    del W, gamma
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report = {
        "model": model_path.name,
        "top_k": top_k,
        "source": "activations",
        "split": split,
        "reduce": reduce,
        "n_layers": len(results),
        "layers": {str(k): v for k, v in sorted(results.items())},
    }
    json_path = output_dir / "logit_lens_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    print(f"[logit-lens] Report → {json_path}")

    plot_logit_lens(results, output_dir)

    return results


# ------------------------------------------------------------------
# Visualization
# ------------------------------------------------------------------

def plot_logit_lens(
    results: dict[int, dict],
    output_dir: str | Path,
    show_top: int = 10,
) -> None:
    """Heatmap-table: rows = layers, columns = top-N promoted tokens."""
    if not results:
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = sorted(results.keys())
    n_layers = len(layers)

    token_texts: list[list[str]] = []
    logit_values: list[list[float]] = []

    for layer in layers:
        promoted = results[layer]["promoted"][:show_top]
        row_tokens = []
        row_logits = []
        for e in promoted:
            t = e["token"].strip()
            if not t:
                t = f"[{e['token_id']}]"
            row_tokens.append(t)
            row_logits.append(e["logit"])
        token_texts.append(row_tokens)
        logit_values.append(row_logits)

    mat = np.array(logit_values, dtype=np.float32)

    fig_height = max(4, n_layers * 0.38 + 2)
    fig, ax = plt.subplots(figsize=(max(12, show_top * 1.6), fig_height))

    vmax = np.abs(mat).max()
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd",
                   vmin=0, vmax=vmax if vmax > 0 else 1)

    for i in range(n_layers):
        for j in range(show_top):
            if j >= len(token_texts[i]):
                continue
            text = token_texts[i][j]
            if len(text) > 14:
                text = text[:12] + "..."
            brightness = mat[i, j] / (vmax if vmax > 0 else 1)
            color = "white" if brightness > 0.65 else "black"
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=max(5, min(8, 120 // n_layers)),
                    color=color, fontweight="bold")

    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f"L{l}" for l in layers], fontsize=max(5, min(8, 200 // n_layers)))
    ax.set_xticks(range(show_top))
    ax.set_xticklabels([f"#{i+1}" for i in range(show_top)], fontsize=8)
    ax.set_xlabel("Rank (highest logit first)")
    ax.set_ylabel("Layer")
    ax.set_title("Logit Lens: Activation → Vocabulary  (Top Promoted Tokens per Layer)")
    fig.colorbar(im, ax=ax, label="Logit", shrink=min(1.0, 8 / fig_height))

    fig.tight_layout()
    out = output_dir / "logit_lens_promoted.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[logit-lens] Figure → {out}")

    _plot_suppressed(results, output_dir, show_top)


def _plot_suppressed(
    results: dict[int, dict],
    output_dir: Path,
    show_top: int = 10,
) -> None:
    """Mirror figure for suppressed (most negative logit) tokens."""
    layers = sorted(results.keys())
    n_layers = len(layers)

    token_texts: list[list[str]] = []
    logit_values: list[list[float]] = []

    for layer in layers:
        suppressed = results[layer]["suppressed"][:show_top]
        row_tokens = []
        row_logits = []
        for e in suppressed:
            t = e["token"].strip()
            if not t:
                t = f"[{e['token_id']}]"
            row_tokens.append(t)
            row_logits.append(e["logit"])
        token_texts.append(row_tokens)
        logit_values.append(row_logits)

    mat = np.array(logit_values, dtype=np.float32)

    fig_height = max(4, n_layers * 0.38 + 2)
    fig, ax = plt.subplots(figsize=(max(12, show_top * 1.6), fig_height))

    vmin = mat.min()
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu_r",
                   vmin=vmin if vmin < 0 else -1, vmax=0)

    for i in range(n_layers):
        for j in range(show_top):
            if j >= len(token_texts[i]):
                continue
            text = token_texts[i][j]
            if len(text) > 14:
                text = text[:12] + "..."
            brightness = mat[i, j] / (vmin if vmin < 0 else -1)
            color = "white" if brightness > 0.65 else "black"
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=max(5, min(8, 120 // n_layers)),
                    color=color, fontweight="bold")

    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f"L{l}" for l in layers], fontsize=max(5, min(8, 200 // n_layers)))
    ax.set_xticks(range(show_top))
    ax.set_xticklabels([f"#{i+1}" for i in range(show_top)], fontsize=8)
    ax.set_xlabel("Rank (most negative logit first)")
    ax.set_ylabel("Layer")
    ax.set_title("Logit Lens: Activation → Vocabulary  (Top Suppressed Tokens per Layer)")
    fig.colorbar(im, ax=ax, label="Logit", shrink=min(1.0, 8 / fig_height))

    fig.tight_layout()
    out = output_dir / "logit_lens_suppressed.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[logit-lens] Figure → {out}")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Logit Lens: decode layer activations into vocabulary tokens."
    )
    parser.add_argument("--model-path", default="./gemma-4-31b-it",
                        help="Path to local model directory with safetensors")
    parser.add_argument("--activations-dir", default="./outputs/activations",
                        help="Directory containing split subdirs with layer_*.npy files")
    parser.add_argument("--split", default="test", choices=["positive", "negative", "test"],
                        help="Activation split to decode")
    parser.add_argument("--reduce", default="mean", choices=["mean", "last"],
                        help="How to reduce (N, D) activations into one vector per layer")
    parser.add_argument("--output-dir", default="./outputs/logit_lens",
                        help="Where to save report JSON and figures")
    parser.add_argument("--top-k", type=int, default=30,
                        help="Number of top/bottom tokens to include in report")
    args = parser.parse_args()

    run_logit_lens(
        model_path=args.model_path,
        activations_dir=args.activations_dir,
        output_dir=args.output_dir,
        top_k=args.top_k,
        split=args.split,
        reduce=args.reduce,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
