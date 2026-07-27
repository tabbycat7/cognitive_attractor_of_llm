"""Pluggable sentence embeddings for clustering open-coding descriptors.

OpenRouter does not serve embeddings, so this is the one place that reaches a
different provider. Three backends, tried in order of fidelity:

``openai``  an OpenAI-compatible ``/embeddings`` endpoint
``hf``      a local transformers encoder with mean pooling
``tfidf``   character-and-word n-grams, no network, no model download

The descriptors being clustered are short English phrases by construction (the
open-coding prompt fixes the descriptor language even when the source text is
Chinese), so even the fallback stays usable.
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from structural_coding.openrouter_client import load_env

DEFAULT_HF_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_OPENAI_MODEL = "text-embedding-3-small"


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _embed_openai(texts: Sequence[str], model: str, batch_size: int = 256) -> np.ndarray:
    import httpx

    api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    base_url = (
        os.getenv("EMBEDDING_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).rstrip("/")
    if not api_key:
        raise RuntimeError("no EMBEDDING_API_KEY / OPENAI_API_KEY for the openai backend")

    vectors: list[list[float]] = []
    with httpx.Client(timeout=120.0, headers={"Authorization": f"Bearer {api_key}"}) as client:
        for start in range(0, len(texts), batch_size):
            chunk = list(texts[start : start + batch_size])
            response = client.post(
                f"{base_url}/embeddings", json={"model": model, "input": chunk}
            )
            response.raise_for_status()
            payload = response.json()["data"]
            payload.sort(key=lambda row: row["index"])
            vectors.extend(row["embedding"] for row in payload)
    return _l2_normalise(np.asarray(vectors, dtype=np.float32))


def _embed_hf(texts: Sequence[str], model_name: str, batch_size: int = 32) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            encoded = tokenizer(
                batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
            ).to(device)
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            chunks.append(pooled.cpu().numpy())
    return _l2_normalise(np.vstack(chunks).astype(np.float32))


def _embed_tfidf(texts: Sequence[str]) -> np.ndarray:
    import warnings

    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(
        sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=20000
    )
    matrix = vectorizer.fit_transform(list(texts))
    n_components = min(256, max(2, min(matrix.shape) - 1))
    with warnings.catch_warnings():
        # Degenerate corpora (near-identical descriptors) give zero total
        # variance; the decomposition is still usable for cosine clustering.
        warnings.simplefilter("ignore", RuntimeWarning)
        reduced = TruncatedSVD(n_components=n_components, random_state=0).fit_transform(matrix)
    return _l2_normalise(np.asarray(reduced, dtype=np.float32))


def embed(
    texts: Sequence[str],
    backend: str = "auto",
    model: str | None = None,
) -> tuple[np.ndarray, str]:
    """Return L2-normalised embeddings plus the backend actually used."""
    load_env()
    if not texts:
        return np.zeros((0, 1), dtype=np.float32), "none"

    order = (
        [backend]
        if backend != "auto"
        else (["openai"] if (os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")) else [])
        + ["hf", "tfidf"]
    )

    errors: list[str] = []
    for candidate in order:
        try:
            if candidate == "openai":
                return _embed_openai(texts, model or os.getenv("EMBEDDING_MODEL") or DEFAULT_OPENAI_MODEL), "openai"
            if candidate == "hf":
                return _embed_hf(texts, model or os.getenv("EMBEDDING_MODEL") or DEFAULT_HF_MODEL), "hf"
            if candidate == "tfidf":
                return _embed_tfidf(texts), "tfidf"
            raise ValueError(f"unknown embedding backend {candidate!r}")
        except Exception as exc:  # fall through to the next backend
            errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
    raise RuntimeError("every embedding backend failed:\n  " + "\n  ".join(errors))
