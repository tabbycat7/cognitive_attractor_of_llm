"""Rank OpenRouter models for the Stage-1 extraction workload by projected cost.

The catalogue's headline price per million tokens is not the number that
matters; what matters is the price of *this* job. So the estimate is built from
the actual workload: 8000 documents, four bundles each, with the token counts
measured off the real corpus rather than guessed.

    python -m structural_coding.tools_pick_model
    python -m structural_coding.tools_pick_model --top 40 --min-context 65536
    python -m structural_coding.tools_pick_model --only qwen/qwen3-32b z-ai/glm-4.7-flash
"""

from __future__ import annotations

import argparse

from structural_coding.common import read_jsonl
from structural_coding.openrouter_client import list_models
from structural_coding.sample_items import ANALYSIS_CORPUS

BUNDLES_PER_ITEM = 4
# Output is 13 short objects: a key, a boolean, and a quote when present.
OUTPUT_TOKENS_PER_CALL = 600
PROBE_TOKENS_PER_CALL = 750
SYSTEM_TOKENS = 90

# Vendors whose models are subjects of the study. Using one of them as the
# extractor invites the objection that the judge recognises its own writing.
SUBJECT_VENDORS = (
    "openai", "anthropic", "google", "deepseek", "bytedance", "bytedance-seed",
    "minimax", "moonshotai", "doubao",
)


def estimate_document_tokens() -> tuple[float, int]:
    """Mean tokens per document, counted off the corpus we will actually send.

    Chinese runs near one token per character while English runs near one per
    four, and this corpus is roughly half and half, so a single characters-per-
    token constant would be wrong by a factor of three for half the rows.
    """
    if not ANALYSIS_CORPUS.exists():
        return 2000.0, 0
    total, count = 0.0, 0
    for record in read_jsonl(ANALYSIS_CORPUS):
        text = record["text"][:20000]
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        latin = len(text) - cjk
        total += cjk * 0.95 + latin / 3.7
        count += 1
    return (total / count if count else 2000.0), count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--min-context", type=int, default=32768)
    parser.add_argument("--cache-discount", type=float, default=0.25,
                        help="price multiplier assumed for a cached prefix")
    parser.add_argument("--only", nargs="*", default=None, help="report just these model ids")
    parser.add_argument("--exclude-subject-vendors", action="store_true")
    parser.add_argument("--pilot-items", type=int, default=100)
    args = parser.parse_args(argv)

    doc_tokens, n_items = estimate_document_tokens()
    n_items = n_items or 8000
    n_calls = n_items * BUNDLES_PER_ITEM
    input_tokens = doc_tokens + PROBE_TOKENS_PER_CALL + SYSTEM_TOKENS

    print(f"corpus: {n_items} documents, mean {doc_tokens:.0f} tokens each")
    print(f"workload: {n_calls} calls, ~{input_tokens:.0f} in / {OUTPUT_TOKENS_PER_CALL} out per call")
    print(f"total: {n_calls * input_tokens / 1e6:.1f}M input, "
          f"{n_calls * OUTPUT_TOKENS_PER_CALL / 1e6:.1f}M output tokens\n")

    wanted = set(args.only) if args.only else None
    rows = []
    for model in list_models("structured_outputs"):
        model_id = model.get("id") or ""
        if wanted is not None and model_id not in wanted:
            continue
        pricing = model.get("pricing") or {}
        try:
            price_in = float(pricing.get("prompt") or 0)
            price_out = float(pricing.get("completion") or 0)
        except (TypeError, ValueError):
            continue
        context = int(model.get("context_length") or 0)
        if wanted is None:
            if context < args.min_context:
                continue
            if price_in <= 0 and price_out <= 0:
                continue  # free tiers are rate limited well below this workload
            if args.exclude_subject_vendors and model_id.split("/")[0] in SUBJECT_VENDORS:
                continue

        uncached = n_calls * (input_tokens * price_in + OUTPUT_TOKENS_PER_CALL * price_out)
        # Three of every four bundles reuse the same document prefix.
        cached_share = 0.75 * doc_tokens
        fresh = input_tokens - cached_share
        cached = n_calls * (
            (fresh + cached_share * args.cache_discount) * price_in
            + OUTPUT_TOKENS_PER_CALL * price_out
        )
        pilot = uncached * args.pilot_items / n_items
        rows.append((uncached, cached, pilot, model_id, price_in * 1e6, price_out * 1e6, context))

    rows.sort()
    print(f"{'no cache':>10} {'w/ cache':>10} {'pilot':>8}  {'in/1M':>8} {'out/1M':>8}  {'ctx':>9}  id")
    for uncached, cached, pilot, model_id, price_in, price_out, context in rows[: args.top]:
        print(f"${uncached:9.2f} ${cached:9.2f} ${pilot:7.3f}  {price_in:8.3f} {price_out:8.3f}  "
              f"{context:9d}  {model_id}")
    if wanted:
        missing = wanted - {row[3] for row in rows}
        if missing:
            print(f"\nnot found or no structured-output support: {sorted(missing)}")
    else:
        print(f"\n{len(rows)} models met the filters "
              f"(structured outputs, context >= {args.min_context}, paid tier"
              f"{', non-subject vendors' if args.exclude_subject_vendors else ''})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
