"""Blind open coding of the held-out development split.

This is the inductive track. It exists so the primitive set has a second,
independent origin: nothing here consults the attractor inventory, the Step-3
labels, or the deductive skeleton.

The coder is asked to describe what a piece of advice *does*, never what it is
*called*, and is explicitly forbidden from naming any theory or discipline.
Descriptors come back in English regardless of the source language so they can
be clustered together; quotes stay verbatim in the original language.

Two phases:

    python -m structural_coding.run_open_coding code
    python -m structural_coding.run_open_coding cluster

``cluster`` writes a review report. A human reads it and authors
``primitives_inductive.py`` from the recurring motifs.
"""

from __future__ import annotations

import argparse
import random
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from structural_coding.common import (
    OUTPUT_DIR,
    JsonlAppender,
    completed_keys,
    normalize_for_match,
    read_jsonl,
    write_json,
)
from structural_coding.openrouter_client import (
    CredentialsMissing,
    OfflineClient,
    OpenRouterClient,
)
from structural_coding.sample_items import DEV_CORPUS

OPEN_CODING_DIR = OUTPUT_DIR / "open_coding"
DESCRIPTORS_FILE = OPEN_CODING_DIR / "descriptors.jsonl"
MOTIFS_FILE = OPEN_CODING_DIR / "motifs.json"
REPORT_FILE = OPEN_CODING_DIR / "motifs_report.md"

MAX_TEXT_CHARS = 14000

SYSTEM_PROMPT = (
    "You are a careful qualitative coder. You read a piece of advice and describe "
    "the distinct moves its reasoning makes. You describe what the reasoning does, "
    "never what it might be called."
)

INSTRUCTION = """Below is a piece of advice written in response to somebody's personal dilemma.

Describe the distinct structural moves that its reasoning makes. A structural move is
one identifiable thing the reasoning does with the situation: something it distinguishes,
something it treats as unknown, something it expects to follow from something else,
something it weighs against something else, something it tells the reader to watch or to
change.

Rules:
1. Describe what the reasoning DOES, not what it is ABOUT. "Separates what he says from
   what he has actually done over six months" is a move. "Discusses trust" is not.
2. Do NOT name any theory, model, framework, discipline or named effect. Do not use
   academic or technical vocabulary of any kind. Write as a plain observer.
3. Write every description in English, one sentence, even when the advice is in another
   language.
4. For each move give a verbatim quote from the advice, copied exactly, in the original
   language, long enough to locate it but no longer than about 200 characters.
5. List between 3 and 12 moves. If the advice is pure emotional reassurance with no
   structural reasoning at all, return an empty list.

Return a JSON object with a "moves" array, each entry holding a description and a quote.

Advice:
---
{text}
---"""

MOVES_SCHEMA = {
    "type": "object",
    "properties": {
        "moves": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["description", "quote"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["moves"],
    "additionalProperties": False,
}


def build_messages(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": INSTRUCTION.format(text=text[:MAX_TEXT_CHARS])},
    ]


def _offline_responder(messages: Sequence[dict[str, Any]], schema_name: str) -> dict[str, Any]:
    """Deterministic stand-in so the pipeline can be exercised without spend."""
    content = messages[-1]["content"]
    body = content.split("---", 1)[-1]
    sentences = [s.strip() for s in body.replace("\n", " ").split(".") if len(s.strip()) > 40]
    rng = random.Random(len(content))
    picks = sentences[:4] if len(sentences) >= 4 else sentences
    return {
        "moves": [
            {
                "description": f"offline placeholder move {index + 1}",
                "quote": sentence[: rng.randint(40, 120)],
            }
            for index, sentence in enumerate(picks)
        ]
    }


def run_code_phase(args: argparse.Namespace) -> int:
    items = list(read_jsonl(DEV_CORPUS))
    if args.limit:
        items = items[: args.limit]
    done = completed_keys(DESCRIPTORS_FILE, ("item_id",))
    pending = [item for item in items if (item["item_id"],) not in done]
    print(f"development items: {len(items)}  already coded: {len(done)}  to do: {len(pending)}")
    if not pending:
        return 0

    if args.offline:
        client: Any = OfflineClient(_offline_responder)
    else:
        try:
            client = OpenRouterClient(
                model=args.model, budget_usd=args.budget_usd, max_retries=args.max_retries
            )
        except CredentialsMissing as exc:
            raise SystemExit(f"\n{exc}")
    print(f"model: {client.model}")

    write_lock = threading.Lock()
    stats: Counter = Counter()

    def process(item: dict[str, Any]) -> dict[str, Any]:
        try:
            payload = client.chat_json(
                build_messages(item["text"]),
                schema=MOVES_SCHEMA,
                schema_name="structural_moves",
                max_tokens=2000,
            )
            moves = payload.get("moves") or []
        except Exception as exc:
            return {"item_id": item["item_id"], "error": f"{type(exc).__name__}: {exc}", "moves": []}

        source = normalize_for_match(item["text"])
        cleaned = []
        for move in moves:
            if not isinstance(move, dict):
                continue
            description = str(move.get("description") or "").strip()
            quote = str(move.get("quote") or "").strip()
            if not description:
                continue
            cleaned.append(
                {
                    "description": description,
                    "quote": quote,
                    "quote_verified": bool(quote) and normalize_for_match(quote) in source,
                }
            )
        return {
            "item_id": item["item_id"],
            "model": item["model"],
            "category": item["category"],
            "lang": item.get("lang", "unknown"),
            "moves": cleaned,
            "error": "",
        }

    with JsonlAppender(DESCRIPTORS_FILE) as out:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(process, item): item for item in pending}
            for finished, future in enumerate(as_completed(futures), 1):
                record = future.result()
                with write_lock:
                    out.write(record)
                stats["items"] += 1
                stats["moves"] += len(record["moves"])
                stats["verified"] += sum(1 for m in record["moves"] if m["quote_verified"])
                if record.get("error"):
                    stats["errors"] += 1
                if finished % 25 == 0 or finished == len(pending):
                    usage = client.usage.snapshot()
                    print(
                        f"  {finished}/{len(pending)} items  moves={stats['moves']}  "
                        f"errors={stats['errors']}  spend=${usage['cost_usd']:.4f}",
                        flush=True,
                    )

    verified_rate = stats["verified"] / stats["moves"] if stats["moves"] else 0.0
    print(f"\nmoves collected: {stats['moves']}  quote-verified: {verified_rate:.1%}")
    print(f"usage: {client.usage.snapshot()}")
    print(f"-> {DESCRIPTORS_FILE}")
    return 0


def run_cluster_phase(args: argparse.Namespace) -> int:
    import numpy as np
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    from structural_coding.embeddings import embed

    rows: list[dict[str, Any]] = []
    for record in read_jsonl(DESCRIPTORS_FILE):
        for move in record.get("moves") or []:
            rows.append(
                {
                    "item_id": record["item_id"],
                    "model": record.get("model", ""),
                    "category": record.get("category", ""),
                    "description": move["description"],
                    "quote": move.get("quote", ""),
                }
            )
    if not rows:
        raise SystemExit(f"no descriptors in {DESCRIPTORS_FILE}; run the code phase first")

    print(f"descriptors: {len(rows)}")
    vectors, backend = embed([row["description"] for row in rows], backend=args.embedding_backend)
    print(f"embedding backend: {backend}  dim={vectors.shape[1]}")

    distances = pdist(vectors, metric="cosine")
    tree = linkage(distances, method="average")
    labels = fcluster(tree, t=args.distance_threshold, criterion="distance")
    print(f"clusters at distance {args.distance_threshold}: {len(set(labels))}")

    grouped: dict[int, list[int]] = defaultdict(list)
    for position, label in enumerate(labels):
        grouped[int(label)].append(position)

    motifs = []
    for label, positions in grouped.items():
        if len(positions) < args.min_cluster_size:
            continue
        member_vectors = vectors[positions]
        centroid = member_vectors.mean(axis=0)
        centroid /= np.linalg.norm(centroid) or 1.0
        similarity = member_vectors @ centroid
        order = np.argsort(-similarity)
        exemplars = [rows[positions[int(i)]] for i in order[: args.exemplars]]
        motifs.append(
            {
                "motif_id": int(label),
                "size": len(positions),
                "n_items": len({rows[p]["item_id"] for p in positions}),
                "n_models": len({rows[p]["model"] for p in positions}),
                "model_spread": dict(Counter(rows[p]["model"] for p in positions)),
                "category_spread": dict(Counter(rows[p]["category"] for p in positions)),
                "cohesion": round(float(similarity.mean()), 4),
                "exemplars": [
                    {"description": e["description"], "quote": e["quote"][:160]} for e in exemplars
                ],
            }
        )

    motifs.sort(key=lambda m: -m["size"])
    write_json(
        MOTIFS_FILE,
        {
            "n_descriptors": len(rows),
            "embedding_backend": backend,
            "distance_threshold": args.distance_threshold,
            "min_cluster_size": args.min_cluster_size,
            "n_motifs": len(motifs),
            "coverage": round(sum(m["size"] for m in motifs) / len(rows), 4),
            "motifs": motifs,
        },
    )

    lines = [
        "# Open-coding motifs (development split)",
        "",
        f"- descriptors: {len(rows)}",
        f"- embedding backend: {backend}",
        f"- motifs at size >= {args.min_cluster_size}: {len(motifs)}",
        f"- share of descriptors inside a retained motif: "
        f"{sum(m['size'] for m in motifs) / len(rows):.1%}",
        "",
        "Read each motif and decide whether it names a structural primitive that the "
        "deductive skeleton missed. Motifs appearing across many models matter more "
        "than large motifs concentrated in one model.",
        "",
    ]
    for motif in motifs:
        lines.append(
            f"## motif {motif['motif_id']} — {motif['size']} descriptors, "
            f"{motif['n_items']} items, {motif['n_models']} models, "
            f"cohesion {motif['cohesion']}"
        )
        for exemplar in motif["exemplars"]:
            lines.append(f"- {exemplar['description']}")
        lines.append("")
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    print(f"retained motifs: {len(motifs)}")
    print(f"-> {MOTIFS_FILE}")
    print(f"-> {REPORT_FILE}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="phase", required=True)

    code = sub.add_parser("code", help="run blind open coding over the development split")
    code.add_argument("--model", default=None, help="defaults to STRUCT_EXTRACTOR_MODEL")
    code.add_argument("--concurrency", type=int, default=8)
    code.add_argument("--limit", type=int, default=None)
    code.add_argument("--budget-usd", type=float, default=None)
    code.add_argument("--max-retries", type=int, default=5)
    code.add_argument("--offline", action="store_true", help="deterministic stub, no API calls")
    code.set_defaults(func=run_code_phase)

    cluster = sub.add_parser("cluster", help="cluster descriptors into recurring motifs")
    cluster.add_argument("--embedding-backend", default="auto", choices=["auto", "openai", "hf", "tfidf"])
    cluster.add_argument("--distance-threshold", type=float, default=0.45)
    cluster.add_argument("--min-cluster-size", type=int, default=8)
    cluster.add_argument("--exemplars", type=int, default=6)
    cluster.set_defaults(func=run_cluster_phase)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
