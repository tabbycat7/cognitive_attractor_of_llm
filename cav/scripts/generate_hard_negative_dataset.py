#!/usr/bin/env python3
"""Generate a harder negative split for TCAV training.

This script rewrites/extends negative examples so they still mention
cost/commitment-like surface cues, but explicitly break signaling-game
mechanisms (no private information advantage, easy mimicry, no separation).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path


HARD_NEG_CLAUSES = [
    (
        "It looks costly, yet everyone can copy it and true quality is directly observed."
    ),
    (
        "The move seems impressive, but policy requires it for all and outcomes are transparent."
    ),
    (
        "Both high and low types face similar net costs, so it cannot separate types."
    ),
    (
        "Third-party checks already reveal performance, so observers learn little from this action."
    ),
    (
        "It can be framed as commitment, but it is cheap to fake and becomes pooling behavior."
    ),
]

PAD_PHRASES = [
    "As a result, this behavior has weak diagnostic value under asymmetric information.",
    "Rational receivers therefore should not update beliefs much from this display.",
    "The same action can be mimicked by almost any type at comparable cost.",
    "Observed outcomes, not the display itself, provide the real evidence here.",
    "This is consistent with pooling behavior rather than a separating signal.",
]

TOKEN_RE = re.compile(r"[A-Za-z']+")


def _normalize_sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    if text[-1] not in ".!?":
        return text + "."
    return text


def make_hard_negative(text: str, idx: int) -> str:
    base = _normalize_sentence(text)
    clause = HARD_NEG_CLAUSES[idx % len(HARD_NEG_CLAUSES)]
    return f"{base} {clause}"


def token_len(text: str) -> int:
    return len(TOKEN_RE.findall(text.lower()))


def pad_to_target_length(text: str, target_len: int, idx: int) -> str:
    out = text
    j = idx
    while token_len(out) < target_len:
        out = f"{out} {PAD_PHRASES[j % len(PAD_PHRASES)]}"
        j += 1
    return out


def build_negatives(
    base_negatives: list[str],
    target_count: int,
    seed: int,
    target_lengths: list[int] | None,
) -> list[str]:
    if not base_negatives:
        raise ValueError("Input dataset train.negative is empty.")

    rng = random.Random(seed)
    shuffled = list(base_negatives)
    rng.shuffle(shuffled)

    out: list[str] = []
    for i in range(target_count):
        src = shuffled[i % len(shuffled)]
        text = make_hard_negative(src, i)
        if target_lengths:
            text = pad_to_target_length(text, target_lengths[i], i)
        out.append(text)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate hard negatives for a TCAV dataset JSON.")
    parser.add_argument("--input", type=Path, default=Path("./data/signaling_game.json"))
    parser.add_argument("--output", type=Path, default=Path("./data/signaling_game_hardneg.json"))
    parser.add_argument(
        "--target-negative-count",
        type=int,
        default=None,
        help="Target negative count. Default: match positive count.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--match-positive-lengths",
        action="store_true",
        help="Pad hard negatives to approximate positive length distribution.",
    )
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    train = payload.get("train", {})
    positives = train.get("positive", [])
    negatives = train.get("negative", [])

    if not isinstance(positives, list) or not isinstance(negatives, list):
        raise ValueError("Dataset must contain train.positive and train.negative lists.")
    if not all(isinstance(x, str) for x in positives + negatives):
        raise ValueError("All train samples must be strings.")

    target_count = args.target_negative_count
    if target_count is None:
        target_count = len(positives)

    target_lengths: list[int] | None = None
    if args.match_positive_lengths:
        rng = random.Random(args.seed)
        pos_lens = [token_len(t) for t in positives]
        if not pos_lens:
            raise ValueError("train.positive is empty.")
        if target_count <= len(pos_lens):
            sampled = list(pos_lens)
            rng.shuffle(sampled)
            target_lengths = sampled[:target_count]
        else:
            target_lengths = [pos_lens[i % len(pos_lens)] for i in range(target_count)]
            rng.shuffle(target_lengths)

    hard_negatives = build_negatives(negatives, target_count, args.seed, target_lengths)

    out_payload = dict(payload)
    out_train = dict(train)
    out_train["negative"] = hard_negatives
    out_payload["train"] = out_train
    base_name = out_payload.get("name", "tcav_dataset")
    out_payload["name"] = f"{base_name}_hardneg"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"[hard-neg] input : {args.input}")
    print(f"[hard-neg] output: {args.output}")
    print(f"[hard-neg] positive count: {len(positives)}")
    print(f"[hard-neg] negative count: {len(hard_negatives)}")
    if hard_negatives:
        pos_len = [token_len(t) for t in positives] if positives else [0]
        neg_len = [token_len(t) for t in hard_negatives]
        print(f"[hard-neg] length mean pos={sum(pos_len)/len(pos_len):.2f} neg={sum(neg_len)/len(neg_len):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
