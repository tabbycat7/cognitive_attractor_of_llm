#!/usr/bin/env python3
"""Build a length-matched TCAV dataset by re-selecting negative samples.

Given a dataset JSON with train.positive/train.negative, this script picks
negative samples so their token-length distribution matches positives as closely
as possible.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


TOKEN_RE = re.compile(r"[A-Za-z']+")


def token_len(text: str) -> int:
    return len(TOKEN_RE.findall(text.lower()))


def match_without_replacement(pos_lens: np.ndarray, neg_lens: np.ndarray) -> np.ndarray:
    if len(neg_lens) < len(pos_lens):
        raise ValueError(
            "Not enough negative samples for no-replacement matching: "
            f"n_neg={len(neg_lens)} < n_pos={len(pos_lens)}"
        )
    cost = np.abs(pos_lens[:, None] - neg_lens[None, :])
    row_ind, col_ind = linear_sum_assignment(cost)
    order = np.argsort(row_ind)
    return col_ind[order]


def match_with_replacement(
    pos_lens: np.ndarray,
    neg_lens: np.ndarray,
    seed: int,
) -> np.ndarray:
    rng = random.Random(seed)
    picked: list[int] = []
    for p in pos_lens:
        d = np.abs(neg_lens - p)
        best = np.where(d == d.min())[0].tolist()
        picked.append(rng.choice(best))
    return np.array(picked, dtype=np.int64)


def summarize(name: str, arr: np.ndarray) -> str:
    return (
        f"{name}: mean={arr.mean():.2f}, std={arr.std():.2f}, "
        f"median={int(np.median(arr))}, min={int(arr.min())}, max={int(arr.max())}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Create length-matched TCAV dataset JSON.")
    parser.add_argument("--input", type=Path, default=Path("./data/signaling_game_hardneg.json"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./data/signaling_game_hardneg_lenmatched.json"),
    )
    parser.add_argument(
        "--allow-replacement",
        action="store_true",
        help="Allow reusing negative samples if needed.",
    )
    parser.add_argument(
        "--shuffle-negative-order",
        action="store_true",
        help="Shuffle selected negatives before writing output.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    train = payload.get("train", {})
    positives = train.get("positive", [])
    negatives = train.get("negative", [])

    if not isinstance(positives, list) or not isinstance(negatives, list):
        raise ValueError("Dataset must contain train.positive and train.negative lists.")
    if not positives or not negatives:
        raise ValueError("train.positive/train.negative must both be non-empty.")
    if not all(isinstance(x, str) for x in positives + negatives):
        raise ValueError("All train samples must be strings.")

    pos_lens = np.array([token_len(t) for t in positives], dtype=np.int64)
    neg_lens = np.array([token_len(t) for t in negatives], dtype=np.int64)

    if args.allow_replacement:
        neg_idx = match_with_replacement(pos_lens, neg_lens, args.seed)
    else:
        neg_idx = match_without_replacement(pos_lens, neg_lens)

    selected_neg = [negatives[i] for i in neg_idx.tolist()]
    if args.shuffle_negative_order:
        rng = random.Random(args.seed)
        rng.shuffle(selected_neg)

    out_payload = dict(payload)
    out_train = dict(train)
    out_train["negative"] = selected_neg
    out_payload["train"] = out_train
    base_name = out_payload.get("name", "tcav_dataset")
    out_payload["name"] = f"{base_name}_lenmatched"

    selected_lens = np.array([token_len(t) for t in selected_neg], dtype=np.int64)
    print("[len-match] " + summarize("positive", pos_lens))
    print("[len-match] " + summarize("negative(before)", neg_lens))
    print("[len-match] " + summarize("negative(after)", selected_lens))
    print(f"[len-match] avg |pos-neg| = {np.abs(pos_lens - selected_lens).mean():.2f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[len-match] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
