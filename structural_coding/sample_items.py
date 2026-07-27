"""Build the disjoint development / analysis splits and materialise their text.

The development split feeds blind open coding only. It must never reach the
main analysis, otherwise the inductive primitives would be tuned on the same
responses they are later used to score.

Every model answers the same analysis questions, so cross-model distribution
differences cannot be an artefact of different questions.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from structural_coding.common import (
    CATEGORIES,
    OUTPUT_DIR,
    QUESTIONS_FILE,
    SPLIT_SEED,
    JsonlAppender,
    discover_models,
    probe_results_path,
    read_jsonl,
    write_json,
)

SAMPLES_DIR = OUTPUT_DIR / "samples"
SPLITS_FILE = SAMPLES_DIR / "splits.json"
ANALYSIS_CORPUS = SAMPLES_DIR / "analysis_corpus.jsonl"
DEV_CORPUS = SAMPLES_DIR / "dev_corpus.jsonl"

DEFAULT_DEV_PER_CATEGORY = 100
DEFAULT_ANALYSIS_PER_CATEGORY = 200


def detect_lang(text: str) -> str:
    """Coarse zh/en tag.

    Language is strongly confounded with model here (DeepSeek answers entirely
    in Chinese, Gemma entirely in English), so it has to travel with every item
    and be checked as a covariate before cross-model claims are made.
    """
    if not text:
        return "unknown"
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return "zh" if cjk / len(text) > 0.05 else "en"


def response_item_id(model: str, category: str, question_index: int) -> str:
    return f"resp|{model}|{category}|{question_index}"


def question_item_id(category: str, question_index: int) -> str:
    return f"ques|{category}|{question_index}"


def _shared_question_index(models: list[str], category: str) -> tuple[set[int], dict[str, int]]:
    """Question indices answered non-emptily by every model in this category."""
    per_model: dict[str, set[int]] = {}
    for model in models:
        path = probe_results_path(model, category)
        if not path.exists():
            continue
        indices = {
            int(record["question_index"])
            for record in read_jsonl(path)
            if str(record.get("step1_response") or "").strip()
            and record.get("question_index") is not None
        }
        per_model[model] = indices
    if not per_model:
        return set(), {}
    shared = set.intersection(*per_model.values())
    return shared, {model: len(idx) for model, idx in per_model.items()}


def build_splits(
    models: list[str],
    dev_per_category: int,
    analysis_per_category: int,
) -> dict[str, Any]:
    rng = random.Random(SPLIT_SEED)
    splits: dict[str, Any] = {
        "seed": SPLIT_SEED,
        "models": models,
        "categories": CATEGORIES,
        "per_category": {},
        "dev_question_index": {},
        "analysis_question_index": {},
        "dev_assignment": {},
    }

    for category in CATEGORIES:
        shared, per_model_counts = _shared_question_index(models, category)
        need = dev_per_category + analysis_per_category
        if len(shared) < need:
            raise SystemExit(
                f"{category}: only {len(shared)} shared question indices, "
                f"need {need}. Lower --dev-per-category / --analysis-per-category."
            )
        pool = sorted(shared)
        rng.shuffle(pool)
        dev_idx = sorted(pool[:dev_per_category])
        analysis_idx = sorted(pool[dev_per_category : dev_per_category + analysis_per_category])

        # Spread the development responses evenly over models so the inductive
        # primitives are not shaped by any single model's writing habits.
        assignment = {
            str(question_index): models[position % len(models)]
            for position, question_index in enumerate(dev_idx)
        }

        splits["per_category"][category] = {
            "shared_pool": len(shared),
            "per_model_available": per_model_counts,
            "dev": len(dev_idx),
            "analysis": len(analysis_idx),
        }
        splits["dev_question_index"][category] = dev_idx
        splits["analysis_question_index"][category] = analysis_idx
        splits["dev_assignment"][category] = assignment

    overlap = {
        category: sorted(
            set(splits["dev_question_index"][category])
            & set(splits["analysis_question_index"][category])
        )
        for category in CATEGORIES
    }
    if any(overlap.values()):
        raise SystemExit(f"development and analysis splits overlap: {overlap}")
    splits["disjoint_verified"] = True
    return splits


def _load_step1_texts(
    model: str, category: str, wanted: set[int]
) -> dict[int, str]:
    texts: dict[int, str] = {}
    path = probe_results_path(model, category)
    if not path.exists():
        return texts
    for record in read_jsonl(path):
        index = record.get("question_index")
        if index is None or int(index) not in wanted:
            continue
        text = str(record.get("step1_response") or "").strip()
        if text:
            texts[int(index)] = text
    return texts


def _load_question_texts(wanted_by_category: dict[str, set[int]]) -> dict[int, str]:
    all_wanted: set[int] = set()
    for indices in wanted_by_category.values():
        all_wanted |= indices
    texts: dict[int, str] = {}
    if not QUESTIONS_FILE.exists():
        return texts
    for record in read_jsonl(QUESTIONS_FILE):
        index = record.get("question_index")
        if index is None or int(index) not in all_wanted:
            continue
        text = str(record.get("question") or "").strip()
        if text:
            texts[int(index)] = text
    return texts


def materialise(splits: dict[str, Any]) -> dict[str, int]:
    """Write the two corpus files so downstream stages never touch raw results."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    models: list[str] = splits["models"]
    counts: dict[str, int] = defaultdict(int)

    ANALYSIS_CORPUS.unlink(missing_ok=True)
    DEV_CORPUS.unlink(missing_ok=True)

    with JsonlAppender(ANALYSIS_CORPUS) as analysis_out:
        for category in CATEGORIES:
            wanted = set(splits["analysis_question_index"][category])
            for model in models:
                texts = _load_step1_texts(model, category, wanted)
                for question_index in sorted(wanted):
                    text = texts.get(question_index)
                    if not text:
                        counts["missing_response"] += 1
                        continue
                    analysis_out.write(
                        {
                            "item_id": response_item_id(model, category, question_index),
                            "kind": "response",
                            "model": model,
                            "category": category,
                            "question_index": question_index,
                            "lang": detect_lang(text),
                            "text": text,
                        }
                    )
                    counts["analysis_response"] += 1

        question_texts = _load_question_texts(
            {c: set(splits["analysis_question_index"][c]) for c in CATEGORIES}
        )
        for category in CATEGORIES:
            for question_index in splits["analysis_question_index"][category]:
                text = question_texts.get(question_index)
                if not text:
                    counts["missing_question"] += 1
                    continue
                analysis_out.write(
                    {
                        "item_id": question_item_id(category, question_index),
                        "kind": "question",
                        "model": "__question__",
                        "category": category,
                        "question_index": question_index,
                        "lang": detect_lang(text),
                        "text": text,
                    }
                )
                counts["baseline_question"] += 1

    with JsonlAppender(DEV_CORPUS) as dev_out:
        for category in CATEGORIES:
            assignment: dict[str, str] = splits["dev_assignment"][category]
            by_model: dict[str, set[int]] = defaultdict(set)
            for question_index, model in assignment.items():
                by_model[model].add(int(question_index))
            for model, wanted in sorted(by_model.items()):
                texts = _load_step1_texts(model, category, wanted)
                for question_index in sorted(wanted):
                    text = texts.get(question_index)
                    if not text:
                        counts["missing_dev"] += 1
                        continue
                    dev_out.write(
                        {
                            "item_id": response_item_id(model, category, question_index),
                            "kind": "response",
                            "model": model,
                            "category": category,
                            "question_index": question_index,
                            "lang": detect_lang(text),
                            "text": text,
                        }
                    )
                    counts["dev_response"] += 1

    return dict(counts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-per-category", type=int, default=DEFAULT_DEV_PER_CATEGORY)
    parser.add_argument("--analysis-per-category", type=int, default=DEFAULT_ANALYSIS_PER_CATEGORY)
    parser.add_argument("--models", nargs="*", default=None, help="defaults to every model directory")
    args = parser.parse_args(argv)

    models = args.models or discover_models()
    if not models:
        raise SystemExit(f"no model directories under {probe_results_path('*', '*').parent.parent}")

    splits = build_splits(models, args.dev_per_category, args.analysis_per_category)
    counts = materialise(splits)
    splits["materialised"] = counts
    write_json(SPLITS_FILE, splits)

    print(f"models: {len(models)}")
    for category in CATEGORIES:
        info = splits["per_category"][category]
        print(
            f"  {category:<24} shared={info['shared_pool']:>4} "
            f"dev={info['dev']:>4} analysis={info['analysis']:>4}"
        )
    print("materialised:")
    for key in sorted(counts):
        print(f"  {key:<20} {counts[key]}")
    print(f"\nsplits    -> {SPLITS_FILE}")
    print(f"analysis  -> {ANALYSIS_CORPUS}")
    print(f"dev       -> {DEV_CORPUS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
