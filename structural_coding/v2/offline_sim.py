"""Deterministic, zero-network extractor for v2 smoke tests.

The simulator consumes exactly the opaque ``qN`` probes sent by Stage 1.  It
looks up identities by theory-neutral question text, never by exposing IDs in
the prompt.  Correlated group-level activation gives Stage 2 non-trivial
combinations to exercise while remaining completely reproducible.
"""

from __future__ import annotations

import json
import random
import zlib
from typing import Any, Sequence

from structural_coding.v2.catalog import profile_primitives

BASE_RATE = 0.08
ACTIVE_GROUP_RATE = 0.82
QUESTION_SCALE = 0.35


def stable_seed(*parts: str) -> int:
    """A process-independent seed (unlike Python's salted ``hash``)."""

    return zlib.crc32("|".join(parts).encode("utf-8"))


def _source_text(messages: Sequence[dict[str, Any]]) -> str:
    if len(messages) < 2:
        return ""
    wrapped = str(messages[1].get("content", ""))
    if "---" not in wrapped:
        return wrapped
    try:
        return wrapped.split("---", 1)[1].rsplit("---", 1)[0].strip()
    except (IndexError, ValueError):
        return wrapped


def _probe_payload(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if not messages:
        return []
    blob = str(messages[-1].get("content", ""))
    try:
        start = blob.index("[")
        end = blob.rindex("]") + 1
        parsed = json.loads(blob[start:end])
    except (ValueError, json.JSONDecodeError):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def _quote(text: str, primitive_id: str) -> str:
    """Return a non-trivial verbatim span accepted by the quote verifier."""

    compact = text.strip()
    if not compact:
        return ""
    width = min(len(compact), 72)
    if len(compact) <= width:
        return compact
    picker = random.Random(stable_seed(text[:500], primitive_id, "quote"))
    start = picker.randrange(0, len(compact) - width + 1)
    return compact[start : start + width]


def simulate_vector(
    text: str,
    *,
    profile_id: str,
    is_question: bool,
) -> dict[str, bool]:
    """Generate a stable vector with correlated activation inside v2 groups."""

    primitives = profile_primitives(profile_id)
    group_ids = sorted({primitive.group_id for primitive in primitives})
    selector = random.Random(stable_seed(profile_id, text[:500], str(len(text))))
    if group_ids:
        n_active = min(len(group_ids), 1 + selector.randrange(min(3, len(group_ids))))
        active_groups = set(selector.sample(group_ids, k=n_active))
    else:
        active_groups = set()

    scale = QUESTION_SCALE if is_question else 1.0
    vector: dict[str, bool] = {}
    for primitive in primitives:
        rate = ACTIVE_GROUP_RATE if primitive.group_id in active_groups else BASE_RATE
        draw = random.Random(
            stable_seed(profile_id, text[:500], primitive.id, str(len(text)))
        )
        vector[primitive.id] = draw.random() < rate * scale
    return vector


def make_responder(
    profile_id: str,
    question_texts: set[str] | None = None,
):
    """Build the responder callback expected by ``OfflineClient``."""

    primitives = profile_primitives(profile_id)
    question_to_id = {primitive.question: primitive.id for primitive in primitives}
    question_prefixes = {text[:200] for text in (question_texts or set())}

    def responder(
        messages: Sequence[dict[str, Any]],
        schema_name: str,
    ) -> dict[str, Any]:
        del schema_name
        text = _source_text(messages)
        vector = simulate_vector(
            text,
            profile_id=profile_id,
            is_question=text[:200] in question_prefixes,
        )
        answers: list[dict[str, Any]] = []
        for probe in _probe_payload(messages):
            primitive_id = question_to_id.get(str(probe.get("question", "")))
            present = bool(vector.get(primitive_id, False)) if primitive_id else False
            answers.append(
                {
                    "key": str(probe.get("key", "")),
                    "present": present,
                    "quote": _quote(text, primitive_id) if present and primitive_id else "",
                }
            )
        return {"answers": answers}

    return responder


__all__ = ["make_responder", "simulate_vector", "stable_seed"]
