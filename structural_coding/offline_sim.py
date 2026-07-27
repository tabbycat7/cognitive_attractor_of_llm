"""Deterministic stand-in extractor for offline testing.

Nothing here touches the scientific result. It exists so the whole pipeline —
bundling, quote verification, truth table, latent class analysis, every figure —
can be exercised and debugged without an API key and without spend.

The simulator deliberately emits *correlated* vectors rather than noise. A
uniform random extractor would make the latent-structure stage look broken when
it is in fact working, and would hide bugs in the agreement statistics.
"""

from __future__ import annotations

import json
import random
import zlib
from typing import Any, Sequence

from structural_coding.primitives import PRIMITIVES

# Probes carry an opaque key, so the simulator recovers the primitive from the
# question text — the same information a real extractor works from.
QUESTION_TO_ID = {p.question: p.id for p in PRIMITIVES}

# Latent profiles mirroring a few of the truth table's conjunctions, so Stage 2A
# and Stage 2B have coherent structure to recover during a dry run.
PROFILES: dict[str, tuple[str, ...]] = {
    "evidence": (
        "unobservable_state", "competing_explanations", "new_observation_available",
        "observation_discriminates", "revise_judgment_on_evidence", "noise_vs_true_pattern",
    ),
    "disclosure": (
        "knowledge_gap_between_parties", "self_action_visible",
        "action_costly_hard_to_fake", "other_infers_from_action", "elicit_other_to_reveal",
    ),
    "strategy": (
        "multiple_agents_own_goals", "payoff_interdependence", "anticipate_other_response",
        "mutual_stability_or_deadlock", "repeated_interaction_reputation",
    ),
    "valuation": (
        "enumerated_outcomes", "likelihood_of_outcomes", "magnitude_of_outcomes",
        "weigh_options_to_choose", "protect_the_downside",
    ),
    "regulation": (
        "action_outcome_loop", "monitor_and_correct", "explicit_target_level",
        "self_amplifying_spiral", "stuck_in_state",
    ),
    "timing": (
        "now_vs_later_tradeoff", "value_of_waiting", "stopping_rule",
        "sequential_trying", "try_new_vs_stick",
    ),
}

BASE_RATE = 0.06
IN_PROFILE_RATE = 0.78
# The question corpus is the base-rate control, so it must come out thinner than
# the answers; otherwise a dry run cannot tell a working A2 check from a broken one.
QUESTION_SCALE = 0.4


def stable_seed(*parts: str) -> int:
    """Process-independent seed; ``hash()`` on str is salted per interpreter."""
    return zlib.crc32("|".join(parts).encode("utf-8"))


def simulate_vector(text: str, is_question: bool) -> dict[str, bool]:
    """The latent truth this simulator commits to for one document."""
    rng = random.Random(stable_seed(text[:400], str(len(text))))
    active: set[str] = set()
    for name in rng.sample(sorted(PROFILES), k=rng.choice([1, 1, 2])):
        active |= set(PROFILES[name])
    scale = QUESTION_SCALE if is_question else 1.0

    vector: dict[str, bool] = {}
    for primitive in PRIMITIVES:
        draw = random.Random(stable_seed(text[:400], primitive.id))
        rate = IN_PROFILE_RATE if primitive.id in active else BASE_RATE
        vector[primitive.id] = draw.random() < rate * scale
    return vector


def make_responder(question_texts: set[str] | None = None):
    """Build a responder closure for ``OfflineClient``."""
    question_prefixes = {text[:200] for text in (question_texts or set())}

    def responder(messages: Sequence[dict[str, Any]], schema_name: str) -> dict[str, Any]:
        # The document arrives wrapped in a fixed preamble; recover the raw text
        # so the simulated verdicts key on the document rather than the wrapper.
        raw = str(messages[1]["content"])
        text = raw.split("---", 1)[1].rsplit("---", 1)[0].strip() if "---" in raw else raw
        probe_blob = str(messages[-1]["content"])
        try:
            probes = json.loads(probe_blob[probe_blob.index("[") : probe_blob.rindex("]") + 1])
        except (ValueError, json.JSONDecodeError):
            probes = []

        vector = simulate_vector(text, text[:200] in question_prefixes)
        answers = []
        for probe in probes:
            primitive_id = QUESTION_TO_ID.get(probe.get("question", ""))
            present = bool(vector.get(primitive_id, False)) if primitive_id else False
            quote = ""
            if present and len(text) > 200:
                picker = random.Random(stable_seed(text[:400], primitive_id or "", "quote"))
                start = picker.randrange(0, max(1, len(text) - 130))
                quote = text[start : start + picker.randrange(45, 120)]
            answers.append({"key": probe.get("key", ""), "present": present, "quote": quote})
        return {"answers": answers}

    return responder
