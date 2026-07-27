"""The primitive set actually used by Stage 1, plus seeded probe bundling.

Merges the deductive and inductive tracks, records where every primitive came
from, and deals the primitives into randomised bundles.

Why bundle at all: asking one model fifty-three yes/no questions in a single
call degrades every answer, and asking them grouped by theme invites a halo
effect where a run of related questions all get waved through. Dealing them
into shuffled bundles breaks up thematic runs and randomises position.

Why seed on ``question_index``: every model's answer to a given question then
receives an identical partition, so bundling can never explain a cross-model
difference.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from structural_coding.common import BUNDLE_SEED
from structural_coding.primitives_deductive import (
    BANNED_TERMS,
    DEDUCTIVE_PRIMITIVES,
    GROUP_LABELS,
)
from structural_coding.primitives_inductive import (
    CONFIRMS_DEDUCTIVE,
    INDUCTIVE_PRIMITIVES,
    TRACK_COMPLETE,
)
from structural_coding.primitive_types import Primitive, PrimitiveSet

DEFAULT_BUNDLES = 4


def _merge() -> PrimitiveSet:
    deductive_ids = set(DEDUCTIVE_PRIMITIVES.ids)
    unknown = CONFIRMS_DEDUCTIVE - deductive_ids
    if unknown:
        raise ValueError(f"CONFIRMS_DEDUCTIVE names unknown primitives: {sorted(unknown)}")

    merged: list[Primitive] = []
    for primitive in DEDUCTIVE_PRIMITIVES:
        if primitive.id in CONFIRMS_DEDUCTIVE and primitive.provenance == "deductive":
            # Independently rediscovered by blind open coding.
            primitive = Primitive(
                id=primitive.id,
                group=primitive.group,
                skeleton=primitive.skeleton,
                question=primitive.question,
                includes=primitive.includes,
                excludes=primitive.excludes,
                provenance="both",
            )
        merged.append(primitive)

    for primitive in INDUCTIVE_PRIMITIVES:
        if primitive.id in deductive_ids:
            raise ValueError(
                f"{primitive.id}: inductive primitive collides with a deductive id. "
                "If open coding rediscovered it, list the id in CONFIRMS_DEDUCTIVE instead."
            )
        merged.append(primitive)

    return PrimitiveSet(merged)


PRIMITIVES = _merge()
PRIMITIVE_IDS = PRIMITIVES.ids


def provenance_manifest() -> dict[str, Any]:
    """Everything the write-up needs to state about where the instrument came from."""
    counts: dict[str, int] = {}
    for primitive in PRIMITIVES:
        counts[primitive.provenance] = counts.get(primitive.provenance, 0) + 1
    deductive_only = PRIMITIVES.deductive_only()
    return {
        "n_primitives": len(PRIMITIVES),
        "by_provenance": counts,
        "deductive_only_subset": len(deductive_only),
        "deductive_only_ids": deductive_only.ids,
        "prior_only_ids": [p.id for p in PRIMITIVES if p.provenance == "prior_only"],
        "both_track_ids": sorted(CONFIRMS_DEDUCTIVE),
        "track_overlap": len(CONFIRMS_DEDUCTIVE),
        "inductive_track": "complete" if TRACK_COMPLETE else "pending",
        "groups": GROUP_LABELS,
    }


@dataclass(frozen=True)
class Bundle:
    """One extraction call's worth of probes for one text."""

    index: int
    key_to_primitive: dict[str, str]
    probes: list[dict[str, str]]

    @property
    def size(self) -> int:
        return len(self.probes)


def bundles_for_item(
    question_index: int,
    *,
    n_bundles: int = DEFAULT_BUNDLES,
    primitives: PrimitiveSet | None = None,
    seed: int = BUNDLE_SEED,
    salt: int = 0,
) -> list[Bundle]:
    """Deal the primitives into ``n_bundles`` shuffled bundles for one item.

    ``salt`` exists for the bundle-reshuffle robustness re-run: a non-zero salt
    produces a different partition of the same primitives, so disagreement
    between the two runs measures partition sensitivity directly.
    """
    primitive_set = primitives or PRIMITIVES
    rng = random.Random(seed * 1_000_003 + question_index * 31 + salt * 7_919)

    ids = list(primitive_set.ids)
    rng.shuffle(ids)

    dealt: list[list[str]] = [[] for _ in range(n_bundles)]
    for position, primitive_id in enumerate(ids):
        dealt[position % n_bundles].append(primitive_id)

    bundles: list[Bundle] = []
    for index, primitive_ids in enumerate(dealt):
        rng.shuffle(primitive_ids)
        key_to_primitive = {f"q{slot + 1}": pid for slot, pid in enumerate(primitive_ids)}
        probes = [
            primitive_set.by_id(pid).as_probe(key)
            for key, pid in key_to_primitive.items()
        ]
        bundles.append(Bundle(index=index, key_to_primitive=key_to_primitive, probes=probes))
    return bundles


def assert_no_leakage(text: str) -> None:
    """Fail loudly if a framework name is about to be sent to the extractor."""
    lowered = text.lower()
    hits = [term for term in BANNED_TERMS if term in lowered]
    if hits:
        raise AssertionError(f"framework terms would leak into the prompt: {hits}")


if __name__ == "__main__":
    import json

    manifest = provenance_manifest()
    print(json.dumps({k: v for k, v in manifest.items() if k != "deductive_only_ids"},
                     ensure_ascii=False, indent=2))
    example = bundles_for_item(718)
    print(f"\nbundling for question_index=718 -> {len(example)} bundles "
          f"of sizes {[b.size for b in example]}")
    print("bundle 0 probe keys:", list(example[0].key_to_primitive.items())[:4])
