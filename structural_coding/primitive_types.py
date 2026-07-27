"""Definition of a structural primitive and its provenance vocabulary.

Provenance is not decoration. The whole point of tagging each primitive with
where it came from is that the headline analysis can be recomputed on the
``deductive``-only subset. If the distribution survives dropping every
primitive that required prior knowledge of the attractor inventory, the
"you tuned the instrument to find what you wanted" objection has no purchase.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Where a primitive came from.
#   deductive  - falls out of the generic problem-representation skeleton alone
#   inductive  - surfaced by blind open coding on the held-out development split
#   both       - independently produced by each track
#   prior_only - would not have been asked without knowing the attractor list
PROVENANCE_VALUES = ("deductive", "inductive", "both", "prior_only")

# The six skeleton dimensions. Any text that gives advice about a decision or
# an interaction has to say something about these, whatever vocabulary it uses.
SKELETON = {
    "agents": "who is involved and whether they have aims of their own",
    "information": "who knows what, and what could become known",
    "actions": "what can be done, and who can observe it",
    "outcomes": "what may follow, how likely, and how good or bad",
    "dynamics": "how the situation evolves over time",
    "constraints": "what limits the available choices",
}


@dataclass(frozen=True)
class Primitive:
    """One yes/no structural question asked of a text.

    ``question`` is what the extractor sees. It must be answerable by a reader
    with no exposure to decision theory, and must never name a framework.
    ``excludes`` exists because the dominant failure mode of an LLM coder is
    over-detection, not under-detection.
    """

    id: str
    group: str
    skeleton: str
    question: str
    includes: str = ""
    excludes: str = ""
    provenance: str = "deductive"

    def __post_init__(self) -> None:
        if self.skeleton not in SKELETON:
            raise ValueError(f"{self.id}: unknown skeleton dimension {self.skeleton!r}")
        if self.provenance not in PROVENANCE_VALUES:
            raise ValueError(f"{self.id}: unknown provenance {self.provenance!r}")

    def as_probe(self, key: str) -> dict[str, str]:
        """The form handed to the extractor.

        The caller supplies an opaque positional key. Real ids never reach the
        model: names like ``self_binding_commitment`` or ``path_dependence``
        would hint at the framework being tested even though the question text
        itself is clean.
        """
        probe = {"key": key, "question": self.question}
        if self.includes:
            probe["counts_as"] = self.includes
        if self.excludes:
            probe["does_not_count"] = self.excludes
        return probe


@dataclass
class PrimitiveSet:
    """An ordered, uniquely keyed collection of primitives."""

    primitives: list[Primitive] = field(default_factory=list)

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for primitive in self.primitives:
            if primitive.id in seen:
                raise ValueError(f"duplicate primitive id {primitive.id!r}")
            seen.add(primitive.id)

    def __len__(self) -> int:
        return len(self.primitives)

    def __iter__(self):
        return iter(self.primitives)

    @property
    def ids(self) -> list[str]:
        return [p.id for p in self.primitives]

    def by_id(self, primitive_id: str) -> Primitive:
        for primitive in self.primitives:
            if primitive.id == primitive_id:
                return primitive
        raise KeyError(primitive_id)

    def subset(self, provenances: tuple[str, ...]) -> "PrimitiveSet":
        return PrimitiveSet([p for p in self.primitives if p.provenance in provenances])

    def deductive_only(self) -> "PrimitiveSet":
        """The subset that could have been written before any experiment ran."""
        return self.subset(("deductive", "both"))
