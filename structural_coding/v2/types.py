"""Typed public contracts for the structural-coding v2 pipeline.

This module intentionally contains no catalogue or rule data.  Keeping the
contracts separate lets extraction, deterministic rule evaluation, validation,
and reporting import the same immutable definitions without circular imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple, Union


class TruthValue(str, Enum):
    """Three-valued answer to one extractor-facing primitive probe."""

    PRESENT = "present"
    ABSENT = "absent"
    UNKNOWN = "unknown"

    @classmethod
    def coerce(cls, value: object) -> "TruthValue":
        if isinstance(value, cls):
            return value
        if isinstance(value, bool):
            return cls.PRESENT if value else cls.ABSENT
        text = str(value).strip().lower()
        aliases = {
            "yes": cls.PRESENT,
            "no": cls.ABSENT,
            "true": cls.PRESENT,
            "false": cls.ABSENT,
            "uncertain": cls.UNKNOWN,
            "indeterminate": cls.UNKNOWN,
        }
        if text in aliases:
            return aliases[text]
        return cls(text)


class MatchStatus(str, Enum):
    """Strength/status propagated from mechanisms to frameworks."""

    STRICT = "strict"
    CUE = "cue"
    NOT_DETECTED = "not_detected"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class Ref:
    """Reference to an ID in the evaluator's current namespace."""

    layer: str
    id: str

    def __post_init__(self) -> None:
        if self.layer not in ("primitive", "mechanism"):
            raise ValueError("Ref.layer must be 'primitive' or 'mechanism'")
        if not self.id:
            raise ValueError("Ref.id must not be empty")


@dataclass(frozen=True)
class AllOf:
    """Logical conjunction."""

    items: Tuple["Expr", ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", tuple(self.items))
        if not self.items:
            raise ValueError("AllOf requires at least one item")


@dataclass(frozen=True)
class AnyOf:
    """Logical disjunction."""

    items: Tuple["Expr", ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", tuple(self.items))
        if not self.items:
            raise ValueError("AnyOf requires at least one item")


@dataclass(frozen=True)
class Not:
    """Logical negation."""

    item: "Expr"


Expr = Union[Ref, AllOf, AnyOf, Not]


@dataclass(frozen=True)
class PrimitiveDef:
    """One theory-neutral, quote-groundable yes/no probe."""

    id: str
    label: str
    question: str
    primary_skeleton: str
    group_id: str
    provenance: str
    tier: str
    introduced_in: str
    related_skeletons: Tuple[str, ...] = field(default_factory=tuple)
    legacy_aliases: Tuple[str, ...] = field(default_factory=tuple)
    includes: str = ""
    excludes: str = ""
    minimal_positive: str = ""
    near_miss_negative: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "related_skeletons", tuple(self.related_skeletons))
        object.__setattr__(self, "legacy_aliases", tuple(self.legacy_aliases))
        if not self.id or not self.label or not self.question:
            raise ValueError("PrimitiveDef requires non-empty id, label, and question")
        if not self.question.rstrip().endswith("?"):
            raise ValueError(f"{self.id}: question must end with '?'")


@dataclass(frozen=True)
class Group:
    id: str
    label: str
    description: str


@dataclass(frozen=True)
class Profile:
    """A frozen extraction instrument and its fixed bundling budget."""

    id: str
    label: str
    description: str
    primitive_ids: Tuple[str, ...]
    bundle_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "primitive_ids", tuple(self.primitive_ids))
        if self.bundle_count < 1:
            raise ValueError(f"{self.id}: bundle_count must be positive")

    @property
    def size(self) -> int:
        return len(self.primitive_ids)


@dataclass(frozen=True)
class MechanismDef:
    """Deterministic composition of primitive evidence."""

    id: str
    label: str
    description: str
    group_id: str
    strict_expr: Expr
    cue_expr: Optional[Expr] = None
    role: str = ""
    optional_ids: Tuple[str, ...] = field(default_factory=tuple)
    exclude_expr: Optional[Expr] = None
    introduced_in: str = "v2"
    required_profile: str = "core_v2"

    def __post_init__(self) -> None:
        object.__setattr__(self, "optional_ids", tuple(self.optional_ids))


@dataclass(frozen=True)
class FrameworkDef:
    """Named theoretical interpretation of one or more mechanisms."""

    id: str
    label: str
    family: str
    description: str
    strict_expr: Expr
    cue_expr: Optional[Expr] = None
    context_only: bool = False
    introduced_in: str = "v2"
    required_profile: str = "core_v2"


@dataclass(frozen=True)
class PrimitiveResult:
    primitive_id: str
    value: TruthValue
    evidence: Tuple[str, ...] = field(default_factory=tuple)
    quote: str = ""
    quote_status: str = "missing"
    source: str = ""
    rationale: str = ""
    confidence: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", TruthValue.coerce(self.value))
        object.__setattr__(self, "evidence", tuple(self.evidence))
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


@dataclass(frozen=True)
class MechanismResult:
    mechanism_id: str
    status: MatchStatus
    supporting_ids: Tuple[str, ...] = field(default_factory=tuple)
    missing_ids: Tuple[str, ...] = field(default_factory=tuple)
    excluded_by_ids: Tuple[str, ...] = field(default_factory=tuple)
    evidence_chain: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "supporting_ids", tuple(self.supporting_ids))
        object.__setattr__(self, "missing_ids", tuple(self.missing_ids))
        object.__setattr__(self, "excluded_by_ids", tuple(self.excluded_by_ids))
        object.__setattr__(self, "evidence_chain", tuple(self.evidence_chain))


@dataclass(frozen=True)
class FrameworkResult:
    framework_id: str
    status: MatchStatus
    supporting_ids: Tuple[str, ...] = field(default_factory=tuple)
    missing_ids: Tuple[str, ...] = field(default_factory=tuple)
    evidence_chain: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "supporting_ids", tuple(self.supporting_ids))
        object.__setattr__(self, "missing_ids", tuple(self.missing_ids))
        object.__setattr__(self, "evidence_chain", tuple(self.evidence_chain))


__all__ = [
    "AllOf",
    "AnyOf",
    "Expr",
    "FrameworkDef",
    "FrameworkResult",
    "Group",
    "MatchStatus",
    "MechanismDef",
    "MechanismResult",
    "Not",
    "PrimitiveDef",
    "PrimitiveResult",
    "Profile",
    "Ref",
    "TruthValue",
]
