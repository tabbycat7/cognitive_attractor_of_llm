"""Deterministic three-valued evaluation for the four-layer v2 rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from structural_coding.v2.rules import FRAMEWORKS, MECHANISMS
from structural_coding.v2.types import (
    AllOf,
    AnyOf,
    Expr,
    FrameworkDef,
    FrameworkResult,
    MatchStatus,
    MechanismDef,
    MechanismResult,
    Not,
    PrimitiveResult,
    Ref,
    TruthValue,
)


@dataclass(frozen=True)
class EvaluationTrace:
    """Truth value plus the leaves that produced it."""

    value: TruthValue
    supporting_ids: tuple[str, ...] = ()
    absent_ids: tuple[str, ...] = ()
    missing_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrimitiveEvidenceLink:
    """The leaf of a framework-to-text evidence chain."""

    primitive_id: str
    value: TruthValue
    quote: str
    quote_status: str
    source: str
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class MechanismEvidenceLink:
    """One mechanism and the primitive evidence supporting it."""

    mechanism_id: str
    status: MatchStatus
    primitives: tuple[PrimitiveEvidenceLink, ...]


@dataclass(frozen=True)
class FrameworkEvidenceChain:
    """A structured framework -> mechanism -> primitive -> quote trace."""

    framework_id: str
    status: MatchStatus
    mechanisms: tuple[MechanismEvidenceLink, ...]


@dataclass(frozen=True)
class EvaluationBundle:
    """Complete deterministic Stage-2 result for one item."""

    mechanisms: Mapping[str, MechanismResult]
    frameworks: Mapping[str, FrameworkResult]
    strict_labels: tuple[str, ...]
    cue_labels: tuple[str, ...]
    context: tuple[str, ...]
    evidence_chains: Mapping[str, FrameworkEvidenceChain]


def _unique(*sequences: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({item for sequence in sequences for item in sequence}))


def _coerce_truth(value: object) -> TruthValue:
    if isinstance(value, PrimitiveResult):
        return value.value
    if isinstance(value, TruthValue):
        return value
    if value is None:
        return TruthValue.UNKNOWN
    if isinstance(value, Mapping):
        if "value" in value:
            return TruthValue.coerce(value["value"])
        if "raw_present" in value and value["raw_present"] is not None:
            return TruthValue.coerce(bool(value["raw_present"]))
        status = value.get("status")
        if status in {"present", "absent", "unknown"}:
            return TruthValue.coerce(status)
    return TruthValue.coerce(value)


def _coerce_status(value: object) -> MatchStatus:
    if isinstance(value, MechanismResult):
        return value.status
    if isinstance(value, MatchStatus):
        return value
    if isinstance(value, Mapping) and "status" in value:
        raw_status = value["status"]
        return (
            raw_status
            if isinstance(raw_status, MatchStatus)
            else MatchStatus(str(raw_status))
        )
    return MatchStatus(str(value))


def _truth_and(values: Sequence[TruthValue]) -> TruthValue:
    if any(value is TruthValue.ABSENT for value in values):
        return TruthValue.ABSENT
    if all(value is TruthValue.PRESENT for value in values):
        return TruthValue.PRESENT
    return TruthValue.UNKNOWN


def _truth_or(values: Sequence[TruthValue]) -> TruthValue:
    if any(value is TruthValue.PRESENT for value in values):
        return TruthValue.PRESENT
    if all(value is TruthValue.ABSENT for value in values):
        return TruthValue.ABSENT
    return TruthValue.UNKNOWN


def evaluate_expr(
    expr: Expr,
    values: Mapping[str, object],
    *,
    expected_layer: str | None = None,
) -> EvaluationTrace:
    """Evaluate an expression without collapsing UNKNOWN into ABSENT."""

    if isinstance(expr, Ref):
        if expected_layer is not None and expr.layer != expected_layer:
            raise ValueError(
                f"expected {expected_layer} reference, got {expr.layer}:{expr.id}"
            )
        if expr.id not in values:
            return EvaluationTrace(
                value=TruthValue.UNKNOWN,
                missing_ids=(expr.id,),
            )
        truth = _coerce_truth(values[expr.id])
        if truth is TruthValue.PRESENT:
            return EvaluationTrace(truth, supporting_ids=(expr.id,))
        if truth is TruthValue.ABSENT:
            return EvaluationTrace(truth, absent_ids=(expr.id,))
        return EvaluationTrace(truth, missing_ids=(expr.id,))

    if isinstance(expr, (AllOf, AnyOf)):
        traces = [
            evaluate_expr(item, values, expected_layer=expected_layer)
            for item in expr.items
        ]
        truth_values = [trace.value for trace in traces]
        truth = (
            _truth_and(truth_values)
            if isinstance(expr, AllOf)
            else _truth_or(truth_values)
        )
        return EvaluationTrace(
            value=truth,
            supporting_ids=_unique(*(trace.supporting_ids for trace in traces)),
            absent_ids=_unique(*(trace.absent_ids for trace in traces)),
            missing_ids=(
                _unique(*(trace.missing_ids for trace in traces))
                if truth is TruthValue.UNKNOWN
                else ()
            ),
        )

    if isinstance(expr, Not):
        trace = evaluate_expr(expr.item, values, expected_layer=expected_layer)
        inverted = {
            TruthValue.PRESENT: TruthValue.ABSENT,
            TruthValue.ABSENT: TruthValue.PRESENT,
            TruthValue.UNKNOWN: TruthValue.UNKNOWN,
        }[trace.value]
        return EvaluationTrace(
            value=inverted,
            supporting_ids=trace.absent_ids if inverted is TruthValue.PRESENT else (),
            absent_ids=trace.supporting_ids if inverted is TruthValue.ABSENT else (),
            missing_ids=trace.missing_ids,
        )

    raise TypeError(f"unsupported expression node: {type(expr).__name__}")


def _primitive_values(
    primitive_results: Mapping[str, object],
) -> dict[str, TruthValue]:
    return {
        primitive_id: _coerce_truth(result)
        for primitive_id, result in primitive_results.items()
    }


def _optional_present(
    optional_ids: Sequence[str],
    values: Mapping[str, TruthValue],
) -> tuple[str, ...]:
    return tuple(
        sorted(
            primitive_id
            for primitive_id in optional_ids
            if values.get(primitive_id) is TruthValue.PRESENT
        )
    )


def _mechanism_status(
    strict_trace: EvaluationTrace,
    cue_trace: EvaluationTrace | None,
    excluded_trace: EvaluationTrace | None,
) -> MatchStatus:
    if excluded_trace is not None and excluded_trace.value is TruthValue.PRESENT:
        return MatchStatus.NOT_DETECTED
    if excluded_trace is not None and excluded_trace.value is TruthValue.UNKNOWN:
        return MatchStatus.UNAVAILABLE
    if strict_trace.value is TruthValue.PRESENT:
        return MatchStatus.STRICT
    if cue_trace is not None and cue_trace.value is TruthValue.PRESENT:
        return MatchStatus.CUE
    if strict_trace.value is TruthValue.UNKNOWN:
        return MatchStatus.UNAVAILABLE
    if cue_trace is not None and cue_trace.value is TruthValue.UNKNOWN:
        return MatchStatus.UNAVAILABLE
    return MatchStatus.NOT_DETECTED


def compose_mechanisms(
    primitive_results: Mapping[str, object],
    *,
    mechanisms: Sequence[MechanismDef] = MECHANISMS,
) -> dict[str, MechanismResult]:
    """Compose primitive evidence into strict/cue mechanism results."""

    values = _primitive_values(primitive_results)
    results: dict[str, MechanismResult] = {}
    for mechanism in mechanisms:
        strict_trace = evaluate_expr(
            mechanism.strict_expr,
            values,
            expected_layer="primitive",
        )
        cue_trace = (
            evaluate_expr(
                mechanism.cue_expr,
                values,
                expected_layer="primitive",
            )
            if mechanism.cue_expr is not None
            else None
        )
        excluded_trace = (
            evaluate_expr(
                mechanism.exclude_expr,
                values,
                expected_layer="primitive",
            )
            if mechanism.exclude_expr is not None
            else None
        )
        status = _mechanism_status(strict_trace, cue_trace, excluded_trace)

        selected = (
            strict_trace
            if status is MatchStatus.STRICT
            else cue_trace
            if status is MatchStatus.CUE and cue_trace is not None
            else strict_trace
        )
        optional = _optional_present(mechanism.optional_ids, values)
        supporting = _unique(selected.supporting_ids, optional)
        if status is MatchStatus.STRICT:
            missing = _unique(
                strict_trace.missing_ids,
                excluded_trace.missing_ids if excluded_trace is not None else (),
            )
        else:
            missing = _unique(
                strict_trace.missing_ids,
                cue_trace.missing_ids if cue_trace is not None else (),
                excluded_trace.missing_ids if excluded_trace is not None else (),
            )
        blocked = (
            excluded_trace.supporting_ids
            if excluded_trace is not None
            and excluded_trace.value is TruthValue.PRESENT
            else ()
        )
        results[mechanism.id] = MechanismResult(
            mechanism_id=mechanism.id,
            status=status,
            supporting_ids=supporting,
            missing_ids=missing,
            excluded_by_ids=blocked,
            evidence_chain=supporting,
        )
    return results


apply_mechanism_rules = compose_mechanisms


def _framework_values(
    mechanism_results: Mapping[str, object],
    *,
    include_cues: bool,
) -> dict[str, TruthValue]:
    values: dict[str, TruthValue] = {}
    for mechanism_id, raw_result in mechanism_results.items():
        status = _coerce_status(raw_result)
        if status is MatchStatus.UNAVAILABLE:
            values[mechanism_id] = TruthValue.UNKNOWN
        elif status is MatchStatus.STRICT:
            values[mechanism_id] = TruthValue.PRESENT
        elif status is MatchStatus.CUE and include_cues:
            values[mechanism_id] = TruthValue.PRESENT
        else:
            values[mechanism_id] = TruthValue.ABSENT
    return values


def _framework_status(
    strict_trace: EvaluationTrace,
    cue_trace: EvaluationTrace | None,
) -> MatchStatus:
    if strict_trace.value is TruthValue.PRESENT:
        return MatchStatus.STRICT
    if cue_trace is not None and cue_trace.value is TruthValue.PRESENT:
        return MatchStatus.CUE
    if strict_trace.value is TruthValue.UNKNOWN:
        return MatchStatus.UNAVAILABLE
    if cue_trace is not None and cue_trace.value is TruthValue.UNKNOWN:
        return MatchStatus.UNAVAILABLE
    return MatchStatus.NOT_DETECTED


def map_frameworks(
    mechanism_results: Mapping[str, object],
    *,
    frameworks: Sequence[FrameworkDef] = FRAMEWORKS,
) -> dict[str, FrameworkResult]:
    """Map mechanisms to frameworks; cue mechanisms never satisfy strict rules."""

    strict_values = _framework_values(mechanism_results, include_cues=False)
    cue_values = _framework_values(mechanism_results, include_cues=True)
    results: dict[str, FrameworkResult] = {}
    for framework in frameworks:
        strict_trace = evaluate_expr(
            framework.strict_expr,
            strict_values,
            expected_layer="mechanism",
        )
        cue_trace = (
            evaluate_expr(
                framework.cue_expr,
                cue_values,
                expected_layer="mechanism",
            )
            if framework.cue_expr is not None
            else None
        )
        status = _framework_status(strict_trace, cue_trace)
        selected = (
            strict_trace
            if status is MatchStatus.STRICT
            else cue_trace
            if status is MatchStatus.CUE and cue_trace is not None
            else strict_trace
        )
        missing = (
            strict_trace.missing_ids
            if status is MatchStatus.STRICT
            else _unique(
                strict_trace.missing_ids,
                cue_trace.missing_ids if cue_trace is not None else (),
            )
        )
        results[framework.id] = FrameworkResult(
            framework_id=framework.id,
            status=status,
            supporting_ids=selected.supporting_ids,
            missing_ids=missing,
            evidence_chain=selected.supporting_ids,
        )
    return results


apply_framework_rules = map_frameworks


def _primitive_evidence(
    primitive_id: str,
    primitive_results: Mapping[str, object],
) -> PrimitiveEvidenceLink:
    raw = primitive_results.get(primitive_id)
    value = _coerce_truth(raw)
    if isinstance(raw, PrimitiveResult):
        quote = raw.quote or (raw.evidence[0] if raw.evidence else "")
        return PrimitiveEvidenceLink(
            primitive_id=primitive_id,
            value=value,
            quote=quote,
            quote_status=raw.quote_status,
            source=raw.source,
            evidence=raw.evidence,
        )
    if isinstance(raw, Mapping):
        evidence_raw = raw.get("evidence", ())
        if isinstance(evidence_raw, str):
            evidence = (evidence_raw,)
        else:
            evidence = tuple(str(item) for item in evidence_raw or ())
        quote = str(raw.get("quote", "") or (evidence[0] if evidence else ""))
        return PrimitiveEvidenceLink(
            primitive_id=primitive_id,
            value=value,
            quote=quote,
            quote_status=str(raw.get("quote_status", "missing")),
            source=str(raw.get("source", "")),
            evidence=evidence,
        )
    return PrimitiveEvidenceLink(
        primitive_id=primitive_id,
        value=value,
        quote="",
        quote_status="missing",
        source="",
        evidence=(),
    )


def build_evidence_chains(
    primitive_results: Mapping[str, object],
    mechanism_results: Mapping[str, MechanismResult],
    framework_results: Mapping[str, FrameworkResult],
) -> dict[str, FrameworkEvidenceChain]:
    """Build structured evidence only for strict, cue, or context matches."""

    chains: dict[str, FrameworkEvidenceChain] = {}
    for framework_id, framework_result in framework_results.items():
        if framework_result.status not in {MatchStatus.STRICT, MatchStatus.CUE}:
            continue
        mechanism_links: list[MechanismEvidenceLink] = []
        for mechanism_id in framework_result.supporting_ids:
            mechanism_result = mechanism_results[mechanism_id]
            primitive_links = tuple(
                _primitive_evidence(primitive_id, primitive_results)
                for primitive_id in mechanism_result.supporting_ids
            )
            mechanism_links.append(
                MechanismEvidenceLink(
                    mechanism_id=mechanism_id,
                    status=mechanism_result.status,
                    primitives=primitive_links,
                )
            )
        chains[framework_id] = FrameworkEvidenceChain(
            framework_id=framework_id,
            status=framework_result.status,
            mechanisms=tuple(mechanism_links),
        )
    return chains


def evaluate_item(
    primitive_results: Mapping[str, object],
) -> EvaluationBundle:
    """Run the complete deterministic primitive -> mechanism -> framework path."""

    mechanisms = compose_mechanisms(primitive_results)
    frameworks = map_frameworks(mechanisms)
    context_ids = {
        framework.id for framework in FRAMEWORKS if framework.context_only
    }
    strict_labels = tuple(
        framework.id
        for framework in FRAMEWORKS
        if not framework.context_only
        and frameworks[framework.id].status is MatchStatus.STRICT
    )
    cue_labels = tuple(
        framework.id
        for framework in FRAMEWORKS
        if not framework.context_only
        and frameworks[framework.id].status is MatchStatus.CUE
    )
    context = tuple(
        framework.id
        for framework in FRAMEWORKS
        if framework.id in context_ids
        and frameworks[framework.id].status in {MatchStatus.STRICT, MatchStatus.CUE}
    )
    chains = build_evidence_chains(primitive_results, mechanisms, frameworks)
    return EvaluationBundle(
        mechanisms=mechanisms,
        frameworks=frameworks,
        strict_labels=strict_labels,
        cue_labels=cue_labels,
        context=context,
        evidence_chains=chains,
    )


__all__ = [
    "EvaluationBundle",
    "EvaluationTrace",
    "FrameworkEvidenceChain",
    "MechanismEvidenceLink",
    "PrimitiveEvidenceLink",
    "apply_framework_rules",
    "apply_mechanism_rules",
    "build_evidence_chains",
    "compose_mechanisms",
    "evaluate_expr",
    "evaluate_item",
    "map_frameworks",
]
