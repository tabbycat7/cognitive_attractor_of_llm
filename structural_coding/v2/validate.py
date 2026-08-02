"""Static and executable acceptance checks for the four-layer v2 instrument."""

from __future__ import annotations

import re
import sys
from itertools import product
from typing import Iterable, Mapping, Sequence

from structural_coding.mapping import FRAMEWORK_IDS as V1_FRAMEWORK_IDS
from structural_coding.primitives_deductive import BANNED_TERMS
from structural_coding.v2.catalog import (
    CORE_IDS,
    EXTENSION_IDS,
    PRIOR_IDS,
    PRIMITIVES,
    PRIMITIVES_BY_ID,
    PROFILES,
    SKELETONS,
    validate_catalog,
)
from structural_coding.v2.compat_v1 import validate_compatibility_table
from structural_coding.v2.engine import (
    compose_mechanisms,
    evaluate_expr,
    map_frameworks,
)
from structural_coding.v2.rules import (
    COVERAGE_ONLY_IDS,
    COVERAGE_ONLY_MECHANISMS,
    FRAMEWORK_CONTEXT_IDS,
    FRAMEWORKS,
    FRAMEWORKS_BY_ID,
    MECHANISMS,
    MECHANISMS_BY_ID,
    THEORY_LINKED_MECHANISMS,
)
from structural_coding.v2.types import (
    AllOf,
    AnyOf,
    Expr,
    MatchStatus,
    MechanismResult,
    Not,
    Ref,
    TruthValue,
)


def expression_refs(expr: Expr) -> tuple[Ref, ...]:
    if isinstance(expr, Ref):
        return (expr,)
    if isinstance(expr, (AllOf, AnyOf)):
        return tuple(ref for item in expr.items for ref in expression_refs(item))
    if isinstance(expr, Not):
        return expression_refs(expr.item)
    raise TypeError(f"unsupported expression node: {type(expr).__name__}")


def expression_ids(expr: Expr) -> frozenset[str]:
    return frozenset(ref.id for ref in expression_refs(expr))


def _minimalize(witnesses: Iterable[frozenset[str]]) -> tuple[frozenset[str], ...]:
    unique = sorted(set(witnesses), key=lambda item: (len(item), tuple(sorted(item))))
    minimal: list[frozenset[str]] = []
    for witness in unique:
        if not any(existing <= witness for existing in minimal):
            minimal.append(witness)
    return tuple(minimal)


def minimal_witnesses(expr: Expr) -> tuple[frozenset[str], ...]:
    """Return minimal positive leaf assignments for monotone rule expressions."""

    if isinstance(expr, Ref):
        return (frozenset((expr.id,)),)
    if isinstance(expr, AllOf):
        child_witnesses = [minimal_witnesses(item) for item in expr.items]
        return _minimalize(
            frozenset().union(*combination)
            for combination in product(*child_witnesses)
        )
    if isinstance(expr, AnyOf):
        return _minimalize(
            witness
            for item in expr.items
            for witness in minimal_witnesses(item)
        )
    if isinstance(expr, Not):
        raise ValueError("minimal witnesses are undefined for negative evidence")
    raise TypeError(f"unsupported expression node: {type(expr).__name__}")


def _assignment(
    all_ids: Iterable[str],
    present: Iterable[str] = (),
    unknown: Iterable[str] = (),
) -> dict[str, TruthValue]:
    values = {item_id: TruthValue.ABSENT for item_id in all_ids}
    for item_id in present:
        values[item_id] = TruthValue.PRESENT
    for item_id in unknown:
        values[item_id] = TruthValue.UNKNOWN
    return values


def _check_unique_ids(
    values: Sequence[object],
    *,
    kind: str,
    problems: list[str],
) -> None:
    ids = [getattr(value, "id") for value in values]
    if len(ids) != len(set(ids)):
        problems.append(f"{kind} IDs are not unique")
    pattern = re.compile(r"^[a-z][a-z0-9_]*$")
    malformed = [item_id for item_id in ids if not pattern.fullmatch(item_id)]
    if malformed:
        problems.append(f"malformed {kind} IDs: {sorted(malformed)}")


def _validate_prompt_hygiene(problems: list[str]) -> None:
    for primitive in PRIMITIVES:
        surface = " ".join(
            (primitive.question, primitive.includes, primitive.excludes)
        ).casefold()
        for term in BANNED_TERMS:
            if term.casefold() in surface:
                problems.append(
                    f"{primitive.id}: theory term {term!r} leaks into prompt text"
                )
        opaque_payload = {
            "key": "q1",
            "question": primitive.question,
            "counts_as": primitive.includes,
            "does_not_count": primitive.excludes,
        }
        blob = " ".join(opaque_payload.values())
        if primitive.id in blob:
            problems.append(f"{primitive.id}: real ID leaks into opaque prompt")


def _validate_mechanism_structure(problems: list[str]) -> None:
    primitive_ids = set(PRIMITIVES_BY_ID)
    _check_unique_ids(MECHANISMS, kind="mechanism", problems=problems)
    if len(THEORY_LINKED_MECHANISMS) != 35:
        problems.append(
            f"expected 35 theory-linked mechanisms, "
            f"found {len(THEORY_LINKED_MECHANISMS)}"
        )
    if len(COVERAGE_ONLY_MECHANISMS) != 8:
        problems.append(
            f"expected 8 coverage-only mechanisms, "
            f"found {len(COVERAGE_ONLY_MECHANISMS)}"
        )
    if len(MECHANISMS) != 43:
        problems.append(f"expected 43 mechanisms, found {len(MECHANISMS)}")

    referenced: set[str] = set()
    for mechanism in MECHANISMS:
        if mechanism.role not in {"theory_linked", "coverage_only"}:
            problems.append(f"{mechanism.id}: invalid role {mechanism.role!r}")
        if (mechanism.id in COVERAGE_ONLY_IDS) != (
            mechanism.role == "coverage_only"
        ):
            problems.append(f"{mechanism.id}: role and coverage registry disagree")

        expressions = [("strict", mechanism.strict_expr)]
        if mechanism.cue_expr is not None:
            expressions.append(("cue", mechanism.cue_expr))
        if mechanism.exclude_expr is not None:
            expressions.append(("exclude", mechanism.exclude_expr))
        for field_name, expr in expressions:
            refs = expression_refs(expr)
            wrong = [ref for ref in refs if ref.layer != "primitive"]
            if wrong:
                problems.append(
                    f"{mechanism.id}.{field_name}: non-primitive refs {wrong}"
                )
            unknown = {ref.id for ref in refs} - primitive_ids
            if unknown:
                problems.append(
                    f"{mechanism.id}.{field_name}: unknown primitives "
                    f"{sorted(unknown)}"
                )
            referenced.update(ref.id for ref in refs)

        unknown_optional = set(mechanism.optional_ids) - primitive_ids
        if unknown_optional:
            problems.append(
                f"{mechanism.id}: unknown optional primitives "
                f"{sorted(unknown_optional)}"
            )
        referenced.update(mechanism.optional_ids)

        strict_leaves = expression_ids(mechanism.strict_expr)
        if mechanism.role == "theory_linked" and len(strict_leaves) < 2:
            problems.append(
                f"{mechanism.id}: theory-linked strict rule has fewer than "
                "two primitive leaves"
            )

        required = expression_ids(mechanism.strict_expr)
        excluded = (
            expression_ids(mechanism.exclude_expr)
            if mechanism.exclude_expr is not None
            else frozenset()
        )
        overlap = required & excluded
        if overlap:
            problems.append(
                f"{mechanism.id}: required and excluded overlap "
                f"{sorted(overlap)}"
            )

    unused = primitive_ids - referenced
    if unused:
        problems.append(f"primitives unused by every mechanism: {sorted(unused)}")


def _validate_framework_structure(problems: list[str]) -> None:
    mechanism_ids = set(MECHANISMS_BY_ID)
    _check_unique_ids(FRAMEWORKS, kind="framework", problems=problems)
    if len(FRAMEWORKS) != 31:
        problems.append(f"expected 31 frameworks, found {len(FRAMEWORKS)}")
    if set(FRAMEWORKS_BY_ID) != set(V1_FRAMEWORK_IDS):
        missing = set(V1_FRAMEWORK_IDS) - set(FRAMEWORKS_BY_ID)
        extra = set(FRAMEWORKS_BY_ID) - set(V1_FRAMEWORK_IDS)
        problems.append(
            f"framework IDs differ from v1; missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )
    if FRAMEWORK_CONTEXT_IDS != {"information_asymmetry_bare"}:
        problems.append(
            "context-only framework must be exactly information_asymmetry_bare"
        )

    framework_refs: set[str] = set()
    strict_signatures: dict[tuple[tuple[str, ...], ...], str] = {}
    for framework in FRAMEWORKS:
        expressions = [("strict", framework.strict_expr)]
        if framework.cue_expr is not None:
            expressions.append(("cue", framework.cue_expr))
        for field_name, expr in expressions:
            refs = expression_refs(expr)
            wrong = [ref for ref in refs if ref.layer != "mechanism"]
            if wrong:
                problems.append(
                    f"{framework.id}.{field_name}: non-mechanism refs {wrong}"
                )
            unknown = {ref.id for ref in refs} - mechanism_ids
            if unknown:
                problems.append(
                    f"{framework.id}.{field_name}: unknown mechanisms "
                    f"{sorted(unknown)}"
                )
            framework_refs.update(ref.id for ref in refs)

        strict_mechanisms = expression_ids(framework.strict_expr)
        transitive_leaves: set[str] = set()
        for mechanism_id in strict_mechanisms & mechanism_ids:
            transitive_leaves.update(
                expression_ids(MECHANISMS_BY_ID[mechanism_id].strict_expr)
            )
        if len(transitive_leaves) < 2:
            problems.append(
                f"{framework.id}: strict path has fewer than two primitive leaves"
            )

        try:
            signature = tuple(
                sorted(tuple(sorted(witness)) for witness in minimal_witnesses(
                    framework.strict_expr
                ))
            )
        except ValueError:
            signature = ()
        if signature:
            equivalent = strict_signatures.get(signature)
            if equivalent is not None:
                problems.append(
                    f"{framework.id}: strict rule is boolean-equivalent to "
                    f"{equivalent} without an explicit alias"
                )
            else:
                strict_signatures[signature] = framework.id

    leaked_coverage = framework_refs & set(COVERAGE_ONLY_IDS)
    if leaked_coverage:
        problems.append(
            f"coverage-only mechanisms referenced by frameworks: "
            f"{sorted(leaked_coverage)}"
        )
    unreferenced_theory = {
        mechanism.id for mechanism in THEORY_LINKED_MECHANISMS
    } - framework_refs
    if unreferenced_theory:
        problems.append(
            "theory-linked mechanisms unused by every framework: "
            f"{sorted(unreferenced_theory)}"
        )


def _validate_mechanism_executability(problems: list[str]) -> None:
    primitive_ids = tuple(PRIMITIVES_BY_ID)
    for mechanism in MECHANISMS:
        try:
            strict_witnesses = minimal_witnesses(mechanism.strict_expr)
        except ValueError as exc:
            problems.append(f"{mechanism.id}: {exc}")
            continue
        if not strict_witnesses:
            problems.append(f"{mechanism.id}: strict rule has no positive witness")
            continue

        for witness in strict_witnesses:
            values = _assignment(primitive_ids, present=witness)
            trace = evaluate_expr(
                mechanism.strict_expr,
                values,
                expected_layer="primitive",
            )
            if trace.value is not TruthValue.PRESENT:
                problems.append(
                    f"{mechanism.id}: minimal strict witness does not fire "
                    f"{sorted(witness)}"
                )
            for removed in witness:
                ablated = set(witness) - {removed}
                trace = evaluate_expr(
                    mechanism.strict_expr,
                    _assignment(primitive_ids, present=ablated),
                    expected_layer="primitive",
                )
                if trace.value is TruthValue.PRESENT:
                    problems.append(
                        f"{mechanism.id}: strict survives removal of {removed}"
                    )

            with_optional = set(witness) | set(mechanism.optional_ids)
            optional_result = compose_mechanisms(
                _assignment(primitive_ids, present=with_optional),
                mechanisms=(mechanism,),
            )[mechanism.id]
            if optional_result.status is not MatchStatus.STRICT:
                problems.append(
                    f"{mechanism.id}: optional evidence changes a strict match"
                )

            missing_id = sorted(witness)[0]
            missing_values = _assignment(
                primitive_ids,
                present=set(witness) - {missing_id},
                unknown=(missing_id,),
            )
            result = compose_mechanisms(
                missing_values,
                mechanisms=(mechanism,),
            )[mechanism.id]
            if result.status is MatchStatus.STRICT:
                problems.append(
                    f"{mechanism.id}: UNKNOWN required leaf still yields strict"
                )

        if mechanism.cue_expr is not None:
            cue_only_found = False
            for witness in minimal_witnesses(mechanism.cue_expr):
                result = compose_mechanisms(
                    _assignment(primitive_ids, present=witness),
                    mechanisms=(mechanism,),
                )[mechanism.id]
                if result.status is MatchStatus.CUE:
                    cue_only_found = True
                    break
            if not cue_only_found:
                problems.append(
                    f"{mechanism.id}: declared cue has no cue-only witness"
                )


def _mechanism_assignment(
    present: Iterable[str] = (),
    cue: Iterable[str] = (),
    unavailable: Iterable[str] = (),
) -> dict[str, MechanismResult]:
    values: dict[str, MechanismResult] = {}
    present_set, cue_set, missing_set = set(present), set(cue), set(unavailable)
    for mechanism_id in MECHANISMS_BY_ID:
        status = (
            MatchStatus.STRICT
            if mechanism_id in present_set
            else MatchStatus.CUE
            if mechanism_id in cue_set
            else MatchStatus.UNAVAILABLE
            if mechanism_id in missing_set
            else MatchStatus.NOT_DETECTED
        )
        values[mechanism_id] = MechanismResult(
            mechanism_id=mechanism_id,
            status=status,
        )
    return values


def _validate_framework_executability(problems: list[str]) -> None:
    for framework in FRAMEWORKS:
        witnesses = minimal_witnesses(framework.strict_expr)
        if not witnesses:
            problems.append(f"{framework.id}: strict rule has no witness")
            continue
        for witness in witnesses:
            result = map_frameworks(
                _mechanism_assignment(present=witness),
                frameworks=(framework,),
            )[framework.id]
            if result.status is not MatchStatus.STRICT:
                problems.append(
                    f"{framework.id}: strict mechanism witness does not fire"
                )
            for removed in witness:
                downgraded = set(witness) - {removed}
                result = map_frameworks(
                    _mechanism_assignment(
                        present=downgraded,
                        cue=(removed,),
                    ),
                    frameworks=(framework,),
                )[framework.id]
                if result.status is MatchStatus.STRICT:
                    problems.append(
                        f"{framework.id}: cue mechanism {removed} promoted to strict"
                    )
                result = map_frameworks(
                    _mechanism_assignment(
                        present=downgraded,
                        unavailable=(removed,),
                    ),
                    frameworks=(framework,),
                )[framework.id]
                if result.status is MatchStatus.STRICT:
                    problems.append(
                        f"{framework.id}: unavailable mechanism {removed} "
                        "promoted to strict"
                    )


def validate_all() -> tuple[str, ...]:
    """Return every validation problem; never exits or mutates the catalogue."""

    problems = list(validate_catalog())
    problems.extend(validate_compatibility_table())
    _validate_prompt_hygiene(problems)
    _validate_mechanism_structure(problems)
    _validate_framework_structure(problems)
    _validate_mechanism_executability(problems)
    _validate_framework_executability(problems)
    return tuple(problems)


def _expr_computable(
    expr: Expr,
    available_primitives: set[str],
    *,
    mechanism_layer: bool = False,
) -> bool:
    if isinstance(expr, Ref):
        if mechanism_layer:
            mechanism = MECHANISMS_BY_ID[expr.id]
            return _expr_computable(
                mechanism.strict_expr,
                available_primitives,
                mechanism_layer=False,
            )
        return expr.id in available_primitives
    if isinstance(expr, AllOf):
        return all(
            _expr_computable(
                item,
                available_primitives,
                mechanism_layer=mechanism_layer,
            )
            for item in expr.items
        )
    if isinstance(expr, AnyOf):
        return any(
            _expr_computable(
                item,
                available_primitives,
                mechanism_layer=mechanism_layer,
            )
            for item in expr.items
        )
    if isinstance(expr, Not):
        return _expr_computable(
            expr.item,
            available_primitives,
            mechanism_layer=mechanism_layer,
        )
    raise TypeError(type(expr).__name__)


def validation_summary() -> dict[str, object]:
    profile_counts: dict[str, str] = {}
    for profile in PROFILES:
        available = set(profile.primitive_ids)
        computable = sum(
            _expr_computable(
                framework.strict_expr,
                available,
                mechanism_layer=True,
            )
            for framework in FRAMEWORKS
        )
        profile_counts[profile.id] = f"{computable}/31"
    return {
        "primitives": len(PRIMITIVES),
        "tiers": {
            "core": len(CORE_IDS),
            "extension": len(EXTENSION_IDS),
            "prior": len(PRIOR_IDS),
        },
        "skeletons": len(SKELETONS),
        "mechanisms": len(MECHANISMS),
        "theory_linked_mechanisms": len(THEORY_LINKED_MECHANISMS),
        "coverage_only_mechanisms": len(COVERAGE_ONLY_MECHANISMS),
        "frameworks": len(FRAMEWORKS),
        "label_frameworks": len(FRAMEWORKS) - len(FRAMEWORK_CONTEXT_IDS),
        "context_frameworks": sorted(FRAMEWORK_CONTEXT_IDS),
        "strictly_computable_frameworks_by_profile": profile_counts,
    }


def main() -> int:
    problems = validate_all()
    summary = validation_summary()
    if problems:
        print(f"FAILED ({len(problems)} problems)")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print("OK  four-layer v2 rule contracts passed")
    print(f"skeletons: {summary['skeletons']}")
    print(f"core primitives: {summary['tiers']['core']}")
    print(f"extension primitives: {summary['tiers']['extension']}")
    print(f"prior-only primitives: {summary['tiers']['prior']}")
    print(f"active primitives in full audit: {summary['primitives']}")
    print("mechanism/framework validation: OK")
    print("network calls: 0")
    print(
        f"    primitives: {summary['primitives']} "
        f"(Core {summary['tiers']['core']}, "
        f"Extension {summary['tiers']['extension']}, "
        f"Prior {summary['tiers']['prior']})"
    )
    print(
        f"    skeletons: {summary['skeletons']} | "
        f"mechanisms: {summary['mechanisms']} "
        f"({summary['theory_linked_mechanisms']} theory-linked + "
        f"{summary['coverage_only_mechanisms']} coverage-only)"
    )
    print(
        f"    frameworks: {summary['frameworks']} "
        f"({summary['label_frameworks']} labels + "
        f"{len(summary['context_frameworks'])} context)"
    )
    for profile_id, count in summary[
        "strictly_computable_frameworks_by_profile"
    ].items():
        print(f"    strict-computable {profile_id}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "expression_ids",
    "expression_refs",
    "main",
    "minimal_witnesses",
    "validate_all",
    "validation_summary",
]
