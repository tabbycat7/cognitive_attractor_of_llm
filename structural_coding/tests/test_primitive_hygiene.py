"""Guards on the extractor-facing wording of the primitive set.

The single most damaging thing that could happen to this analysis is a
framework name leaking into the Stage-1 prompt. These checks run in CI-style
fashion via ``python -m structural_coding.tests.test_primitive_hygiene``.
"""

from __future__ import annotations

import re
import sys

from structural_coding.primitives_deductive import BANNED_TERMS, DEDUCTIVE_PRIMITIVES
from structural_coding.primitive_types import SKELETON

_failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        _failures.append(message)


def test_no_framework_names_in_probe_text() -> None:
    for primitive in DEDUCTIVE_PRIMITIVES:
        surface = " ".join(
            [primitive.question, primitive.includes, primitive.excludes]
        ).lower()
        for term in BANNED_TERMS:
            check(
                term not in surface,
                f"{primitive.id}: banned term {term!r} appears in extractor-facing text",
            )


def test_probe_key_is_opaque() -> None:
    for index, primitive in enumerate(DEDUCTIVE_PRIMITIVES):
        probe = primitive.as_probe(f"q{index}")
        blob = " ".join(str(v) for v in probe.values())
        check(
            primitive.id not in blob,
            f"{primitive.id}: real primitive id leaks into the probe payload",
        )


def test_questions_are_interrogative() -> None:
    for primitive in DEDUCTIVE_PRIMITIVES:
        check(
            primitive.question.strip().endswith("?"),
            f"{primitive.id}: question does not read as a question",
        )
        check(
            len(primitive.question) < 400,
            f"{primitive.id}: question is too long to answer reliably",
        )


def test_ids_unique_and_wellformed() -> None:
    pattern = re.compile(r"^[a-z][a-z0-9_]*$")
    seen: set[str] = set()
    for primitive in DEDUCTIVE_PRIMITIVES:
        check(bool(pattern.match(primitive.id)), f"{primitive.id}: malformed id")
        check(primitive.id not in seen, f"{primitive.id}: duplicate id")
        seen.add(primitive.id)


def test_skeleton_coverage() -> None:
    covered = {p.skeleton for p in DEDUCTIVE_PRIMITIVES}
    missing = set(SKELETON) - covered
    check(not missing, f"skeleton dimensions with no primitives: {sorted(missing)}")


def test_prior_only_is_declared_and_small() -> None:
    prior_only = [p.id for p in DEDUCTIVE_PRIMITIVES if p.provenance == "prior_only"]
    check(
        len(prior_only) <= 6,
        f"too many prior-contaminated primitives to write off: {prior_only}",
    )
    deductive = DEDUCTIVE_PRIMITIVES.deductive_only()
    check(
        len(deductive) >= 40,
        f"deductive-only subset is too thin for a standalone recomputation: {len(deductive)}",
    )


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    if _failures:
        print(f"FAILED ({len(_failures)})")
        for failure in _failures:
            print(f"  - {failure}")
        return 1
    prior_only = [p.id for p in DEDUCTIVE_PRIMITIVES if p.provenance == "prior_only"]
    print(f"OK  {len(tests)} checks passed over {len(DEDUCTIVE_PRIMITIVES)} primitives")
    print(f"    deductive-only subset: {len(DEDUCTIVE_PRIMITIVES.deductive_only())}")
    print(f"    prior_only declared:   {prior_only}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
