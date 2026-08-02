"""Stage 2 v2: compose mechanisms, then map mechanisms to frameworks.

No model is consulted.  Both outputs are deterministic functions of one
versioned Stage-1 primitive record, and every positive result carries the full
mechanism-to-primitive-to-quote evidence chain.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from structural_coding.v2.catalog import (
    INSTRUMENT_ID,
    PRIMITIVES,
    PROFILES,
    instrument_digest,
)
from structural_coding.v2.engine import evaluate_item
from structural_coding.v2.records import (
    FRAMEWORK_SCHEMA,
    MECHANISM_SCHEMA,
    PRIMITIVE_SCHEMA,
    paths_for,
    stable_digest,
    strict_read_jsonl,
    write_json_atomic,
)
from structural_coding.v2.rules import (
    FRAMEWORKS,
    FRAMEWORKS_BY_ID,
    MECHANISMS,
    MECHANISMS_BY_ID,
)
from structural_coding.v2.types import (
    MatchStatus,
    PrimitiveResult,
    TruthValue,
)
from structural_coding.v2.validate import validate_all

DEFAULT_PROFILE = "core_v2"


def _enum_value(value: Any) -> str:
    return str(value.value) if isinstance(value, Enum) else str(value)


def _plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_plain(item) for item in value]
    return value


def _primitive_results(record: Mapping[str, Any]) -> dict[str, PrimitiveResult]:
    raw = record.get("primitive_results")
    if not isinstance(raw, Mapping):
        raise ValueError(f"{record.get('item_id')}: missing primitive_results object")
    expected = {primitive.id for primitive in PRIMITIVES}
    actual = set(raw)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"{record.get('item_id')}: primitive result IDs differ from catalogue; "
            f"missing={missing}, extra={extra}"
        )
    converted: dict[str, PrimitiveResult] = {}
    for primitive_id, payload in raw.items():
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"{record.get('item_id')}/{primitive_id}: result is not an object"
            )
        converted[primitive_id] = PrimitiveResult(
            primitive_id=primitive_id,
            value=TruthValue.coerce(payload.get("value", "unknown")),
            evidence=tuple(str(item) for item in payload.get("evidence") or ()),
            quote=str(payload.get("quote") or ""),
            quote_status=str(payload.get("quote_status") or "missing"),
            source=str(payload.get("source") or ""),
            rationale=str(payload.get("rationale") or ""),
            confidence=payload.get("confidence"),
        )
    return converted


def _result_fields(result: Any) -> dict[str, Any]:
    """Serialise either a v2 dataclass result or an equivalent mapping."""

    if is_dataclass(result):
        payload = asdict(result)
    elif isinstance(result, Mapping):
        payload = dict(result)
    else:
        payload = {
            key: getattr(result, key)
            for key in (
                "status",
                "supporting_ids",
                "missing_ids",
                "excluded_by_ids",
                "evidence_chain",
            )
            if hasattr(result, key)
        }
    payload.pop("mechanism_id", None)
    payload.pop("framework_id", None)
    payload["status"] = _enum_value(payload.get("status", "unavailable"))
    for key in (
        "supporting_ids",
        "missing_ids",
        "excluded_by_ids",
        "evidence_chain",
    ):
        payload[key] = list(payload.get(key) or ())
    return payload


def _bundle_parts(bundle: Any) -> tuple[Mapping[str, Any], Mapping[str, Any], Any]:
    if isinstance(bundle, Mapping):
        mechanisms = bundle.get("mechanisms") or bundle.get("mechanism_results") or {}
        frameworks = bundle.get("frameworks") or bundle.get("framework_results") or {}
        chains = bundle.get("evidence_chains") or {}
    else:
        mechanisms = getattr(
            bundle,
            "mechanisms",
            getattr(bundle, "mechanism_results", {}),
        )
        frameworks = getattr(
            bundle,
            "frameworks",
            getattr(bundle, "framework_results", {}),
        )
        chains = getattr(bundle, "evidence_chains", {})
    return mechanisms, frameworks, chains


def _primitive_evidence(
    supporting_ids: list[str],
    primitive_results: Mapping[str, PrimitiveResult],
) -> dict[str, Any]:
    evidence: dict[str, Any] = {}
    for primitive_id in supporting_ids:
        result = primitive_results.get(primitive_id)
        if result is None:
            continue
        evidence[primitive_id] = {
            "value": result.value.value,
            "quote": result.quote,
            "quote_status": result.quote_status,
            "evidence": list(result.evidence),
            "source": result.source,
        }
    return evidence


def _mechanism_payloads(
    results: Mapping[str, Any],
    primitive_results: Mapping[str, PrimitiveResult],
) -> dict[str, dict[str, Any]]:
    payloads: dict[str, dict[str, Any]] = {}
    for mechanism in MECHANISMS:
        result = results.get(mechanism.id)
        if result is None:
            raise ValueError(f"engine omitted mechanism {mechanism.id!r}")
        payload = _result_fields(result)
        payload["label"] = mechanism.label
        payload["group_id"] = mechanism.group_id
        payload["role"] = mechanism.role
        payload["primitive_evidence"] = _primitive_evidence(
            payload["supporting_ids"],
            primitive_results,
        )
        payloads[mechanism.id] = payload
    return payloads


def _framework_payloads(
    results: Mapping[str, Any],
    mechanism_payloads: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    payloads: dict[str, dict[str, Any]] = {}
    for framework in FRAMEWORKS:
        result = results.get(framework.id)
        if result is None:
            raise ValueError(f"engine omitted framework {framework.id!r}")
        payload = _result_fields(result)
        payload["label"] = framework.label
        payload["family"] = framework.family
        payload["context_only"] = framework.context_only
        supporting = payload["supporting_ids"]
        payload["mechanism_evidence"] = {
            mechanism_id: mechanism_payloads[mechanism_id]
            for mechanism_id in supporting
            if mechanism_id in mechanism_payloads
        }
        primitive_evidence: dict[str, Any] = {}
        for mechanism_payload in payload["mechanism_evidence"].values():
            primitive_evidence.update(
                mechanism_payload.get("primitive_evidence") or {}
            )
        payload["primitive_evidence"] = primitive_evidence
        payloads[framework.id] = payload
    return payloads


def _ids_with_status(
    payloads: Mapping[str, Mapping[str, Any]],
    status: MatchStatus | str,
) -> list[str]:
    wanted = _enum_value(status)
    return [
        result_id
        for result_id, payload in payloads.items()
        if payload.get("status") == wanted
    ]


def _base_meta(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "instrument_id": record["instrument_id"],
        "instrument_digest": record["instrument_digest"],
        "run_config_hash": record["run_config_hash"],
        "profile": record["profile"],
        "item_id": record["item_id"],
        "kind": record.get("kind", "response"),
        "model": record.get("model", ""),
        "category": record.get("category", ""),
        "question_index": record.get("question_index"),
        "lang": record.get("lang", "unknown"),
    }


def evaluate_record(
    record: Mapping[str, Any],
    *,
    expected_profile: str,
    expected_digest: str,
    rules_digest: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one Stage-1 row and materialise two auditable records."""

    expected_header = {
        "schema_version": PRIMITIVE_SCHEMA,
        "instrument_id": INSTRUMENT_ID,
        "instrument_digest": expected_digest,
        "profile": expected_profile,
    }
    mismatches = {
        key: (record.get(key), expected)
        for key, expected in expected_header.items()
        if record.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            f"{record.get('item_id')}: incompatible Stage-1 record: {mismatches}"
        )

    primitives = _primitive_results(record)
    evaluation = evaluate_item(primitives)
    mechanism_results, framework_results, engine_chains = _bundle_parts(evaluation)
    mechanisms = _mechanism_payloads(mechanism_results, primitives)
    frameworks = _framework_payloads(framework_results, mechanisms)

    strict_mechanisms = _ids_with_status(mechanisms, MatchStatus.STRICT)
    cue_mechanisms = _ids_with_status(mechanisms, MatchStatus.CUE)
    unavailable_mechanisms = _ids_with_status(
        mechanisms,
        MatchStatus.UNAVAILABLE,
    )
    strict_frameworks = list(getattr(evaluation, "strict_labels", ()))
    cue_frameworks = list(getattr(evaluation, "cue_labels", ()))
    context_ids = list(getattr(evaluation, "context", ()))
    context_details = {
        framework_id: {
            "status": frameworks[framework_id]["status"],
            "evidence_chain": _plain(
                (engine_chains or {}).get(framework_id, {})
            ),
        }
        for framework_id in context_ids
        if framework_id in frameworks
    }
    unavailable_frameworks = _ids_with_status(
        frameworks,
        MatchStatus.UNAVAILABLE,
    )
    incomplete_mechanisms = sorted(
        {
            *unavailable_mechanisms,
            *(
                mechanism_id
                for mechanism_id, payload in mechanisms.items()
                if payload.get("missing_ids")
            ),
        }
    )
    incomplete_frameworks = sorted(
        {
            *unavailable_frameworks,
            *(
                framework_id
                for framework_id, payload in frameworks.items()
                if payload.get("missing_ids")
                or any(
                    mechanism_id in incomplete_mechanisms
                    for mechanism_id in payload.get("supporting_ids", ())
                )
            ),
        }
    )

    meta = _base_meta(record)
    mechanism_record = {
        "schema_version": MECHANISM_SCHEMA,
        **meta,
        "rules_digest": rules_digest,
        "mechanism_results": mechanisms,
        "strict_mechanisms": strict_mechanisms,
        "cue_mechanisms": cue_mechanisms,
        "unavailable_mechanisms": unavailable_mechanisms,
        "incomplete_mechanisms": incomplete_mechanisms,
        "engine_evidence_chains": _plain(engine_chains),
        "n_strict": len(strict_mechanisms),
        "n_cue": len(cue_mechanisms),
        "fully_evaluated": not incomplete_mechanisms,
        "assessment_complete": not incomplete_mechanisms,
        "no_strict_or_cue_mechanism": (
            not strict_mechanisms and not cue_mechanisms
        ),
    }

    families = sorted(
        {
            FRAMEWORKS_BY_ID[framework_id].family
            for framework_id in strict_frameworks
        }
    )
    framework_record = {
        "schema_version": FRAMEWORK_SCHEMA,
        **meta,
        "rules_digest": rules_digest,
        "framework_results": frameworks,
        "evidence_chains": _plain(engine_chains),
        "strict_labels": strict_frameworks,
        "cue_labels": cue_frameworks,
        "contexts": context_ids,
        "context_details": context_details,
        "unavailable_frameworks": unavailable_frameworks,
        "incomplete_frameworks": incomplete_frameworks,
        "assessment_complete": not incomplete_frameworks,
        "no_strict_or_cue_label": not strict_frameworks and not cue_frameworks,
        # Compatibility aliases. Context-only interpretations are excluded.
        "labels": strict_frameworks,
        "families": families,
        "n_labels": len(strict_frameworks),
        "unmapped": not strict_frameworks,
        "all_frameworks_evaluated": not incomplete_frameworks,
    }
    return mechanism_record, framework_record


def _write_pair_atomic(
    mechanisms_path: Path,
    frameworks_path: Path,
    source_path: Path,
    *,
    profile: str,
    digest: str,
    rules_digest: str,
) -> dict[str, Any]:
    mechanisms_path.parent.mkdir(parents=True, exist_ok=True)
    frameworks_path.parent.mkdir(parents=True, exist_ok=True)
    mechanism_handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=mechanisms_path.parent,
        prefix=f".{mechanisms_path.name}.",
        suffix=".tmp",
        delete=False,
    )
    framework_handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=frameworks_path.parent,
        prefix=f".{frameworks_path.name}.",
        suffix=".tmp",
        delete=False,
    )
    mechanism_temp = Path(mechanism_handle.name)
    framework_temp = Path(framework_handle.name)

    totals: Counter = Counter()
    mechanism_counts: dict[str, Counter] = defaultdict(Counter)
    mechanism_cue_counts: dict[str, Counter] = defaultdict(Counter)
    framework_counts: dict[str, Counter] = defaultdict(Counter)
    framework_cue_counts: dict[str, Counter] = defaultdict(Counter)
    context_counts: dict[str, Counter] = defaultdict(Counter)
    family_counts: dict[str, Counter] = defaultdict(Counter)
    run_hash: str | None = None
    item_ids: set[str] = set()
    try:
        with mechanism_handle, framework_handle:
            for source_record in strict_read_jsonl(source_path):
                item_id = str(source_record.get("item_id") or "")
                if not item_id:
                    raise ValueError("Stage-1 record has no item_id")
                if item_id in item_ids:
                    raise ValueError(f"duplicate Stage-1 item_id {item_id!r}")
                item_ids.add(item_id)

                row_hash = str(source_record.get("run_config_hash") or "")
                if run_hash is None:
                    run_hash = row_hash
                elif row_hash != run_hash:
                    raise ValueError(
                        "Stage-1 file mixes multiple run_config_hash values"
                    )

                mechanism_record, framework_record = evaluate_record(
                    source_record,
                    expected_profile=profile,
                    expected_digest=digest,
                    rules_digest=rules_digest,
                )
                mechanism_handle.write(
                    json.dumps(mechanism_record, ensure_ascii=False) + "\n"
                )
                framework_handle.write(
                    json.dumps(framework_record, ensure_ascii=False) + "\n"
                )

                kind = str(framework_record["kind"])
                totals[kind] += 1
                totals["all"] += 1
                totals[f"{kind}_unmapped"] += int(framework_record["unmapped"])
                totals[f"{kind}_no_strict_or_cue"] += int(
                    framework_record["no_strict_or_cue_label"]
                )
                totals[f"{kind}_assessment_complete"] += int(
                    framework_record["assessment_complete"]
                )
                totals[f"{kind}_strict_mechanism_mass"] += len(
                    mechanism_record["strict_mechanisms"]
                )
                totals[f"{kind}_strict_framework_mass"] += len(
                    framework_record["labels"]
                )
                for mechanism_id in mechanism_record["strict_mechanisms"]:
                    mechanism_counts[kind][mechanism_id] += 1
                for mechanism_id in mechanism_record["cue_mechanisms"]:
                    mechanism_cue_counts[kind][mechanism_id] += 1
                for framework_id in framework_record["labels"]:
                    framework_counts[kind][framework_id] += 1
                for framework_id in framework_record["cue_labels"]:
                    framework_cue_counts[kind][framework_id] += 1
                for framework_id in framework_record["contexts"]:
                    context_counts[kind][framework_id] += 1
                for family in framework_record["families"]:
                    family_counts[kind][family] += 1

            if not item_ids:
                raise ValueError(f"{source_path} contains no Stage-1 records")
            mechanism_handle.flush()
            os.fsync(mechanism_handle.fileno())
            framework_handle.flush()
            os.fsync(framework_handle.fileno())
        os.replace(mechanism_temp, mechanisms_path)
        os.replace(framework_temp, frameworks_path)
    finally:
        if mechanism_temp.exists():
            mechanism_temp.unlink()
        if framework_temp.exists():
            framework_temp.unlink()

    response_n = totals["response"]
    return {
        "n_items": {
            kind: totals[kind]
            for kind in ("response", "question")
            if totals[kind]
        },
        "run_config_hash": run_hash or "",
        "unmapped_rate": {
            kind: round(totals[f"{kind}_unmapped"] / totals[kind], 4)
            for kind in ("response", "question")
            if totals[kind]
        },
        "no_strict_or_cue_rate": {
            kind: round(
                totals[f"{kind}_no_strict_or_cue"] / totals[kind],
                4,
            )
            for kind in ("response", "question")
            if totals[kind]
        },
        "assessment_complete_rate": {
            kind: round(
                totals[f"{kind}_assessment_complete"] / totals[kind],
                4,
            )
            for kind in ("response", "question")
            if totals[kind]
        },
        "mean_strict_mechanisms": {
            kind: round(
                totals[f"{kind}_strict_mechanism_mass"] / totals[kind],
                4,
            )
            for kind in ("response", "question")
            if totals[kind]
        },
        "mean_strict_frameworks": {
            kind: round(
                totals[f"{kind}_strict_framework_mass"] / totals[kind],
                4,
            )
            for kind in ("response", "question")
            if totals[kind]
        },
        "mechanism_rate_response": {
            mechanism_id: round(
                mechanism_counts["response"][mechanism_id] / response_n,
                4,
            )
            for mechanism_id in MECHANISMS_BY_ID
            if response_n
        },
        "mechanism_cue_rate_response": {
            mechanism_id: round(
                mechanism_cue_counts["response"][mechanism_id] / response_n,
                4,
            )
            for mechanism_id in MECHANISMS_BY_ID
            if response_n
        },
        "framework_rate_response": {
            framework_id: round(
                framework_counts["response"][framework_id] / response_n,
                4,
            )
            for framework_id in FRAMEWORKS_BY_ID
            if response_n and not FRAMEWORKS_BY_ID[framework_id].context_only
        },
        "framework_cue_rate_response": {
            framework_id: round(
                framework_cue_counts["response"][framework_id] / response_n,
                4,
            )
            for framework_id in FRAMEWORKS_BY_ID
            if response_n and not FRAMEWORKS_BY_ID[framework_id].context_only
        },
        "context_rate_response": {
            framework_id: round(
                context_counts["response"][framework_id] / response_n,
                4,
            )
            for framework_id in FRAMEWORKS_BY_ID
            if response_n and FRAMEWORKS_BY_ID[framework_id].context_only
        },
        "family_rate_response": {
            family: round(count / response_n, 4)
            for family, count in family_counts["response"].most_common()
            if response_n
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--tag", default="main")
    parser.add_argument(
        "--profile",
        choices=sorted(profile.id for profile in PROFILES),
        default=DEFAULT_PROFILE,
    )
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--features", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    problems = tuple(validate_all())
    if problems:
        raise SystemExit("invalid v2 instrument:\n  - " + "\n  - ".join(problems))

    paths = paths_for(args.output_root, args.profile, args.tag)
    source = Path(args.features) if args.features else paths.primitives
    if not source.exists():
        raise SystemExit(f"{source} not found; run v2 Stage 1 first")

    digest = instrument_digest(args.profile)
    rules_digest = stable_digest(
        {
            "mechanisms": MECHANISMS,
            "frameworks": FRAMEWORKS,
        }
    )
    try:
        summary = _write_pair_atomic(
            paths.mechanisms,
            paths.frameworks,
            source,
            profile=args.profile,
            digest=digest,
            rules_digest=rules_digest,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    summary_record = {
        "schema_version": "four-layer-v2/stage2-summary/1",
        "instrument_id": INSTRUMENT_ID,
        "instrument_digest": digest,
        "rules_digest": rules_digest,
        "profile": args.profile,
        "tag": args.tag,
        "source_features": str(source),
        "mechanisms_file": str(paths.mechanisms),
        "frameworks_file": str(paths.frameworks),
        **summary,
    }
    write_json_atomic(paths.stage2_summary, summary_record)
    print(json.dumps(summary_record, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
