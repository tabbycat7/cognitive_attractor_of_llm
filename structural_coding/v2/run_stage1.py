"""Stage 1 v2: extract profile-selected atomic primitives with quote grounding.

This is a parallel entry point.  It reuses the hardened transport/corpus helpers
from the current v1 runner, but it never reads or writes v1 feature artifacts.

Examples
--------
python -m structural_coding.v2.run_stage1 --offline --profile core_v2 --limit 24 --tag smoke
python -m structural_coding.v2.run_stage1 --offline --profile dev_full_audit_v2 --limit 24 --tag audit
python -m structural_coding.v2.run_stage1 --profile core_v2 --dev --limit 2 --budget-usd 1 --tag api_pilot
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from collections import Counter
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from structural_coding.common import BUNDLE_SEED
from structural_coding.openrouter_client import (
    BudgetExceeded,
    CredentialsMissing,
    OfflineClient,
    OpenRouterClient,
    ProviderPolicyViolation,
)
from structural_coding.quote_check import QuoteVerifier, summarise
from structural_coding.run_stage1 import (
    MAX_TEXT_CHARS,
    ask_bundle,
    load_corpus,
)
from structural_coding.v2.catalog import (
    EXPECTED_PROFILE_BUNDLES,
    EXPECTED_PROFILE_SIZES,
    INSTRUMENT_ID,
    PRIMITIVES,
    PROFILES,
    instrument_digest,
    instrument_manifest,
    profile_primitives,
    validate_catalog,
)
from structural_coding.v2.offline_sim import make_responder
from structural_coding.v2.progress import ProgressBar
from structural_coding.v2.records import (
    JsonlAppender,
    PRIMITIVE_SCHEMA,
    ResumeContract,
    completed_item_ids,
    paths_for,
    run_config_hash,
    stable_digest,
    strict_read_jsonl,
    write_json_atomic,
)

DEFAULT_PROFILE = "core_v2"
DEFAULT_EXTRACTOR_MODEL = "openai/gpt-5.6-terra"
REQUIRED_PROVIDER_SLUG = "openai"
# The extractor's endpoints do not declare `temperature`, and require_parameters
# admits no endpoint for a request carrying one it does not declare. Both of these
# belong in the run config hash: a run that sent a temperature reached the model
# without the declared schema, and its records are not comparable with one that did
# not, so resuming across the change has to be refused rather than allowed.
EXTRACTOR_TEMPERATURE: float | None = None
STRICT_SCHEMA = True
EXPECTED_PROFILE_SHAPES = {
    profile_id: (
        EXPECTED_PROFILE_SIZES[profile_id],
        EXPECTED_PROFILE_BUNDLES[profile_id],
    )
    for profile_id in EXPECTED_PROFILE_SIZES
}


@dataclass(frozen=True)
class V2Bundle:
    index: int
    key_to_primitive: dict[str, str]
    probes: list[dict[str, str]]


def _profiles_by_id() -> dict[str, Any]:
    if isinstance(PROFILES, Mapping):
        return dict(PROFILES)
    return {profile.id: profile for profile in PROFILES}


def get_profile(profile_id: str) -> Any:
    profiles = _profiles_by_id()
    try:
        profile = profiles[profile_id]
    except KeyError as exc:
        raise ValueError(
            f"unknown v2 profile {profile_id!r}; choose from {sorted(profiles)}"
        ) from exc
    expected = EXPECTED_PROFILE_SHAPES.get(profile_id)
    actual = (len(profile.primitive_ids), int(profile.bundle_count))
    if expected is None or actual != expected:
        raise ValueError(
            f"{profile_id}: catalogue shape {actual} does not match frozen "
            f"v2 contract {expected}"
        )
    return profile


def provider_policy(args: argparse.Namespace) -> dict[str, Any]:
    """Return a strict OpenAI-only OpenRouter routing policy.

    ``only`` is the actual allow-list. ``order`` documents the intended first
    endpoint, while disabling fallbacks prevents OpenRouter from widening the
    request if OpenAI is temporarily unavailable.
    """

    if args.route != "default":
        raise ValueError(
            "--route sorting is disabled for v2 because the extractor is pinned "
            "to the OpenAI provider"
        )
    policy: dict[str, Any] = {
        "only": [REQUIRED_PROVIDER_SLUG],
        "order": [REQUIRED_PROVIDER_SLUG],
        "allow_fallbacks": False,
    }
    if args.max_completion_price is not None:
        policy["max_price"] = {"completion": args.max_completion_price}
    return policy


def _probe(primitive: Any, key: str) -> dict[str, str]:
    """Extractor-facing probe with an opaque key and no primitive identifier."""

    probe = {"key": key, "question": primitive.question}
    if primitive.includes:
        probe["counts_as"] = primitive.includes
    if primitive.excludes:
        probe["does_not_count"] = primitive.excludes
    return probe


def bundles_for_item(
    question_index: int,
    profile_id: str,
    *,
    salt: int = 0,
) -> list[V2Bundle]:
    """Deal one profile into its frozen number of balanced, shuffled bundles."""

    profile = get_profile(profile_id)
    primitives = profile_primitives(profile_id)
    if tuple(primitive.id for primitive in primitives) != tuple(profile.primitive_ids):
        raise ValueError(f"{profile_id}: profile_primitives order differs from manifest")

    profile_salt = int(instrument_digest(profile_id)[:12], 16)
    rng = random.Random(
        BUNDLE_SEED * 1_000_003
        + int(question_index) * 31
        + int(salt) * 7_919
        + profile_salt
    )
    ids = list(profile.primitive_ids)
    rng.shuffle(ids)
    dealt: list[list[str]] = [[] for _ in range(profile.bundle_count)]
    for position, primitive_id in enumerate(ids):
        dealt[position % profile.bundle_count].append(primitive_id)

    primitive_by_id = {primitive.id: primitive for primitive in primitives}
    bundles: list[V2Bundle] = []
    for index, primitive_ids in enumerate(dealt):
        rng.shuffle(primitive_ids)
        key_to_primitive = {
            f"q{slot + 1}": primitive_id
            for slot, primitive_id in enumerate(primitive_ids)
        }
        bundles.append(
            V2Bundle(
                index=index,
                key_to_primitive=key_to_primitive,
                probes=[
                    _probe(primitive_by_id[primitive_id], key)
                    for key, primitive_id in key_to_primitive.items()
                ],
            )
        )
    return bundles


def _verdict(answer: Mapping[str, Any]) -> bool | None:
    """The reply's boolean verdict, or None when it does not carry one.

    Read with a default of false, a reply that omits the verdict key is recorded as
    a confident no. That is how an unconstrained reply, whose verdict arrived under
    a key of the model's own choosing, produced a full run of documents in which
    every probe was answered absent, every record was marked complete, and nothing
    reported a fault. The absence of an answer is unknown, which the three-valued
    engine already knows how to propagate; it is not a negative answer.
    """
    value = answer.get("present")
    return value if isinstance(value, bool) else None


def _primitive_result(
    *,
    primitive_id: str,
    status: str,
    raw_present: bool | None,
    quote: str = "",
    quote_status: str,
    source: str,
) -> dict[str, Any]:
    if status == "present":
        value = "present"
    elif status == "absent":
        value = "absent"
    else:
        value = "unknown"
    return {
        "primitive_id": primitive_id,
        "value": value,
        "status": status,
        "raw_present": raw_present,
        "quote": quote,
        "quote_status": quote_status,
        "source": source,
        "evidence": [quote] if status == "present" and quote else [],
    }


def _skeleton_summary(
    primitive_results: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    summary: dict[str, dict[str, Any]] = {}
    for primitive in PRIMITIVES:
        slot = summary.setdefault(
            primitive.primary_skeleton,
            {
                "present_ids": [],
                "selected_ids": [],
                "unknown_ids": [],
                "n_present": 0,
                "n_selected": 0,
                "n_unknown": 0,
            },
        )
        result = primitive_results[primitive.id]
        if result["status"] != "not_in_profile":
            slot["selected_ids"].append(primitive.id)
        if result["value"] == "present":
            slot["present_ids"].append(primitive.id)
        if result["value"] == "unknown":
            slot["unknown_ids"].append(primitive.id)
    for slot in summary.values():
        slot["n_present"] = len(slot["present_ids"])
        slot["n_selected"] = len(slot["selected_ids"])
        slot["n_unknown"] = len(slot["unknown_ids"])
    return summary


def process_item(
    client: Any,
    item: Mapping[str, Any],
    *,
    profile_id: str,
    salt: int,
    run_hash: str,
    digest: str,
    stop: threading.Event | None = None,
) -> dict[str, Any]:
    """Extract all selected probes and represent every unselected probe as unknown."""

    source_text = str(item["text"])
    truncated = len(source_text) > MAX_TEXT_CHARS
    text = source_text[:MAX_TEXT_CHARS] if truncated else source_text
    bundles = bundles_for_item(
        int(item["question_index"]),
        profile_id,
        salt=salt,
    )
    selected_ids = {
        primitive_id
        for bundle in bundles
        for primitive_id in bundle.key_to_primitive.values()
    }
    verifier = QuoteVerifier(text)
    results: dict[str, dict[str, Any]] = {
        primitive.id: _primitive_result(
            primitive_id=primitive.id,
            status="not_in_profile",
            raw_present=None,
            quote_status="not_in_profile",
            source="profile_exclusion",
        )
        for primitive in PRIMITIVES
    }
    verdicts = []
    bundle_errors: list[str] = []
    providers: list[str] = []

    for bundle in bundles:
        if stop is not None and stop.is_set():
            bundle_errors.append(f"bundle{bundle.index}: cancelled")
            continue
        try:
            answered, served_by = ask_bundle(client, text, bundle)
            if served_by:
                providers.append(served_by)
        except (BudgetExceeded, ProviderPolicyViolation):
            raise
        except Exception as exc:
            bundle_errors.append(
                f"bundle{bundle.index}: {type(exc).__name__}: {exc}"
            )
            answered = {}

        for key, primitive_id in bundle.key_to_primitive.items():
            answer = answered.get(key)
            if answer is None:
                results[primitive_id] = _primitive_result(
                    primitive_id=primitive_id,
                    status="missing",
                    raw_present=None,
                    quote_status="missing",
                    source="v2_extraction",
                )
                bundle_errors.append(
                    f"bundle{bundle.index}: missing answer for {key}"
                )
                continue

            claimed = _verdict(answer)
            if claimed is None:
                results[primitive_id] = _primitive_result(
                    primitive_id=primitive_id,
                    status="malformed",
                    raw_present=None,
                    quote_status="malformed",
                    source="v2_extraction",
                )
                bundle_errors.append(
                    f"bundle{bundle.index}: {key} carried no boolean verdict; "
                    f"keys were {sorted(answer)[:6]}"
                )
                continue

            if not claimed:
                results[primitive_id] = _primitive_result(
                    primitive_id=primitive_id,
                    status="absent",
                    raw_present=False,
                    quote_status="not_claimed",
                    source="v2_extraction",
                )
                continue

            quote = str(answer.get("quote") or "")[:400]
            verdict = verifier.check(quote)
            verdicts.append(verdict)
            quote_status = (
                "strict"
                if verdict.strict and not verdict.too_short
                else "lenient"
                if verdict.lenient and not verdict.too_short
                else "too_short"
                if verdict.too_short
                else "unverified"
            )
            status = "present" if verdict.accepted else "unverified"
            results[primitive_id] = _primitive_result(
                primitive_id=primitive_id,
                status=status,
                raw_present=True,
                quote=quote,
                quote_status=quote_status,
                source="v2_extraction",
            )

    selected_results = [results[primitive_id] for primitive_id in selected_ids]
    unknown_selected = [
        result["primitive_id"]
        for result in selected_results
        if result["value"] == "unknown"
    ]
    return {
        "schema_version": PRIMITIVE_SCHEMA,
        "instrument_id": INSTRUMENT_ID,
        "instrument_digest": digest,
        "run_config_hash": run_hash,
        "profile": profile_id,
        "item_id": item["item_id"],
        "kind": item["kind"],
        "model": item["model"],
        "category": item["category"],
        "question_index": item["question_index"],
        "lang": item.get("lang", "unknown"),
        "extractor_model": getattr(client, "model", "unknown"),
        "providers": sorted(set(providers)),
        "salt": salt,
        "n_bundles": len(bundles),
        "n_profile_primitives": len(selected_ids),
        "n_catalog_primitives": len(PRIMITIVES),
        "text_chars": len(source_text),
        "truncated": truncated,
        "primitive_results": results,
        "skeleton_summary": _skeleton_summary(results),
        "verification": summarise(verdicts),
        "unknown_selected_primitives": unknown_selected,
        "bundle_errors": bundle_errors,
        "complete": not bundle_errors,
        "fully_observed": not unknown_selected,
    }


def _cumulative_summary(path: Path) -> dict[str, Any]:
    stats: Counter = Counter()
    providers: Counter = Counter()
    quote_n = 0
    quote_present = 0
    for record in strict_read_jsonl(path):
        stats["items"] += 1
        stats["complete"] += int(bool(record.get("complete")))
        stats["fully_observed"] += int(bool(record.get("fully_observed")))
        stats["responses"] += int(record.get("kind") == "response")
        stats["questions"] += int(record.get("kind") == "question")
        providers.update(record.get("providers") or [])
        for result in (record.get("primitive_results") or {}).values():
            if result.get("status") == "not_in_profile":
                continue
            quote_n += int(result.get("raw_present") is True)
            quote_present += int(result.get("status") == "present")
    return {
        "items": stats["items"],
        "items_complete": stats["complete"],
        "items_fully_observed": stats["fully_observed"],
        "responses": stats["responses"],
        "questions": stats["questions"],
        "claimed_primitives": quote_n,
        "quote_grounded_primitives": quote_present,
        "quote_keep_rate": round(quote_present / quote_n, 4) if quote_n else 0.0,
        "providers_by_item": dict(providers.most_common()),
    }


def _build_parser() -> argparse.ArgumentParser:
    profiles = sorted(_profiles_by_id())
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--tag", default="main")
    parser.add_argument("--profile", choices=profiles, default=DEFAULT_PROFILE)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--corpus", default=None)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--kind", choices=["response", "question"], default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false")
    parser.add_argument("--shuffle-seed", type=int, default=20260730)
    parser.add_argument("--salt", type=int, default=0)
    parser.add_argument(
        "--model",
        choices=[DEFAULT_EXTRACTOR_MODEL],
        default=DEFAULT_EXTRACTOR_MODEL,
    )
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--budget-usd", type=float, default=None)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--max-zero-streak", type=int, default=40)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--route",
        choices=["default", "throughput", "latency"],
        default="default",
    )
    parser.add_argument("--max-completion-price", type=float, default=None)
    parser.add_argument(
        "--reasoning",
        choices=["default", "off"],
        default="off",
    )
    parser.add_argument(
        "--progress",
        choices=["auto", "plain", "off"],
        default="auto",
        help="progress bar on stderr. 'auto' redraws one line on a terminal and "
             "prints periodic whole lines when redirected; 'plain' always prints "
             "whole lines",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    catalog_problems = tuple(validate_catalog())
    if catalog_problems:
        raise SystemExit("invalid v2 catalogue:\n  - " + "\n  - ".join(catalog_problems))

    profile = get_profile(args.profile)
    manifest = instrument_manifest(args.profile)
    manifest_status = str(manifest.get("status", "draft")).lower()
    if not args.offline and manifest_status != "frozen":
        raise SystemExit(
            f"online extraction refused: {args.profile} manifest is "
            f"{manifest_status!r}, not 'frozen'"
        )
    if not args.offline and args.budget_usd is None:
        raise SystemExit(
            "online extraction requires an explicit --budget-usd ceiling"
        )

    digest = instrument_digest(args.profile)
    items = load_corpus(args)
    if args.offline:
        question_texts = {
            item["text"] for item in items if item["kind"] == "question"
        }
        client: Any = OfflineClient(
            make_responder(args.profile, question_texts)
        )
    else:
        extra: dict[str, Any] = {}
        if args.reasoning == "off":
            extra["reasoning"] = {"enabled": False}
        try:
            extra["provider"] = provider_policy(args)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        try:
            client = OpenRouterClient(
                model=args.model,
                budget_usd=args.budget_usd,
                max_retries=args.max_retries,
                temperature=EXTRACTOR_TEMPERATURE,
                # Without the schema the verdict key is the model's choice, so a run
                # that quietly continues unconstrained is not the measurement this
                # instrument claims to make. Fail instead.
                strict_schema=STRICT_SCHEMA,
                extra_params=extra or None,
            )
        except CredentialsMissing as exc:
            raise SystemExit(str(exc)) from exc

    run_settings = {
        "schema_version": PRIMITIVE_SCHEMA,
        "instrument_id": INSTRUMENT_ID,
        "instrument_digest": digest,
        "profile": args.profile,
        "profile_size": len(profile.primitive_ids),
        "bundle_count": profile.bundle_count,
        "bundle_seed": BUNDLE_SEED,
        "salt": args.salt,
        "max_text_chars": MAX_TEXT_CHARS,
        "extractor_model": client.model,
        "offline": args.offline,
        "reasoning": args.reasoning,
        "route": args.route,
        "provider_only": [] if args.offline else [REQUIRED_PROVIDER_SLUG],
        "provider_order": [] if args.offline else [REQUIRED_PROVIDER_SLUG],
        "allow_provider_fallbacks": False if not args.offline else None,
        "provider_require_parameters": True if not args.offline else None,
        "extractor_temperature": None if args.offline else EXTRACTOR_TEMPERATURE,
        "strict_schema": None if args.offline else STRICT_SCHEMA,
        "router_metadata_enabled": True if not args.offline else None,
        "max_completion_price": args.max_completion_price,
        "max_retries": args.max_retries,
        "corpus": args.corpus,
        "corpus_digest": stable_digest(
            [
                {
                    "item_id": item["item_id"],
                    "text_digest": stable_digest(str(item["text"])),
                }
                for item in items
            ]
        ),
        "dev": args.dev,
        "kind": args.kind,
        "models": sorted(args.models or []),
        "categories": sorted(args.categories or []),
        "limit": args.limit,
        "shuffle": args.shuffle,
        "shuffle_seed": args.shuffle_seed if args.shuffle else None,
        "prompt_contract": stable_digest(
            {
                "answer_shape": ["key", "present", "quote"],
                "quote_policy": "strict-or-lenient-nontrivial",
                "opaque_keys": True,
            }
        ),
    }
    run_hash = run_config_hash(run_settings)
    paths = paths_for(args.output_root, args.profile, args.tag)
    contract = ResumeContract(
        schema_version=PRIMITIVE_SCHEMA,
        instrument_id=INSTRUMENT_ID,
        instrument_digest=digest,
        run_config_hash=run_hash,
        profile=args.profile,
    )
    try:
        done = completed_item_ids(paths.primitives, contract)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    pending = [item for item in items if item["item_id"] not in done]

    print(
        f"v2 profile={args.profile} primitives={len(profile.primitive_ids)} "
        f"bundles={profile.bundle_count} items={len(items)} "
        f"done={len(done)} pending={len(pending)}"
    )
    if args.offline:
        print(f"extractor={client.model} provider=offline")
    else:
        print(
            f"extractor={client.model} "
            f"provider-only={REQUIRED_PROVIDER_SLUG} fallbacks=disabled"
        )
    print(f"output: {paths.primitives}")
    # The bar goes to stderr, which is unbuffered; this header goes to stdout, which
    # is block-buffered when redirected. Without flushing here the log would show the
    # run's settings only after the run that used them had finished.
    sys.stdout.flush()

    stop = threading.Event()
    invocation: Counter = Counter()
    zero_streak = 0
    aborted = False
    abort_reason = ""
    bar = ProgressBar(len(pending), label="stage1", mode=args.progress)
    with bar, JsonlAppender(paths.primitives) as output:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {
                pool.submit(
                    process_item,
                    client,
                    item,
                    profile_id=args.profile,
                    salt=args.salt,
                    run_hash=run_hash,
                    digest=digest,
                    stop=stop,
                ): item
                for item in pending
            }
            for future in as_completed(futures):
                try:
                    record = future.result()
                except CancelledError:
                    continue
                except BudgetExceeded as exc:
                    aborted = True
                    abort_reason = f"budget: {exc}"
                    stop.set()
                    for waiting in futures:
                        waiting.cancel()
                    break
                except ProviderPolicyViolation as exc:
                    aborted = True
                    abort_reason = f"provider policy: {exc}"
                    stop.set()
                    for waiting in futures:
                        waiting.cancel()
                    break
                except Exception as exc:
                    invocation["failed"] += 1
                    bar.write(
                        f"item {futures[future].get('item_id')} failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    continue

                output.write(record)
                invocation["written"] += 1
                invocation["complete"] += int(record["complete"])
                selected = [
                    result
                    for result in record["primitive_results"].values()
                    if result["status"] != "not_in_profile"
                ]
                claimed = sum(
                    1 for result in selected if result["raw_present"] is True
                )
                invocation["claimed"] += claimed
                if claimed:
                    zero_streak = 0
                else:
                    zero_streak += 1
                    invocation["empty"] += 1

                # The bar carries the three signals that have actually gone wrong on
                # this corpus, because a rate and a percentage alone cannot tell a
                # healthy run from one that is still producing records and nothing
                # else: how many claims per item, how many items claimed nothing at
                # all, and whether the provider has started queueing us.
                usage = client.usage.snapshot()
                bar.update(
                    invocation["written"],
                    {
                        "ok": f"{invocation['complete']}/{invocation['written']}",
                        "claims": f"{invocation['claimed'] / invocation['written']:.1f}",
                        "empty": f"{invocation['empty']}({zero_streak})",
                        "spend": f"${usage['cost_usd']:.2f}",
                        "thr": usage["throttled"],
                    },
                )

                if zero_streak >= args.max_zero_streak:
                    aborted = True
                    abort_reason = (
                        f"{zero_streak} consecutive profile-wide all-false items"
                    )
                    stop.set()
                    for waiting in futures:
                        waiting.cancel()
                    break

    cumulative = _cumulative_summary(paths.primitives)
    usage = client.usage.snapshot()
    summary = {
        "schema_version": PRIMITIVE_SCHEMA,
        "instrument_id": INSTRUMENT_ID,
        "instrument_digest": digest,
        "run_config_hash": run_hash,
        "profile": args.profile,
        "manifest_status": manifest_status,
        "tag": args.tag,
        "offline": args.offline,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "started_or_resumed_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "invocation": dict(invocation),
        "cumulative": cumulative,
        "usage": usage,
        "run_settings": run_settings,
        "manifest": manifest,
    }
    write_json_atomic(paths.stage1_summary, summary)
    print(json.dumps(cumulative, ensure_ascii=False, indent=2))
    if aborted:
        print(f"aborted: {abort_reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
