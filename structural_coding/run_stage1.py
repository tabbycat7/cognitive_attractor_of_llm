"""Stage 1: framework-agnostic structural extraction with quote grounding.

Runs over unconstrained Step-1 advice (and, as the base-rate control, over the
original questions). The extractor never sees a framework name, the model
identity, the category, or anything from Step 3.

One item is one unit of work: its bundles are issued back to back inside the
same worker, with the document as a stable message prefix, so provider-side
prompt caching can absorb the repeated text.

    python -m structural_coding.run_stage1 --offline --limit 40        # dry run
    python -m structural_coding.run_stage1 --limit 100 --tag pilot     # pilot
    python -m structural_coding.run_stage1 --tag main                  # full pass
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from structural_coding.common import (
    OUTPUT_DIR,
    JsonlAppender,
    code_fingerprint,
    completed_keys,
    read_jsonl,
    write_json,
)
from structural_coding.openrouter_client import (
    BudgetExceeded,
    CredentialsMissing,
    OfflineClient,
    OpenRouterClient,
)
from structural_coding.primitives import (
    DEFAULT_BUNDLES,
    PRIMITIVES,
    assert_no_leakage,
    bundles_for_item,
    provenance_manifest,
)
from structural_coding.quote_check import QuoteVerifier, summarise
from structural_coding.sample_items import ANALYSIS_CORPUS, DEV_CORPUS

STAGE1_DIR = OUTPUT_DIR / "stage1"
MAX_TEXT_CHARS = 20000

SYSTEM_PROMPT = (
    "You are a careful reader answering yes/no questions about the structure of a "
    "piece of writing. You answer only from what the text actually says. You do not "
    "infer what a thoughtful author would probably have meant, and you do not reward "
    "a text for being generally sensible. When in doubt, answer no."
)

TEXT_PREAMBLE = """Here is the text to examine. Read it once in full before answering anything.

---
{text}
---"""

# The literal word "JSON" has to appear here. Some providers (Groq, Novita)
# reject a json_object request whose messages never mention JSON, and OpenRouter
# downgrades json_schema to json_object when it routes to them.
PROBE_PREAMBLE = """Answer each question below about the text above, as JSON.

For every question:
- Answer true only if the text clearly does this. If it is arguable, borderline, or
  something the text merely gestures at, answer false. False is the safe answer.
- When you answer true, copy a verbatim span from the text that shows it. Copy it
  exactly, character for character, in the original language of the text. Do not
  translate it, paraphrase it, tidy it, or join separate sentences together.
- When you answer false, leave the quote empty.

Return a JSON object with one "answers" entry per question, each carrying the
question's key, your true/false verdict, and the quote.

Questions:
{probes}"""

ANSWERS_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "present": {"type": "boolean"},
                    "quote": {"type": "string"},
                },
                "required": ["key", "present", "quote"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}


REMINDER = """Your previous reply left out {n} of the {total} questions: {keys}.

Answer every question in the list, including the ones you judge false. A question you
omit is not recorded as false; it is recorded as unanswered and discarded. Return the
full "answers" array again as JSON, with one entry per question key."""

BUNDLE_ATTEMPTS = 3


def build_messages(text: str, probes: list[dict[str, str]]) -> list[dict[str, str]]:
    """Document first, probes last, so the expensive prefix stays cacheable."""
    probe_json = json.dumps(probes, ensure_ascii=False, indent=2)
    assert_no_leakage(probe_json)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TEXT_PREAMBLE.format(text=text)},
        {"role": "user", "content": PROBE_PREAMBLE.format(probes=probe_json)},
    ]


def ask_bundle(
    client: Any, text: str, bundle: Any
) -> tuple[dict[str, dict[str, Any]], str]:
    """Ask one bundle, re-asking while the reply fails to cover every probe key.

    A reply that omits keys is not the same as a reply that answers false, and the
    schema cannot express the difference: an empty ``answers`` array satisfies it.
    Accepting such a reply silently converts a model's evasion into missing data, so
    the omitted keys are named back to the model and asked again. Whatever is still
    missing after the last attempt is reported honestly rather than read as false.
    """
    messages = build_messages(text, bundle.probes)
    expected = set(bundle.key_to_primitive)
    answered: dict[str, dict[str, Any]] = {}
    served_by: str | None = None

    for attempt in range(BUNDLE_ATTEMPTS):
        payload = client.chat_json(
            messages,
            schema=ANSWERS_SCHEMA,
            schema_name="structural_answers",
            max_tokens=3000,
            require_keys=("answers",),
        )
        served_by = client.last_provider() or served_by
        for answer in payload.get("answers") or []:
            if isinstance(answer, dict) and str(answer.get("key")) in expected:
                answered.setdefault(str(answer["key"]), answer)

        outstanding = expected - set(answered)
        if not outstanding or attempt == BUNDLE_ATTEMPTS - 1:
            return answered, served_by or ""

        messages = messages + [
            {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)},
            {
                "role": "user",
                "content": REMINDER.format(
                    n=len(outstanding),
                    total=len(expected),
                    keys=", ".join(sorted(outstanding, key=lambda k: (len(k), k))),
                ),
            },
        ]

    return answered, served_by or ""


def build_provider_preference(args: argparse.Namespace) -> dict[str, Any]:
    """Translate the routing flags into OpenRouter's ``provider`` block.

    Left to itself OpenRouter orders providers by price and only fails over when one
    errors, never when one is merely slow. For a single call that is the right trade;
    for tens of thousands it pins the whole run behind the cheapest provider's queue,
    which is what turned a two-hour pass into a projected twenty-nine hour one. The
    price cap keeps the cure from costing more than the disease.
    """
    if args.route == "default":
        return {}
    preference: dict[str, Any] = {"sort": args.route, "allow_fallbacks": True}
    if args.max_completion_price is not None:
        preference["max_price"] = {"completion": args.max_completion_price}
    return preference


def process_item(
    client: Any,
    item: dict[str, Any],
    args: argparse.Namespace,
    stop: threading.Event | None = None,
) -> dict[str, Any]:
    text = item["text"]
    truncated = len(text) > MAX_TEXT_CHARS
    if truncated:
        text = text[:MAX_TEXT_CHARS]

    bundles = bundles_for_item(
        int(item["question_index"]), n_bundles=args.bundles, salt=args.salt
    )
    verifier = QuoteVerifier(text)

    raw_present: dict[str, bool] = {}
    quotes: dict[str, str] = {}
    quote_status: dict[str, str] = {}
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
        except BudgetExceeded:
            raise
        except Exception as exc:
            bundle_errors.append(f"bundle{bundle.index}: {type(exc).__name__}: {exc}")
            continue

        for key, primitive_id in bundle.key_to_primitive.items():
            answer = answered.get(key)
            if answer is None:
                bundle_errors.append(f"bundle{bundle.index}: missing answer for {key}")
                continue
            claimed = bool(answer.get("present"))
            raw_present[primitive_id] = claimed
            if not claimed:
                quote_status[primitive_id] = "not_claimed"
                continue
            quote = str(answer.get("quote") or "")
            verdict = verifier.check(quote)
            verdicts.append(verdict)
            quotes[primitive_id] = quote[:400]
            quote_status[primitive_id] = (
                "strict" if verdict.strict
                else "lenient" if verdict.lenient
                else "too_short" if verdict.too_short
                else "unverified"
            )

    # Quote grounding is what makes the claim admissible: an unverifiable
    # detection is discarded rather than trusted.
    primitives = {
        primitive_id: bool(claimed) and quote_status.get(primitive_id) in ("strict", "lenient")
        for primitive_id, claimed in raw_present.items()
    }
    missing = [p.id for p in PRIMITIVES if p.id not in raw_present]

    return {
        "item_id": item["item_id"],
        "kind": item["kind"],
        "model": item["model"],
        "category": item["category"],
        "question_index": item["question_index"],
        "lang": item.get("lang", "unknown"),
        "extractor_model": getattr(client, "model", "unknown"),
        "providers": sorted(set(providers)),
        "salt": args.salt,
        "n_bundles": len(bundles),
        "text_chars": len(item["text"]),
        "truncated": truncated,
        "primitives": primitives,
        "raw_present": raw_present,
        "quotes": quotes,
        "quote_status": quote_status,
        "verification": summarise(verdicts),
        "missing_primitives": missing,
        "bundle_errors": bundle_errors,
        "complete": not missing and not bundle_errors,
    }


def load_corpus(args: argparse.Namespace) -> list[dict[str, Any]]:
    path = Path(args.corpus) if args.corpus else (DEV_CORPUS if args.dev else ANALYSIS_CORPUS)
    if not path.exists():
        raise SystemExit(f"{path} not found; run `python -m structural_coding.sample_items` first")
    items = list(read_jsonl(path))
    if args.kind:
        items = [item for item in items if item["kind"] == args.kind]
    if args.models:
        wanted = set(args.models)
        items = [item for item in items if item["model"] in wanted]
    if args.categories:
        wanted = set(args.categories)
        items = [item for item in items if item["category"] in wanted]
    if args.limit:
        # Stride rather than truncate, so a pilot spans every model and category.
        stride = max(1, len(items) // args.limit)
        items = items[::stride][: args.limit]
    if args.shuffle:
        # The corpus is grouped by category, then model, with the question
        # baseline last. Submitted in that order, anything that varies over the
        # course of a run — a provider degrading, a cache going stale, a quota
        # tightening — lands on whole categories and whole models at once and is
        # indistinguishable from an effect. A seeded shuffle spreads such damage
        # evenly instead, so it shows up as noise in every stratum rather than as
        # a finding in one. Resume matches on item_id, so ordering is free to change.
        random.Random(args.shuffle_seed).shuffle(items)
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="main", help="names the output file")
    parser.add_argument("--corpus", default=None, help="override the corpus path")
    parser.add_argument("--dev", action="store_true", help="score the development split instead")
    parser.add_argument("--kind", choices=["response", "question"], default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--bundles", type=int, default=DEFAULT_BUNDLES)
    parser.add_argument(
        "--no-shuffle",
        dest="shuffle",
        action="store_false",
        help="submit in corpus order; only for reproducing an earlier ordered run, "
             "since it aligns run time with category and model",
    )
    parser.add_argument("--shuffle-seed", type=int, default=20260730)
    parser.add_argument("--salt", type=int, default=0, help="reshuffle bundles for the robustness re-run")
    parser.add_argument("--model", default=None, help="extractor model; defaults to STRUCT_EXTRACTOR_MODEL")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--budget-usd", type=float, default=None)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument(
        "--sanity-items",
        type=int,
        default=8,
        help="abort if this many items yield nothing usable, before paying for the rest",
    )
    parser.add_argument(
        "--max-zero-streak",
        type=int,
        default=40,
        help="abort after this many consecutive documents with no claimed structure; "
             "with a shuffled corpus such a run cannot plausibly be data",
    )
    parser.add_argument("--offline", action="store_true", help="deterministic simulator, no API calls")
    parser.add_argument(
        "--route",
        choices=["default", "throughput", "latency"],
        default="default",
        help="provider routing. OpenRouter's default orders by price and only fails "
             "over on error, never on slowness, so a long run at high concurrency "
             "queues behind the single cheapest provider",
    )
    parser.add_argument(
        "--max-completion-price",
        type=float,
        default=None,
        help="with --route, refuse providers charging more than this per million "
             "output tokens, so rerouting for speed cannot silently cost far more",
    )
    parser.add_argument(
        "--reasoning",
        choices=["default", "off"],
        default="off",
        help="'off' suppresses chain-of-thought; this task is a reading checklist "
             "and reasoning tokens cost time and money for no gain",
    )
    args = parser.parse_args(argv)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    items = load_corpus(args)
    output_path = STAGE1_DIR / f"features_{args.tag}.jsonl"
    done = completed_keys(output_path, ("item_id",))
    pending = [item for item in items if (item["item_id"],) not in done]

    print(f"corpus items: {len(items)}   already done: {len(done)}   to do: {len(pending)}")
    print(f"primitives: {len(PRIMITIVES)}   bundles per item: {args.bundles}   salt: {args.salt}")
    print(f"output: {output_path}")
    if not pending:
        return 0

    if args.offline:
        from structural_coding.offline_sim import make_responder

        question_texts = {item["text"] for item in items if item["kind"] == "question"}
        client: Any = OfflineClient(make_responder(question_texts))
    else:
        extra: dict[str, Any] = {}
        if args.reasoning == "off":
            extra["reasoning"] = {"enabled": False}
        preference = build_provider_preference(args)
        if preference:
            extra["provider"] = preference
        try:
            client = OpenRouterClient(
                model=args.model,
                budget_usd=args.budget_usd,
                max_retries=args.max_retries,
                extra_params=extra or None,
            )
        except CredentialsMissing as exc:
            raise SystemExit(f"\n{exc}")
    print(f"extractor: {client.model}")
    if args.route != "default":
        cap = (f", output capped at ${args.max_completion_price}/M"
               if args.max_completion_price is not None else "")
        print(f"routing: sort by {args.route}{cap}")
    print()

    lock = threading.Lock()
    stats: Counter = Counter()
    aborted = False
    abort_reason = ""
    zero_streak = 0
    clock_start = time.monotonic()
    # Ten progress ticks of history, so the reported rate reflects the last few
    # hundred items rather than the whole run.
    recent: deque[tuple[float, int]] = deque([(clock_start, 0)], maxlen=10)

    stop = threading.Event()
    with JsonlAppender(output_path) as out:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {
                pool.submit(process_item, client, item, args, stop): item for item in pending
            }
            def halt() -> None:
                """Stop for real: cancel what is queued and short-circuit what is running."""
                stop.set()
                for pending_future in futures:
                    pending_future.cancel()

            for finished, future in enumerate(as_completed(futures), 1):
                try:
                    record = future.result()
                except CancelledError:
                    continue
                except BudgetExceeded as exc:
                    print(f"\nbudget ceiling hit: {exc}")
                    aborted, abort_reason = True, f"budget: {exc}"
                    halt()
                    break
                except Exception as exc:
                    stats["failed_items"] += 1
                    print(f"  item failed: {type(exc).__name__}: {exc}")
                    continue

                with lock:
                    out.write(record)
                stats["items"] += 1
                stats["complete"] += int(record["complete"])
                stats["claimed"] += sum(record["raw_present"].values())
                stats["kept"] += sum(record["primitives"].values())
                stats["bundle_errors"] += len(record["bundle_errors"])

                # A model that cannot produce the declared shape fails on every
                # bundle identically. Catch it in the first handful of items
                # rather than after paying for the whole corpus.
                # A degraded provider can answer false to every probe of every
                # document while returning valid JSON, reporting no bundle errors
                # and marking each record complete. Nothing above catches it: the
                # records are well formed and a zero vector is a legal reading of a
                # document with no structure. Only the improbability of a long run
                # of them distinguishes the two, so that is what is checked.
                if sum(record["raw_present"].values()):
                    zero_streak = 0
                else:
                    zero_streak += 1
                if zero_streak >= args.max_zero_streak:
                    print(
                        f"\nAborting: {zero_streak} consecutive documents in which the "
                        f"extractor claimed no structure at all.\n"
                        f"  Before quote checking, so this is the model answering false "
                        f"to every probe,\n  not quotes failing verification. A run of "
                        f"this length is a service fault, not data.\n"
                        f"  providers on the last record: {record.get('providers')}\n"
                        f"  spend so far: ${client.usage.snapshot()['cost_usd']:.4f}\n"
                        f"  Re-run to resume; the affected records must be deleted first."
                    )
                    aborted = True
                    abort_reason = f"{zero_streak} consecutive all-false documents"
                    halt()
                    break

                if stats["items"] == args.sanity_items and stats["complete"] == 0:
                    print(
                        f"\nAborting: {args.sanity_items} items produced no usable answers.\n"
                        f"  bundle errors so far: {stats['bundle_errors']}\n"
                        f"  spend so far: ${client.usage.snapshot()['cost_usd']:.4f}\n"
                        f"  This extractor is not honouring the response schema. Inspect it with\n"
                        f"  python -m structural_coding.tools_probe_model --model {client.model}"
                    )
                    aborted = True
                    abort_reason = "extractor does not honour the response schema"
                    halt()
                    break
                if finished % 20 == 0 or finished == len(pending):
                    usage = client.usage.snapshot()
                    kept_rate = stats["kept"] / stats["claimed"] if stats["claimed"] else 0.0
                    # Throughput and throttling belong on the progress line: a run
                    # whose rate decays because one provider is queueing us looks
                    # identical to a healthy one if only totals are reported. The
                    # rate has to be windowed to say that, though — a cumulative
                    # average over thousands of fast early items hides a slowdown
                    # for long enough that the run looks fine while it is dying.
                    now = time.monotonic()
                    recent.append((now, finished))
                    window_t, window_n = recent[0]
                    span = (now - window_t) / 60.0
                    rate = (finished - window_n) / span if span > 0 else 0.0
                    overall = finished / ((now - clock_start) / 60.0 or 1e-9)
                    eta = (len(pending) - finished) / rate if rate > 0 else 0.0
                    print(
                        f"  {finished}/{len(pending)}  complete={stats['complete']}  "
                        f"claimed={stats['claimed']}  quote-kept={kept_rate:.1%}  "
                        f"spend=${usage['cost_usd']:.4f}  {rate:.1f}/min "
                        f"(avg {overall:.1f})  eta={eta / 60:.1f}h  "
                        f"throttled={usage['throttled']}",
                        flush=True,
                    )

    usage = client.usage.snapshot()
    per_item_cost = usage["cost_usd"] / stats["items"] if stats["items"] else 0.0
    summary = {
        "tag": args.tag,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "items_written": stats["items"],
        "items_complete": stats["complete"],
        "items_failed": stats["failed_items"],
        "bundle_errors": stats["bundle_errors"],
        "primitives_claimed": stats["claimed"],
        "primitives_kept_after_quote_check": stats["kept"],
        "quote_keep_rate": round(stats["kept"] / stats["claimed"], 4) if stats["claimed"] else 0.0,
        "extractor_model": client.model,
        "reasoning": args.reasoning,
        "concurrency": args.concurrency,
        "bundles_per_item": args.bundles,
        "salt": args.salt,
        "shuffled": args.shuffle,
        "shuffle_seed": args.shuffle_seed if args.shuffle else None,
        "usage": usage,
        "cost_per_item_usd": round(per_item_cost, 6),
        "projected_cost_full_8000_usd": round(per_item_cost * 8000, 2),
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_fingerprint": code_fingerprint(),
        "provenance": provenance_manifest(),
    }
    write_json(STAGE1_DIR / f"summary_{args.tag}.json", summary)

    print("\n" + json.dumps({k: v for k, v in summary.items() if k != "provenance"},
                            ensure_ascii=False, indent=2))
    return 1 if aborted else 0


if __name__ == "__main__":
    sys.exit(main())
