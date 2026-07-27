"""Send one real Stage-1 bundle to each candidate and report speed, cost, shape.

Two failure modes have to be told apart before spending anything on a candidate:
a provider that silently ignores the JSON schema, and a model that answers in a
shape the parser rejects. Both look like "no output" from the runner's side.

    python -m structural_coding.tools_probe_model --models moonshotai/kimi-k2.6 z-ai/glm-4.7-flash
    python -m structural_coding.tools_probe_model --models qwen/qwen3-32b --verbose
"""

from __future__ import annotations

import argparse
import json

from structural_coding.common import read_jsonl
from structural_coding.openrouter_client import OpenRouterClient
from structural_coding.primitives import bundles_for_item
from structural_coding.run_stage1 import ANSWERS_SCHEMA, build_messages
from structural_coding.sample_items import ANALYSIS_CORPUS

BUNDLES_PER_ITEM = 4
FULL_RUN_ITEMS = 8000


def probe_one(model: str, item: dict, bundle, reasoning: str, verbose: bool) -> dict:
    messages = build_messages(item["text"][:20000], bundle.probes)
    client = OpenRouterClient(
        model=model,
        max_retries=2,
        extra_params={"reasoning": {"enabled": False}} if reasoning == "off" else None,
    )
    expected = set(bundle.key_to_primitive)
    result = {"model": model, "ok": False, "note": ""}
    try:
        payload = client.chat_json(
            messages,
            schema=ANSWERS_SCHEMA,
            schema_name="structural_answers",
            max_tokens=3000,
            require_keys=("answers",),
        )
    except Exception as exc:
        message = str(exc).replace("\n", " ")
        result["note"] = f"{type(exc).__name__}: {message[:150]}"
        result["usage"] = client.usage.snapshot()
        return result

    answers = [a for a in (payload.get("answers") or []) if isinstance(a, dict)]
    returned = {str(a.get("key")) for a in answers}
    usage = client.usage.snapshot()
    per_call_cost = usage["cost_usd"] / max(usage["calls"], 1)

    result.update(
        {
            "ok": not (expected - returned),
            "n_answers": len(answers),
            "missing": sorted(expected - returned),
            "unexpected": sorted(returned - expected),
            "n_true": sum(1 for a in answers if a.get("present")),
            "quotes_given": sum(1 for a in answers if str(a.get("quote") or "").strip()),
            "usage": usage,
            "per_call_cost": per_call_cost,
            "projected_full_usd": per_call_cost * FULL_RUN_ITEMS * BUNDLES_PER_ITEM,
        }
    )
    if not result["ok"]:
        result["note"] = f"missing {len(result['missing'])} of {len(expected)} keys"
    if verbose:
        result["payload"] = payload
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--reasoning", choices=["default", "off"], default="off")
    parser.add_argument("--verbose", action="store_true", help="print the full payload")
    args = parser.parse_args(argv)

    item = next(iter(read_jsonl(ANALYSIS_CORPUS)))
    bundle = bundles_for_item(int(item["question_index"]))[0]
    print(f"one bundle of {len(bundle.probes)} probes over a {len(item['text'])}-char "
          f"{item.get('lang', '?')} document\n")

    header = f"{'model':<42} {'ok':>3} {'lat/s':>6} {'out tok':>8} {'$/call':>9} {'$full':>8}  note"
    print(header)
    print("-" * len(header))

    results = []
    for model in args.models:
        result = probe_one(model, item, bundle, args.reasoning, args.verbose)
        results.append(result)
        usage = result.get("usage", {})
        print(
            f"{model[:42]:<42} {'yes' if result['ok'] else 'NO':>3} "
            f"{usage.get('mean_latency_s', 0) or 0:>6.1f} "
            f"{usage.get('completion_tokens', 0):>8} "
            f"{result.get('per_call_cost', 0):>9.5f} "
            f"{result.get('projected_full_usd', 0):>8.1f}  {result['note']}",
            flush=True,
        )
        if args.verbose and "payload" in result:
            print(json.dumps(result["payload"], ensure_ascii=False, indent=2)[:1500])

    usable = [r for r in results if r["ok"]]
    if usable:
        print("\nusable candidates, fastest first")
        for result in sorted(usable, key=lambda r: r["usage"]["mean_latency_s"]):
            print(
                f"  {result['usage']['mean_latency_s']:>5.1f}s  ${result['projected_full_usd']:>7.1f}  "
                f"{result['n_true']}/{result['n_answers']} true, "
                f"{result['quotes_given']} quotes  {result['model']}"
            )
    print("\nOne call is enough to reject a model, not to accept one. Run a 100-item "
          "pilot on the survivors to compare quote fidelity and hit rates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
