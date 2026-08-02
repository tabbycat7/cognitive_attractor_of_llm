"""Report the OpenRouter key's limits, balance, and a model's serving endpoints.

Throughput that collapses partway through a long run is either the provider
queueing us or the account's own rate ceiling, and the two call for opposite
responses: the first is fixed by pinning a different provider, the second only by
lowering concurrency or adding credit. The key endpoint distinguishes them, and the
endpoint listing then shows which providers are available to route to instead.

    python -m structural_coding.tools_account_status
    python -m structural_coding.tools_account_status --model moonshotai/kimi-k2.5
"""

from __future__ import annotations

import argparse
import json
import os

import httpx

BASE = "https://openrouter.ai/api/v1"


def show_endpoints(client: httpx.Client, model: str) -> None:
    response = client.get(f"{BASE}/models/{model}/endpoints")
    print(f"--- GET /models/{model}/endpoints -> {response.status_code}")
    if response.status_code != 200:
        print(response.text[:600])
        return

    endpoints = (response.json().get("data") or {}).get("endpoints") or []
    header = (f"{'provider':<26} {'ctx':>8} {'in $/M':>8} {'out $/M':>8} "
              f"{'tok/s':>7} {'latency':>8} {'uptime':>7}")
    print(header)
    print("-" * len(header))
    for endpoint in endpoints:
        pricing = endpoint.get("pricing") or {}
        stats = endpoint.get("stats") or {}
        print(
            f"{str(endpoint.get('provider_name'))[:26]:<26} "
            f"{endpoint.get('context_length') or 0:>8} "
            f"{float(pricing.get('prompt') or 0) * 1e6:>8.3f} "
            f"{float(pricing.get('completion') or 0) * 1e6:>8.3f} "
            f"{stats.get('p50_throughput') or 0:>7.1f} "
            f"{stats.get('p50_latency') or 0:>8.0f} "
            f"{(endpoint.get('uptime_last_30m') or 0):>6.1f}%"
        )
    print(
        "\nA run that is being queued rather than rate-limited can be moved with "
        "provider\nrouting: sort by throughput, or name the providers to allow.\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", help="also list this model's serving endpoints")
    args = parser.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY") or ""
    if not key:
        from structural_coding.openrouter_client import load_env

        load_env()
        key = os.environ.get("OPENROUTER_API_KEY") or ""
    if not key:
        print("OPENROUTER_API_KEY is not set")
        return 1

    headers = {"Authorization": f"Bearer {key}"}
    with httpx.Client(timeout=30.0, headers=headers) as client:
        for path in ("/key", "/credits"):
            try:
                response = client.get(BASE + path)
            except httpx.HTTPError as exc:
                print(f"{path}: {type(exc).__name__}: {exc}")
                continue
            print(f"--- GET {path} -> {response.status_code}")
            try:
                print(json.dumps(response.json(), indent=2)[:1500])
            except ValueError:
                print(response.text[:600])
            print()
        if args.model:
            show_endpoints(client, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
