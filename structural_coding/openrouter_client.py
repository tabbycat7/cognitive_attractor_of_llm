"""OpenRouter chat client with strict JSON-schema output and spend control.

The repository's original ``llm_api`` module is not checked in, so this package
carries its own client. Everything routes through OpenRouter.

Two OpenRouter specifics are load-bearing here:

* ``response_format={"type": "json_schema", ...}`` alone is only a hint. Unless
  ``provider.require_parameters`` is set, OpenRouter may route to an endpoint
  that ignores the schema entirely.
* Token counts and dollar ``cost`` come back on every response automatically;
  the old ``usage={"include": True}`` request field is deprecated.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

# Transport-level failures worth retrying rather than aborting the run.
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 520, 522, 524}


class BudgetExceeded(RuntimeError):
    """Raised when accumulated spend crosses the configured ceiling."""


class SchemaUnsupported(RuntimeError):
    """Raised when no reachable provider honours the requested JSON schema."""


class CredentialsMissing(RuntimeError):
    """Raised when the key or the model is not configured; callers exit cleanly."""


class SchemaViolation(RuntimeError):
    """Valid JSON in the wrong shape; the model cannot do the job as specified."""


class ProviderPolicyViolation(RuntimeError):
    """A response was served by a provider outside the request's allow-list."""


def _provider_slug(value: object) -> str:
    """Normalise OpenRouter's display name (for example ``OpenAI``) to a slug."""

    return re.sub(r"[^a-z0-9]+", "-", str(value or "").strip().lower()).strip("-")


def load_env(path: str | Path | None = None) -> None:
    """Load ``.env`` from the repo root without clobbering real env vars."""
    env_path = Path(path) if path else REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class Usage:
    """Running totals across every call made by one client instance."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    retries: int = 0
    failures: int = 0
    schema_violations: int = 0
    schema_downgrades: int = 0
    throttled: int = 0
    throttle_wait_s: float = 0.0
    providers: Counter = field(default_factory=Counter, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, usage: dict[str, Any] | None, elapsed_s: float = 0.0) -> None:
        with self._lock:
            self.calls += 1
            self.latency_s += elapsed_s
            if not usage:
                return
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
            prompt_details = usage.get("prompt_tokens_details") or {}
            self.cached_tokens += int(prompt_details.get("cached_tokens") or 0)
            completion_details = usage.get("completion_tokens_details") or {}
            self.reasoning_tokens += int(completion_details.get("reasoning_tokens") or 0)
            self.cost_usd += float(usage.get("cost") or 0.0)

    def note_retry(self) -> None:
        with self._lock:
            self.retries += 1

    def note_failure(self) -> None:
        with self._lock:
            self.failures += 1

    def note_schema_violation(self) -> None:
        with self._lock:
            self.schema_violations += 1

    def note_schema_downgrade(self) -> None:
        """The declared schema stopped being sent, so later replies are unconstrained."""
        with self._lock:
            self.schema_downgrades += 1

    def note_throttle(self, waited_s: float) -> None:
        """Record a 429 separately: it is queueing, not failure, and it is fixable."""
        with self._lock:
            self.throttled += 1
            self.throttle_wait_s += waited_s

    def note_provider(self, name: str | None) -> None:
        if name:
            with self._lock:
                self.providers[name] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "cached_tokens": self.cached_tokens,
                "cost_usd": round(self.cost_usd, 6),
                "retries": self.retries,
                "failures": self.failures,
                "schema_violations": self.schema_violations,
                "schema_downgrades": self.schema_downgrades,
                "throttled": self.throttled,
                "throttle_wait_s": round(self.throttle_wait_s, 1),
                "providers": dict(self.providers.most_common()),
                "mean_latency_s": round(self.latency_s / self.calls, 2) if self.calls else 0.0,
            }


def _extract_json_blob(text: str) -> str | None:
    """Best-effort recovery of a JSON object from a non-conforming reply."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return candidate[start : end + 1]


class OpenRouterClient:
    """Thread-safe OpenRouter chat client returning parsed JSON objects."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 180.0,
        max_retries: int = 5,
        budget_usd: float | None = None,
        app_url: str | None = None,
        app_title: str | None = None,
        require_parameters: bool = True,
        temperature: float | None = 0.0,
        strict_schema: bool = False,
        extra_params: dict[str, Any] | None = None,
    ) -> None:
        load_env()
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise CredentialsMissing(
                "OPENROUTER_API_KEY is not set.\n"
                "  1. Copy .env.example to .env\n"
                "  2. Fill in OPENROUTER_API_KEY and STRUCT_EXTRACTOR_MODEL\n"
                "To rehearse the pipeline without an API key, add --offline."
            )
        self.base_url = (base_url or os.getenv("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.getenv("STRUCT_EXTRACTOR_MODEL", "")
        if not self.model:
            raise CredentialsMissing(
                "No extractor model configured. Set STRUCT_EXTRACTOR_MODEL in .env or pass --model.\n"
                "Candidates: python -m structural_coding.openrouter_client --list-models"
            )
        self.max_retries = max_retries
        self.budget_usd = budget_usd
        self.require_parameters = require_parameters
        # `require_parameters` admits only endpoints declaring support for every
        # parameter in the request, so an unnecessary one is not ignored: it empties
        # the candidate list and OpenRouter answers 404. Newer reasoning models do
        # not declare `temperature` at all, which is why it has to be omittable
        # rather than merely set to zero.
        self.temperature = temperature
        self.strict_schema = strict_schema
        # Merged into every request. Used to switch off chain-of-thought: this
        # task is a reading checklist, and reasoning tokens on a thinking model
        # cost roughly 75% more output and several seconds per call for nothing.
        self.extra_params = dict(extra_params or {})
        provider_policy = self.extra_params.get("provider") or {}
        allowed = provider_policy.get("only") if isinstance(provider_policy, dict) else ()
        self._allowed_provider_slugs = frozenset(
            _provider_slug(provider) for provider in (allowed or ())
        )
        self.usage = Usage()
        # Routing for throughput spreads one run across several providers serving the
        # same weights under possibly different quantisation. Recording who answered
        # each call lets the analysis test for a provider effect instead of assuming
        # none, so the identity is kept per worker thread rather than only in totals.
        self._local = threading.local()

        headers = {"Authorization": f"Bearer {self.api_key}"}
        referer = app_url or os.getenv("OPENROUTER_APP_URL")
        title = app_title or os.getenv("OPENROUTER_APP_TITLE")
        if referer:
            headers["HTTP-Referer"] = referer
        if title:
            headers["X-Title"] = title
        headers["X-OpenRouter-Metadata"] = "enabled"
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout, connect=30.0),
        )
        # Providers that silently drop json_schema get demoted after first sighting.
        self._schema_ok = True
        self._schema_lock = threading.Lock()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OpenRouterClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _check_budget(self) -> None:
        if self.budget_usd is None:
            return
        if self.usage.cost_usd >= self.budget_usd:
            raise BudgetExceeded(
                f"spend ${self.usage.cost_usd:.4f} reached the ${self.budget_usd:.2f} ceiling"
            )

    def last_provider(self) -> str | None:
        """Who served this thread's most recent successful call."""
        return getattr(self._local, "provider", None)

    def _build_payload(
        self,
        messages: Sequence[dict[str, Any]],
        schema: dict[str, Any] | None,
        schema_name: str,
        temperature: float | None,
        max_tokens: int | None,
        use_schema: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
        }
        if temperature is not None:
            payload["temperature"] = temperature
        payload.update(self.extra_params)
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if schema is None:
            return payload
        if use_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            }
            if self.require_parameters:
                provider = dict(payload.get("provider") or {})
                provider["require_parameters"] = True
                payload["provider"] = provider
        else:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def chat_json(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        temperature: float | None = None,
        max_tokens: int | None = None,
        require_keys: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Send one chat completion and return the parsed JSON object.

        Falls back from strict ``json_schema`` to ``json_object`` to raw text
        salvage, so a provider that only partially supports structured output
        still yields usable rows instead of aborting the batch.

        ``require_keys`` is not optional in practice. Some models answer with
        syntactically valid JSON in entirely the wrong shape — a flat
        ``{"q1": "", "q2": ""}`` instead of the declared ``answers`` array —
        and ``provider.require_parameters`` does not stop them. Without this
        check such a model parses cleanly and yields nothing, silently, for the
        whole run.
        """
        self._check_budget()
        with self._schema_lock:
            use_schema = self._schema_ok and schema is not None
        effective_temperature = (
            self.temperature if temperature is None else temperature
        )

        last_error: Exception | None = None
        shape_failures = 0
        for attempt in range(self.max_retries):
            payload = self._build_payload(
                messages,
                schema,
                schema_name,
                effective_temperature,
                max_tokens,
                use_schema,
            )
            started = time.monotonic()
            try:
                response = self._client.post("/chat/completions", json=payload)
            except httpx.HTTPError as exc:
                last_error = exc
                self.usage.note_retry()
                self._sleep_backoff(attempt)
                continue
            elapsed = time.monotonic() - started

            if response.status_code in _RETRY_STATUS:
                last_error = RuntimeError(f"HTTP {response.status_code}: {response.text[:400]}")
                self.usage.note_retry()
                waited = self._sleep_backoff(attempt, response)
                if response.status_code == 429:
                    # Counted apart from other retries: sustained 429s mean the run
                    # is queued behind one provider and needs rerouting, which no
                    # amount of patience fixes but a provider preference does.
                    self.usage.note_throttle(waited or 0.0)
                continue

            if response.status_code == 404 and use_schema:
                # A 404 here means require_parameters admitted no endpoint, which says
                # nothing about which parameter was at fault. Reading it as "schemas
                # are unsupported" and retrying without one is how an unsupported
                # `temperature` became an unconstrained reply whose verdict key the
                # parser did not recognise, recorded as absent on every probe.
                if self.strict_schema:
                    self.usage.note_failure()
                    raise SchemaUnsupported(
                        "OpenRouter admitted no endpoint for this request while "
                        "provider.require_parameters was set, so the declared "
                        "json_schema was never applied. Compare the payload against "
                        f"the endpoint's supported_parameters before retrying.\n"
                        f"  model: {self.model}\n"
                        f"  temperature sent: {effective_temperature!r}\n"
                        f"  extra params: {sorted(self.extra_params)}\n"
                        f"  OpenRouter said: {response.text[:300]}"
                    )
                self.usage.note_schema_downgrade()
                with self._schema_lock:
                    self._schema_ok = False
                use_schema = False
                last_error = SchemaUnsupported(response.text[:400])
                continue

            if response.status_code >= 400:
                self.usage.note_failure()
                raise RuntimeError(
                    f"OpenRouter returned HTTP {response.status_code}: {response.text[:800]}"
                )

            body = response.json()
            self.usage.add(body.get("usage"), elapsed)
            provider = str(body.get("provider") or "").strip()
            self.usage.note_provider(provider)
            self._local.provider = provider
            if self._allowed_provider_slugs:
                served_slug = _provider_slug(provider)
                if not served_slug or served_slug not in self._allowed_provider_slugs:
                    self.usage.note_failure()
                    expected = ", ".join(sorted(self._allowed_provider_slugs))
                    actual = provider or "<missing>"
                    raise ProviderPolicyViolation(
                        f"OpenRouter served provider {actual!r}; request allows only "
                        f"{expected}"
                    )
            self._check_budget()

            if body.get("error"):
                last_error = RuntimeError(str(body["error"])[:400])
                self.usage.note_retry()
                self._sleep_backoff(attempt)
                continue

            choices = body.get("choices") or []
            content = (choices[0].get("message", {}).get("content") if choices else "") or ""
            parsed = self._parse(content)

            if parsed is not None:
                missing = [key for key in require_keys if key not in parsed]
                if not missing:
                    return parsed
                self.usage.note_schema_violation()
                shape_failures += 1
                last_error = SchemaViolation(
                    f"response omitted {missing}; returned keys "
                    f"{list(parsed)[:12]}"
                )
                if shape_failures >= 2:
                    # Wrong shape twice running is a property of the model, not
                    # a transient. Retrying three more times only spends money.
                    break
            else:
                last_error = ValueError(f"unparseable content: {content[:300]}")

            self.usage.note_retry()
            if use_schema and not self.strict_schema:
                # Schema was advertised but not honoured; drop to json_object.
                self.usage.note_schema_downgrade()
                with self._schema_lock:
                    self._schema_ok = False
                use_schema = False
            self._sleep_backoff(attempt)

        self.usage.note_failure()
        if isinstance(last_error, SchemaViolation):
            raise SchemaViolation(
                f"{self.model} never returned the declared shape after "
                f"{self.max_retries} attempts: {last_error}"
            )
        raise RuntimeError(f"exhausted {self.max_retries} attempts: {last_error}")

    @staticmethod
    def _parse(content: str) -> dict[str, Any] | None:
        try:
            value = json.loads(content)
        except json.JSONDecodeError:
            blob = _extract_json_blob(content)
            if blob is None:
                return None
            try:
                value = json.loads(blob)
            except json.JSONDecodeError:
                return None
        return value if isinstance(value, dict) else None

    def _sleep_backoff(self, attempt: int, response: httpx.Response | None = None) -> float:
        delay = min(2.0 ** attempt, 30.0) + random.uniform(0.0, 0.75)
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
        time.sleep(delay)
        return delay


class OfflineClient:
    """Deterministic stand-in used by ``--offline`` self-tests.

    Takes a responder callable so each script can exercise its own parsing,
    verification and aggregation paths without network access or spend. The
    signature has to track ``OpenRouterClient.chat_json`` exactly, including
    keywords it does not need: a stand-in that rejects an argument the real
    client accepts turns every offline bundle into a ``TypeError`` and reports
    it as the extractor ignoring the schema.
    """

    def __init__(self, responder: Callable[[Sequence[dict[str, Any]], str], dict[str, Any]]) -> None:
        self.model = "offline/deterministic"
        self.responder = responder
        self.usage = Usage()

    def last_provider(self) -> str | None:
        return "offline"

    def chat_json(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        require_keys: Sequence[str] = (),
    ) -> dict[str, Any]:
        self.usage.add({"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0})
        self.usage.note_provider("offline")
        payload = self.responder(messages, schema_name)
        missing = [key for key in require_keys if key not in payload]
        if missing:
            raise SchemaViolation(f"offline responder omitted {missing}")
        return payload

    def close(self) -> None:
        return None


def list_models(supported_parameters: str | None = "structured_outputs") -> list[dict[str, Any]]:
    """Query the OpenRouter catalogue, optionally filtered by capability."""
    load_env()
    url = f"{os.getenv('OPENROUTER_BASE_URL') or DEFAULT_BASE_URL}/models"
    params = {"supported_parameters": supported_parameters} if supported_parameters else None
    with httpx.Client(timeout=60.0) as client:
        response = client.get(url, params=params)
        response.raise_for_status()
        return response.json().get("data", [])


def _format_price(pricing: dict[str, Any], key: str) -> str:
    try:
        return f"{float(pricing.get(key, 0)) * 1_000_000:.3f}"
    except (TypeError, ValueError):
        return "?"


def main(argv: Iterable[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="OpenRouter helper")
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="list models advertising strict structured outputs, cheapest first",
    )
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument(
        "--all",
        action="store_true",
        help="do not filter by structured_outputs support",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.list_models:
        parser.print_help()
        return 0

    models = list_models(None if args.all else "structured_outputs")

    def prompt_price(model: dict[str, Any]) -> float:
        try:
            return float((model.get("pricing") or {}).get("prompt", 0) or 0)
        except (TypeError, ValueError):
            return float("inf")

    models.sort(key=prompt_price)
    print(f"{len(models)} models (price per 1M tokens, USD)")
    print(f"{'in':>9} {'out':>9}  {'ctx':>8}  id")
    for model in models[: args.limit]:
        pricing = model.get("pricing") or {}
        print(
            f"{_format_price(pricing, 'prompt'):>9} "
            f"{_format_price(pricing, 'completion'):>9}  "
            f"{str(model.get('context_length', '?')):>8}  {model.get('id')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
