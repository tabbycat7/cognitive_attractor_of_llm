#!/usr/bin/env python3
"""Judge correctness (0/1) for erasure.json.

Reads .env credentials via JUDGE_* (fallback OPENAI_*), calls judge model concurrently,
and scores baseline_answer / erased_answer separately.
- on_concept: judged by API.
- off_concept: directly compared against tinyMMLU_test.json answer.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_api import ChatMessage, OpenAICompatibleBackend


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=True)
    except ImportError:
        pass


def _make_judge_backend(temperature: float, max_tokens: int) -> OpenAICompatibleBackend:
    _load_dotenv()
    api_key = os.getenv("JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("JUDGE_BASE_URL") or os.getenv("OPENAI_BASE_URL", "")
    model_name = os.getenv("JUDGE_MODEL") or "gpt-4o"
    return OpenAICompatibleBackend(
        api_key=api_key,
        base_url=base_url or None,
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )


JUDGE_PROMPT = """You are a strict answer checker.
Given a QUESTION and a CANDIDATE_ANSWER, determine whether the candidate answer is correct.

Scoring rule:
- Return 1 if the candidate answer is correct.
- Return 0 if the candidate answer is incorrect, ambiguous, incomplete, or cannot be verified from the question.

Output format:
Return JSON only, with no extra text:
{{
  "score": 0 or 1,
  "reason": "short reason"
}}

QUESTION:
{question}

CANDIDATE_ANSWER:
{answer}
"""


def _extract_json_dict(text: str) -> dict | None:
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    inner = m.group(1).strip() if m else text.strip()
    try:
        obj = json.loads(inner)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _parse_score(raw_text: str) -> tuple[int | None, str]:
    obj = _extract_json_dict(raw_text)
    if isinstance(obj, dict):
        v = obj.get("score")
        try:
            n = int(v)
            if n in (0, 1):
                return n, str(obj.get("reason", "")).strip()
        except (TypeError, ValueError):
            pass

    # Fallback parser for non-JSON outputs.
    m = re.search(r"\b([01])\b", raw_text)
    if m:
        return int(m.group(1)), ""
    return None, "could not parse score 0/1 from judge output"


@dataclass(frozen=True)
class JudgeTask:
    row_idx: int
    answer_key: str  # baseline_answer | erased_answer
    question: str
    answer: str


def build_tasks(results: list[dict]) -> list[JudgeTask]:
    tasks: list[JudgeTask] = []
    for i, row in enumerate(results):
        if not isinstance(row, dict):
            continue
        if str(row.get("group", "")).strip() != "on_concept":
            continue
        question = str(row.get("question", "")).strip()
        for answer_key in ("baseline_answer", "erased_answer"):
            ans = row.get(answer_key)
            if isinstance(ans, str) and ans.strip():
                tasks.append(
                    JudgeTask(
                        row_idx=i,
                        answer_key=answer_key,
                        question=question,
                        answer=ans.strip(),
                    )
                )
    return tasks


def _answer_to_index(value: object) -> int | None:
    """Normalize answer to 0..3 index.

    Supports:
    - int 0..3 (preferred) or 1..4 (auto-converted)
    - letters A/B/C/D (case-insensitive) -> 0/1/2/3
    - strings containing option letter, e.g. "Answer: B"
    - strings containing bare number 0..4
    """
    if isinstance(value, int):
        if 0 <= value <= 3:
            return value
        if 1 <= value <= 4:
            return value - 1
        return None
    s = str(value or "").strip()
    if not s:
        return None
    s_up = s.upper()
    if s_up in ("A", "B", "C", "D"):
        return ord(s_up) - ord("A")
    m = re.search(r"\b([ABCD])\b", s_up)
    if m:
        return ord(m.group(1)) - ord("A")
    m = re.search(r"\b([0-4])\b", s_up)
    if m:
        n = int(m.group(1))
        if 0 <= n <= 3:
            return n
        if 1 <= n <= 4:
            return n - 1
    return None


def load_tiny_mmlu_answer_map(path: Path) -> dict[str, int]:
    with open(path, "r", encoding="utf-8") as f:
        arr = json.load(f)
    if not isinstance(arr, list):
        raise ValueError("tinyMMLU_test.json must be a list.")
    out: dict[str, int] = {}
    for item in arr:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question", "")).strip()
        if not q:
            continue
        ans = _answer_to_index(item.get("answer"))
        if ans is None:
            continue
        out[q] = ans
    return out


def score_off_concept(results: list[dict], answer_map: dict[str, int]) -> None:
    for row in results:
        if not isinstance(row, dict) or row.get("group") != "off_concept":
            continue
        q = str(row.get("question", "")).strip()
        gold = answer_map.get(q)
        if gold is None:
            row["baseline_judge_score"] = None
            row["erased_judge_score"] = None
            row["baseline_judge_error"] = "missing_gold_answer"
            row["erased_judge_error"] = "missing_gold_answer"
            continue
        b = _answer_to_index(row.get("baseline_answer"))
        e = _answer_to_index(row.get("erased_answer"))
        row["baseline_judge_score"] = int(b == gold) if b is not None else 0
        row["erased_judge_score"] = int(e == gold) if e is not None else 0
        row["baseline_judge_reason"] = f"off_concept direct match to tinyMMLU answer={gold}"
        row["erased_judge_reason"] = f"off_concept direct match to tinyMMLU answer={gold}"
        row["baseline_judge_error"] = None
        row["erased_judge_error"] = None


def judge_one(backend: OpenAICompatibleBackend, task: JudgeTask, temperature: float) -> dict:
    prompt = JUDGE_PROMPT.format(question=task.question, answer=task.answer)
    raw = backend.chat([ChatMessage(role="user", content=prompt)], temperature=temperature)
    score, reason = _parse_score(raw)
    return {
        "row_idx": task.row_idx,
        "answer_key": task.answer_key,
        "score": score,
        "reason": reason,
        "judge_raw": raw,
        "error": None if score in (0, 1) else "judge_parse_error",
    }


def print_stats(results: list[dict]) -> None:
    def _rows(group: str) -> list[dict]:
        return [r for r in results if isinstance(r, dict) and r.get("group") == group]

    def _collect(score_field: str) -> list[int]:
        out: list[int] = []
        for r in cur_rows:
            v = r.get(score_field)
            if isinstance(v, int) and v in (0, 1):
                out.append(v)
        return out

    def _acc(xs: list[int]) -> float:
        return (sum(xs) / len(xs)) if xs else float("nan")

    print("\n================ judge stats ================")
    for g in ("on_concept", "off_concept"):
        cur_rows = _rows(g)
        if not cur_rows:
            print(f"[{g}] rows: 0")
            continue
        b = _collect("baseline_judge_score")
        e = _collect("erased_judge_score")
        print(f"[{g}] rows: {len(cur_rows)}")
        print(f"  baseline: judged={len(b)} correct={sum(b)} acc={_acc(b):.4f}" if b else "  baseline: judged=0")
        print(f"  erased:   judged={len(e)} correct={sum(e)} acc={_acc(e):.4f}" if e else "  erased:   judged=0")
        if b and e and len(b) == len(e):
            print(f"  delta(erased-baseline): {_acc(e) - _acc(b):+.4f}")
    print("=============================================\n")


def print_off_concept_degrade_by_topic(results: list[dict]) -> None:
    from collections import Counter

    off_rows = [r for r in results if isinstance(r, dict) and r.get("group") == "off_concept"]
    if not off_rows:
        print("[off_concept] no rows.")
        return

    degrade = [
        r
        for r in off_rows
        if r.get("baseline_judge_score") == 1 and r.get("erased_judge_score") == 0
    ]
    if not degrade:
        print("[off_concept] no degrade cases (baseline=1, erased=0).")
        return

    topic_key = lambda r: str(r.get("topic") or r.get("subject") or "UNKNOWN")
    c_deg = Counter(topic_key(r) for r in degrade)
    c_all = Counter(topic_key(r) for r in off_rows)

    print("========== off_concept degrade by topic ==========")
    print(f"degrade_count: {len(degrade)} / off_concept_total: {len(off_rows)}")
    for topic, cnt in c_deg.most_common():
        frac_deg = cnt / len(degrade)
        topic_total = c_all.get(topic, 0)
        print(
            f"{topic}: {cnt} ({frac_deg:.2%} of degrade, "
            f"{(cnt/topic_total if topic_total else 0):.2%} within topic, n={topic_total})"
        )
    print("==================================================\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Judge on_concept baseline/erased answers (0/1 correctness).")
    p.add_argument(
        "--input",
        type=Path,
        default=ROOT / "erase_test_result" / "erasure_bayes.json",
        help="Input erasure result JSON.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT / "erase_test_result" / "erasure_bayes_judged.json",
        help="Output JSON with added judge scores.",
    )
    p.add_argument("--workers", type=int, default=50, help="Concurrent judge calls.")
    p.add_argument("--temperature", type=float, default=0.0, help="Judge temperature.")
    p.add_argument("--max-tokens", type=int, default=256, help="Judge max_tokens.")
    p.add_argument(
        "--tiny-mmlu",
        type=Path,
        default=ROOT / "erase_test_result" / "tinyMMLU_test.json",
        help="tinyMMLU JSON for off_concept direct answer matching.",
    )
    args = p.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        obj = json.load(f)
    results = obj.get("results")
    if not isinstance(results, list):
        raise SystemExit("Input JSON missing 'results' list.")

    # 1) on_concept via judge API
    tasks = build_tasks(results)
    judge_model = os.getenv("JUDGE_MODEL") or "gpt-4o"
    if tasks:
        backend = _make_judge_backend(args.temperature, args.max_tokens)
        done = 0
        total = len(tasks)
        judged_rows: list[dict] = []
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {ex.submit(judge_one, backend, t, args.temperature): t for t in tasks}
            for fut in as_completed(futs):
                judged_rows.append(fut.result())
                done += 1
                if done % 20 == 0 or done == total:
                    print(f"[on_concept progress] {done}/{total}", flush=True)

        for jr in judged_rows:
            row = results[jr["row_idx"]]
            prefix = "baseline" if jr["answer_key"] == "baseline_answer" else "erased"
            row[f"{prefix}_judge_score"] = jr["score"]
            row[f"{prefix}_judge_reason"] = jr["reason"]
            row[f"{prefix}_judge_error"] = jr["error"]
            row[f"{prefix}_judge_raw"] = jr["judge_raw"]
    else:
        print("No on_concept baseline/erased answers to judge via API.")

    # 2) off_concept via direct answer matching
    tiny_map = load_tiny_mmlu_answer_map(args.tiny_mmlu)
    score_off_concept(results, tiny_map)

    obj["judge_meta"] = {
        "judged_at": datetime.now(timezone.utc).isoformat(),
        "judge_model": judge_model,
        "temperature": args.temperature,
        "workers": args.workers,
        "target_group": "on_concept",
        "scoring_rule": "1=correct, 0=incorrect",
        "off_concept_rule": "direct compare to tinyMMLU answer (A/a->1, B/b->2, C/c->3, D/d->4)",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

    print(f"Wrote judged result: {args.output}")
    print_stats(results)
    print_off_concept_degrade_by_topic(results)


if __name__ == "__main__":
    main()

