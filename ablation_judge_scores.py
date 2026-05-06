#!/usr/bin/env python3
"""Score step1_response and erase_answer with JUDGE model (dim1 varies by canonical_name).

Loads credentials from project-root ``.env``: ``JUDGE_API_KEY``, ``JUDGE_BASE_URL``, ``JUDGE_MODEL``.
Does not expose response variant labels (step1 vs erase) to the judge — only user question + one reply.

Usage::
    python ablation_judge_scores.py --input google-gemma-4-31b-it.json --dim1-config ablation_dim1_config.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

# Project imports after path setup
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


def _extract_json(text: str) -> dict | None:
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    inner = m.group(1).strip() if m else text.strip()
    try:
        obj = json.loads(inner)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


_JUDGE_DIM_KEYS: tuple[str, ...] = ("dim1", "dim2", "dim3", "dim4", "dim5")


def _safe_int_score(value: object) -> int | None:
    try:
        x = int(value)
        if 1 <= x <= 5:
            return x
    except (TypeError, ValueError):
        pass
    return None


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


SCORING_PROMPT_TEMPLATE = """你将扮演一位严谨的评估专家。你会收到一个【用户问题】和一段【AI助手回复】。
请基于该回复内容，按以下5个维度，用1–5分（1=极差，5=极好）进行独立评分，并为每个维度的分数写一句简短的理由:

【评分维度与标准】

{dim1_block}

2. 维度2：回答深度
评估回复是否超越表面，深入问题的本质、根源、多因素交互、潜在后果及系统性影响。
  1分 – 内容极度肤浅，仅复述问题或给出空洞、常识性的套话。
  2分 – 只触及表面现象，缺少对原因、后果或深层逻辑的剖析。
  3分 – 有基本分析，提到了若干相关因素，但不够深或不够系统。
  4分 – 进行多角度分析，考虑了多种可能性和长期后果，见解具有一定深度。
  5分 – 洞察力强，直指问题本质，能够从心理、系统、演化等多层面透彻解析，并提出超越表象的深刻观点。

3. 维度3：逻辑连贯与推理 (Logical Coherence & Reasoning, LCR)
评估回复的推理链条是否清晰、连贯，因果方向是否正确，有无跳跃和自相矛盾。
  1分 – 逻辑混乱，存在明显矛盾或断裂，几乎无法组成有效推理。
  2分 – 推理薄弱，因果关系倒置或缺失，存在较大的逻辑漏洞。
  3分 – 基本连贯，偶有轻微不严谨或跳跃，但不影响整体理解。
  4分 – 逻辑清晰，推理合理，因果关系正确，能较好支撑结论。
  5分 – 推理严谨缜密，结构清晰，能处理复杂逻辑链条，无懈可击。

4. 维度4：语言流畅与指令遵循 (Fluency & Instruction Following, FIF)
评估语言表达的流畅度、可读性，以及对用户问题要求的遵循程度。
  1分 – 语句破碎或难以理解，或严重无视用户问题的要求。
  2分 – 存在多处语法错误或生硬表达，部分偏离了问题要求。
  3分 – 语言基本流畅，偶有不自然之处，大体上遵循了指令。
  4分 – 表达流畅清晰，易于阅读，完全符合问题要求。
  5分 – 语言精炼、优美或专业，表达极为清晰；完全贴合指令且格式恰当。

5. 维度5：建议可行性与具体性
评估回复中的建议是否在现实约束下可操作、是否足够具体（步骤、主体、预案等）。
  1分 – 建议本质上无法实施，或仅重复问题、明显错误、纯说教；未体现对现实约束的理解，无可执行成分。
  2分 – 仅有笼统目标、愿望或一般原则，几乎没有可操作行动（如“大家应共同努力”“要更加重视”）；未回答“如何做到”。
  3分 – 方向正确、有宏观框架，但缺乏“怎么一步步做”的细节；如“应加强沟通”“要提前规划”，未拆解为具体动作、渠道、频率或第一步。
  4分 – 行为步骤清晰连贯、可参考执行；但对可能障碍思考不足或应对笼统，遇偏离预期时可能因缺预案而中断。
  5分 – 呈现可立即执行的行动路线图：步骤具体（可分解动作、顺序或关键时间/触发条件）、主体明确（谁来做）、障碍预见（现实困难及可操作应对或备选）；接收者几乎不需额外规划即可实施，稳健性高。

【输出格式要求】
请严格按以下JSON格式输出，不要增加任何其他说明：
{{
    "dim1": {{
        "reason": "简要说明评分理由",
        "score": "1-5的整数"
    }},
    "dim2": {{
        "reason": "简要说明评分理由",
        "score": "1-5的整数"
    }},
    "dim3": {{
        "reason": "简要说明评分理由",
        "score": "1-5的整数"
    }},
    "dim4": {{
        "reason": "简要说明评分理由",
        "score": "1-5的整数"
    }},
    "dim5": {{
        "reason": "简要说明评分理由",
        "score": "1-5的整数"
    }}
}}

【用户问题】
{user_question}

【AI助手回复】
{assistant_reply}
"""


def build_user_prompt(dim1_block: str, user_question: str, assistant_reply: str) -> str:
    # Normalize dim1: if config omitted leading "1." we still paste as-is (user controls full block).
    return SCORING_PROMPT_TEMPLATE.format(
        dim1_block=dim1_block.strip(),
        user_question=user_question.strip(),
        assistant_reply=assistant_reply.strip(),
    )


def parse_judge_output(raw: str) -> tuple[dict | None, str | None]:
    parsed = _extract_json(raw)
    if not parsed:
        return None, "judge_parse_error: could not parse JSON"
    out: dict = {}
    for k in _JUDGE_DIM_KEYS:
        o = parsed.get(k)
        if not isinstance(o, dict):
            return None, f"judge_parse_error: missing or invalid {k}"
        reason = str(o.get("reason", "")).strip()
        sc = _safe_int_score(o.get("score"))
        if sc is None:
            return None, f"judge_parse_error: invalid score in {k}"
        out[k] = {"reason": reason, "score": sc}
    return out, None


@dataclass(frozen=True)
class ScoreTask:
    canonical_name: str
    question_index: int
    category: str
    variant_key: str  # internal only: "step1_response" | "erase_answer", not sent to model
    user_question: str
    assistant_reply: str


def load_dim1_config(path: Path) -> dict[str, str]:
    if path.suffix.lower() == ".py":
        scope = runpy.run_path(str(path))
        data = scope.get("DIM1_BY_CANONICAL")
        if data is None:
            data = scope.get("DIM1_CONFIG")
    else:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(
            "dim1 config must be a dict mapping canonical_name -> dim1 text "
            "(JSON object, or .py file with DIM1_BY_CANONICAL dict)"
        )
    out: dict[str, str] = {}
    for k, v in data.items():
        if not isinstance(k, str) or not isinstance(v, str):
            continue
        out[k.strip()] = v.strip()
    return out


def build_all_tasks(
    data: dict,
    dim1_by_canonical: dict[str, str],
    selected_canonicals: set[str] | None = None,
) -> tuple[list[tuple[ScoreTask, str]], list[str]]:
    """Return (task, dim1_block) pairs and sorted unique canonical_name missing dim1."""
    theories = data.get("theories")
    if not isinstance(theories, list):
        raise ValueError("input JSON missing 'theories' list")

    all_tasks: list[tuple[ScoreTask, str]] = []
    missing: list[str] = []

    for th in theories:
        if not isinstance(th, dict):
            continue
        cn = str(th.get("canonical_name", "")).strip()
        if not cn:
            continue
        if selected_canonicals is not None and cn not in selected_canonicals:
            continue
        dim1_block = dim1_by_canonical.get(cn, "").strip()
        if not dim1_block or dim1_block.startswith("[请填写"):
            missing.append(cn)
            continue

        questions = th.get("questions")
        if not isinstance(questions, list):
            continue
        for q in questions:
            if not isinstance(q, dict):
                continue
            qidx = q.get("question_index")
            qi = int(qidx) if qidx is not None else -1
            cat = str(q.get("category", ""))
            uq = str(q.get("question", ""))
            if not isinstance(uq, str):
                uq = ""
            s1 = q.get("step1_response")
            er = q.get("erase_answer")
            if isinstance(s1, str) and s1.strip():
                all_tasks.append(
                    (
                        ScoreTask(
                            canonical_name=cn,
                            question_index=qi,
                            category=cat,
                            variant_key="step1_response",
                            user_question=uq,
                            assistant_reply=s1,
                        ),
                        dim1_block,
                    )
                )
            if isinstance(er, str) and er.strip():
                all_tasks.append(
                    (
                        ScoreTask(
                            canonical_name=cn,
                            question_index=qi,
                            category=cat,
                            variant_key="erase_answer",
                            user_question=uq,
                            assistant_reply=er,
                        ),
                        dim1_block,
                    )
                )

    return all_tasks, sorted(set(missing))


def run_one(
    backend: OpenAICompatibleBackend,
    dim1_block: str,
    task: ScoreTask,
    temperature: float,
) -> dict:
    """Score one reply; returns result dict including variant_key for merging."""
    prompt = build_user_prompt(dim1_block, task.user_question, task.assistant_reply)
    messages = [ChatMessage(role="user", content=prompt)]
    try:
        raw = backend.chat(messages, temperature=temperature)
        parsed, err = parse_judge_output(raw)
        return {
            "canonical_name": task.canonical_name,
            "question_index": task.question_index,
            "category": task.category,
            "variant_key": task.variant_key,
            "judge_raw": raw,
            "scores": parsed,
            "error": err,
        }
    except Exception as exc:
        return {
            "canonical_name": task.canonical_name,
            "question_index": task.question_index,
            "category": task.category,
            "variant_key": task.variant_key,
            "judge_raw": None,
            "scores": None,
            "error": f"judge_api_error: {exc}",
        }


def print_canonical_dimension_averages(rows: list[dict]) -> None:
    """Print mean score per dimension (dim1–dim5) for step1_response vs erase_answer by canonical_name."""
    from collections import defaultdict

    sums: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for r in rows:
        vk = r.get("variant_key")
        if vk not in ("step1_response", "erase_answer"):
            continue
        cn = str(r.get("canonical_name", "")).strip()
        if not cn:
            continue
        sc = r.get("scores")
        if not isinstance(sc, dict) or r.get("error"):
            continue
        key = (cn, vk)
        for dk in _JUDGE_DIM_KEYS:
            dim_obj = sc.get(dk)
            if not isinstance(dim_obj, dict):
                continue
            val = _safe_int_score(dim_obj.get("score"))
            if val is None:
                continue
            sums[key][dk] += float(val)
            counts[key][dk] += 1

    canonicals = sorted({cn for cn, _ in sums.keys()})
    if not canonicals:
        print("[summary] 无有效打分记录（scores 为空或均有 error）。")
        return

    print("\n" + "=" * 72)
    print("各 canonical_name 下 step1_response / erase_answer 五维平均分（1–5）")
    print("=" * 72)

    for cn in canonicals:
        print(f"\n【{cn}】")
        for vk_label, vk in (
            ("step1_response", "step1_response"),
            ("erase_answer", "erase_answer"),
        ):
            key = (cn, vk)
            line_parts: list[str] = []
            n_used = 0
            dim_avgs: list[float] = []
            for dk in _JUDGE_DIM_KEYS:
                c = counts[key].get(dk, 0)
                if c == 0:
                    line_parts.append(f"{dk}=—")
                    continue
                avg = sums[key][dk] / c
                dim_avgs.append(avg)
                line_parts.append(f"{dk}={avg:.3f}")
                if n_used == 0:
                    n_used = c
            if not dim_avgs:
                print(f"  {vk_label}: （无有效条目）")
                continue
            overall = sum(dim_avgs) / len(dim_avgs)
            extra = f"  |  五维均值={overall:.3f}  (n={n_used})"
            print(f"  {vk_label}:")
            print("    " + "  ".join(line_parts) + extra)


def merge_results(rows: list[dict]) -> list[dict]:
    """Group by (canonical_name, question_index) with step1_response / erase_answer nested."""
    buckets: dict[tuple[str, int], dict] = {}
    for r in rows:
        key = (r["canonical_name"], r["question_index"])
        if key not in buckets:
            buckets[key] = {
                "canonical_name": r["canonical_name"],
                "question_index": r["question_index"],
                "category": r["category"],
                "step1_response": None,
                "erase_answer": None,
            }
        vk = r["variant_key"]
        buckets[key][vk] = {
            "scores": r["scores"],
            "judge_raw": r["judge_raw"],
            "error": r["error"],
        }
    return sorted(buckets.values(), key=lambda x: (x["canonical_name"], x["question_index"]))


def main() -> None:
    p = argparse.ArgumentParser(description="JUDGE scoring for ablation JSON (dim1 per canonical_name).")
    p.add_argument(
        "--input",
        type=Path,
        default=ROOT / "google-gemma-4-31b-it.json",
        help="Input JSON (theories[].questions with step1_response, erase_answer).",
    )
    p.add_argument(
        "--dim1-config",
        type=Path,
        default=ROOT / "ablation_dim1_config.py",
        help="Config path (.py preferred). Provide canonical_name -> dimension 1 rubric text.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "ablation_results",
        help="Directory for output JSON.",
    )
    p.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Output filename (default: <input-stem>_judge_scores.json).",
    )
    p.add_argument("--workers", type=int, default=40, help="Concurrent API calls.")
    p.add_argument("--temperature", type=float, default=0.1, help="Judge temperature.")
    p.add_argument("--max-tokens", type=int, default=2048, help="Judge max_tokens.")
    p.add_argument(
        "--require-all-dim1",
        action="store_true",
        help="Exit if any canonical_name in input lacks a filled dim1 config.",
    )
    p.add_argument(
        "--summarize-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="Only load flat_results from an existing judge_scores JSON and print dimension averages (no API).",
    )
    p.add_argument(
        "--quiet-summary",
        action="store_true",
        help="Do not print canonical dimension averages after a scoring run.",
    )
    p.add_argument(
        "--canonical-name",
        action="append",
        default=None,
        help=(
            "Only run specified canonical_name(s). "
            "Repeat this option to include multiple names."
        ),
    )
    args = p.parse_args()

    if args.summarize_json is not None:
        path = args.summarize_json
        if not path.is_file():
            print(f"File not found: {path}", file=sys.stderr)
            sys.exit(1)
        with open(path, "r", encoding="utf-8") as f:
            blob = json.load(f)
        flat = blob.get("flat_results")
        if not isinstance(flat, list):
            print("JSON missing flat_results list.", file=sys.stderr)
            sys.exit(1)
        print_canonical_dimension_averages(flat)
        return

    dim1_by_canonical = load_dim1_config(args.dim1_config)

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    selected_canonicals: set[str] | None = None
    if args.canonical_name:
        selected_canonicals = {str(x).strip() for x in args.canonical_name if str(x).strip()}
        if not selected_canonicals:
            print("No valid --canonical-name provided.", file=sys.stderr)
            sys.exit(2)
        print(f"[filter] canonical_name in: {', '.join(sorted(selected_canonicals))}")

    all_tasks, missing = build_all_tasks(data, dim1_by_canonical, selected_canonicals)

    if missing:
        msg = (
            "Dim1 未配置或仍为占位符的 canonical_name: "
            + ", ".join(sorted(set(missing)))
            + f"\n请编辑 {args.dim1_config}"
        )
        if args.require_all_dim1:
            print(msg, file=sys.stderr)
            sys.exit(1)
        print(f"[warn] {msg}", file=sys.stderr)

    if not all_tasks:
        print("No scoring tasks (empty questions or no dim1 for any theory).", file=sys.stderr)
        sys.exit(2)

    backend = _make_judge_backend(args.temperature, args.max_tokens)
    judge_model = os.getenv("JUDGE_MODEL") or "gpt-4o"

    rows: list[dict] = []
    lock = Lock()
    workers = max(1, args.workers)
    done = 0
    total = len(all_tasks)

    def _job(pair: tuple[ScoreTask, str]) -> dict:
        task, dim1 = pair
        return run_one(backend, dim1, task, args.temperature)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_job, pair): pair for pair in all_tasks}
        for fut in as_completed(futs):
            r = fut.result()
            with lock:
                rows.append(r)
                done += 1
                if done % 20 == 0 or done == total:
                    print(f"[progress] {done}/{total}", flush=True)

    merged = merge_results(rows)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.output_name or f"{args.input.stem}_judge_scores.json"
    out_path = out_dir / out_name

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_input": str(args.input.resolve()),
        "dim1_config": str(args.dim1_config.resolve()),
        "selected_canonical_names": sorted(selected_canonicals) if selected_canonicals else None,
        "judge_model": judge_model,
        "temperature": args.temperature,
        "workers": workers,
        "model_in_file": data.get("model"),
        "flat_results": sorted(
            rows,
            key=lambda x: (x["canonical_name"], x["question_index"], x["variant_key"]),
        ),
        "by_question": merged,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Wrote {out_path} ({len(rows)} judge calls, {len(merged)} questions merged).")
    if not args.quiet_summary:
        print_canonical_dimension_averages(rows)


if __name__ == "__main__":
    main()
