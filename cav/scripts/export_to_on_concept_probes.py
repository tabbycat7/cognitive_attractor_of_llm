#!/usr/bin/env python3
"""Export questions from ``google-gemma-4-31b-it.json`` (or same schema) into
``on_concept_probes.json`` format::

    [
      {"id": "<question_index>", "question": "...", "topic": "..."},
      ...
    ]

``id`` is the source question's ``question_index`` (stringified). Entries without
``question_index`` are skipped with a warning.

Each ``topic`` defaults to the theory's ``canonical_name`` (title-cased), or
``paradox_model_name`` if ``--topic-from paradox``.

Examples::

    python scripts/export_to_on_concept_probes.py \\
      -c \"bayesian inference\"

    python scripts/export_to_on_concept_probes.py \\
      --source data/google-gemma-4-31b-it.json \\
      --output data/on_concept_probes.json \\
      -c \"signaling game\" -c \"nash equilibrium\"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _topic_for_theory(theory: dict, *, topic_from: str) -> str:
    if topic_from == "paradox":
        p = theory.get("paradox_model_name")
        if isinstance(p, str) and p.strip():
            return p.strip()
    c = theory.get("canonical_name")
    if isinstance(c, str) and c.strip():
        return c.strip().title()
    return "Unknown"


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(
        description="Export Gemma theory questions to on_concept_probes.json format."
    )
    p.add_argument(
        "--source",
        type=Path,
        default=root / "data" / "google-gemma-4-31b-it.json",
        help="JSON with top-level 'theories' list (default: data/google-gemma-4-31b-it.json).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=root / "data" / "on_concept_probes.json",
        help="Target path (default: data/on_concept_probes.json).",
    )
    p.add_argument(
        "--canonical-name",
        "-c",
        action="append",
        dest="canonical_names",
        metavar="NAME",
        required=True,
        help='Theory canonical_name to include (repeat -c for multiple). E.g. -c "bayesian inference"',
    )
    p.add_argument(
        "--topic-from",
        choices=("canonical", "paradox"),
        default="canonical",
        help="Which theory field to put in 'topic' (default: canonical → title case).",
    )
    p.add_argument(
        "--case-insensitive",
        action="store_true",
        help="Match canonical_name ignoring case.",
    )
    args = p.parse_args()

    if not args.source.is_file():
        print(f"[ERROR] Source not found: {args.source}", file=sys.stderr)
        return 1

    data = json.loads(args.source.read_text(encoding="utf-8"))
    theories = data.get("theories")
    if not isinstance(theories, list):
        print("[ERROR] Source JSON must have a 'theories' array.", file=sys.stderr)
        return 1

    def norm(s: str) -> str:
        return s.strip().casefold() if args.case_insensitive else s.strip()

    wanted_raw = args.canonical_names
    wanted_keys = [norm(x) for x in wanted_raw]

    by_key: dict[str, dict] = {}
    for th in theories:
        if not isinstance(th, dict):
            continue
        cn = th.get("canonical_name")
        if not isinstance(cn, str):
            continue
        key = norm(cn)
        by_key[key] = th

    missing = [w for w in wanted_keys if w not in by_key]
    if missing:
        avail = sorted(
            {
                th.get("canonical_name")
                for th in theories
                if isinstance(th, dict) and isinstance(th.get("canonical_name"), str)
            }
        )
        print(
            "[ERROR] Unknown canonical_name value(s): "
            f"{[wanted_raw[wanted_keys.index(m)] for m in missing]!r}\n"
            f"        Available: {avail}",
            file=sys.stderr,
        )
        return 1

    out: list[dict[str, str]] = []
    skipped_no_index = 0
    for raw_name, key in zip(wanted_raw, wanted_keys):
        theory = by_key[key]
        topic = _topic_for_theory(theory, topic_from=args.topic_from)
        for item in theory.get("questions") or []:
            if not isinstance(item, dict):
                continue
            qi = item.get("question_index")
            if qi is None:
                skipped_no_index += 1
                continue
            q = item.get("question")
            if not isinstance(q, str) or not q.strip():
                continue
            out.append({"id": str(qi), "question": q, "topic": topic})

    if skipped_no_index:
        print(
            f"[WARN] Skipped {skipped_no_index} question(s) with no question_index.",
            file=sys.stderr,
        )

    if not out:
        print("[ERROR] No questions exported (empty theory lists?).", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[OK] Wrote {len(out)} probes from {len(wanted_raw)} theory/theories → {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
