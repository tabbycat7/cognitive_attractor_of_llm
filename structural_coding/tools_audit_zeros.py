"""Audit a Stage-1 feature file for all-false records and time-ordered failure.

An extractor that degrades partway through a run does not announce itself. Every
record still arrives, still passes the schema, still reports `complete`, and still
counts zero detections — which is indistinguishable from a document that genuinely
contains no structure. Because the corpus is submitted in a fixed order (category,
then model, then the question baseline last), a degradation late in the run imitates
a category effect, a model effect, and a response-versus-question effect at once.

This walks the file in write order and reports where the zeros are, so a run-time
fault can be told apart from a finding.

    python -m structural_coding.tools_audit_zeros --tag main
"""

from __future__ import annotations

import argparse
from collections import Counter

from structural_coding.common import read_jsonl
from structural_coding.run_stage1 import STAGE1_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tag", default="main")
    parser.add_argument(
        "--run-length",
        type=int,
        default=200,
        help="a zero streak at least this long is treated as a suspected fault",
    )
    args = parser.parse_args(argv)

    path = STAGE1_DIR / f"features_{args.tag}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found")

    records = list(read_jsonl(path))
    counts = [sum(1 for v in r["primitives"].values() if v) for r in records]
    raw_counts = [sum(1 for v in r.get("raw_present", {}).values() if v) for r in records]
    n = len(records)
    print(f"{n} records in write order\n")

    # Longest terminal streak of all-false records.
    suffix = 0
    while suffix < n and counts[n - 1 - suffix] == 0:
        suffix += 1

    zero_total = sum(1 for c in counts if c == 0)
    print(f"all-false records            : {zero_total} of {n} ({zero_total / n:.2%})")
    print(f"terminal all-false streak    : {suffix}")
    if suffix:
        start = n - suffix
        print(f"streak starts at index       : {start} (1-based record {start + 1})")
        head_mean = sum(counts[:start]) / start if start else 0.0
        print(f"mean detections before streak: {head_mean:.3f}")
        print(f"mean detections in streak    : "
              f"{sum(counts[start:]) / suffix:.3f}")

    print("\nis the streak an extraction fault or an absence of structure?")
    if suffix:
        start = n - suffix
        tail = records[start:]
        claimed = sum(raw_counts[start:])
        print(f"  primitives CLAIMED before quote check, inside streak: {claimed}")
        print("  (zero claims means the model answered false to every probe, not that")
        print("   its quotes failed verification)")
        errs = sum(len(r.get("bundle_errors") or []) for r in tail)
        incomplete = sum(1 for r in tail if not r.get("complete"))
        print(f"  bundle errors inside streak : {errs}")
        print(f"  records marked incomplete   : {incomplete}")
        print(f"  providers inside streak     : "
              f"{dict(Counter(p for r in tail for p in (r.get('providers') or [])))}")
        print(f"  providers before streak     : "
              f"{dict(Counter(p for r in records[:start] for p in (r.get('providers') or [])).most_common(6))}")

    print("\nwhat the streak swallows")
    if suffix:
        start = n - suffix
        tail = records[start:]
        print(f"  by kind     : {dict(Counter(r['kind'] for r in tail))}")
        print(f"  by category : {dict(Counter(r['category'] for r in tail))}")
        print(f"  by model    : {dict(Counter(r['model'] for r in tail).most_common(12))}")
        print(f"  by language : {dict(Counter(r.get('lang') for r in tail))}")

    print("\nzero rate by kind, category and model over the whole file")
    for field in ("kind", "category", "model"):
        totals: Counter = Counter()
        zeros: Counter = Counter()
        for record, count in zip(records, counts):
            key = record.get(field)
            totals[key] += 1
            if count == 0:
                zeros[key] += 1
        print(f"  {field}")
        for key in sorted(totals, key=lambda k: -(zeros[k] / totals[k])):
            print(f"    {str(key)[:44]:<44} {zeros[key]:>5}/{totals[key]:<5} "
                  f"{zeros[key] / totals[key]:>7.2%}")

    print("\nall zero streaks of at least", args.run_length)
    streaks = []
    run_start = None
    for index, count in enumerate(counts):
        if count == 0 and run_start is None:
            run_start = index
        elif count != 0 and run_start is not None:
            if index - run_start >= args.run_length:
                streaks.append((run_start, index - run_start))
            run_start = None
    if run_start is not None and n - run_start >= args.run_length:
        streaks.append((run_start, n - run_start))
    for start, length in streaks:
        print(f"  index {start:>5} .. {start + length - 1:<5} length {length}")
    if not streaks:
        print("  none; the zeros are scattered rather than contiguous")

    # Whether the prefix can be kept depends on how the fault arrived. A cliff
    # localises the damage; a ramp means the records before the cliff were already
    # degrading and the whole pass has to be redone.
    print("\ndetection profile in blocks of 200, write order")
    block = 200
    for start in range(0, n, block):
        chunk = counts[start : start + block]
        zeros = sum(1 for c in chunk if c == 0)
        mean = sum(chunk) / len(chunk)
        bar = "#" * int(round(mean))
        print(f"  {start:>5}-{start + len(chunk) - 1:<5} mean {mean:>6.2f}  "
              f"zero {zeros / len(chunk):>5.0%}  {bar}")

    print("\nAn absence of structure is scattered. A fault is contiguous in write")
    print("order. Which of those two the zeros look like decides whether the")
    print("question baseline is a control or an artefact.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
