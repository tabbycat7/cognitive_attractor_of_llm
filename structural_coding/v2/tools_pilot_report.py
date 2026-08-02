"""Read a v2 Stage-1 file and say whether the extractor is working.

An item on which the extractor claims nothing is ambiguous on its own: a piece of
advice may genuinely contain no reasoning structure, and a degraded service answers
false to every probe while still returning well-formed records marked complete. The
two are only distinguishable in aggregate, and they need different remedies, so this
separates them along the one axis that tells them apart.

That axis is whether the model claimed anything before quote verification ran. No
claim at all means the model read the document and said no to all 94 questions.
Claims that lose their quotes means the model found structure and failed to cite it,
which is a prompt or verification problem rather than a service one. The strata are
then reported separately, because a whole category or a whole model coming back empty
is a different fault from an even scattering of empty items.

    python -m structural_coding.v2.tools_pilot_report --profile dev_full_audit_v2 --tag pilot
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

from structural_coding.common import read_jsonl
from structural_coding.v2.catalog import PROFILES, SKELETONS
from structural_coding.v2.records import paths_for


def _counts(record: dict) -> dict[str, int]:
    """Per-item tallies over the primitives this profile actually asked about."""
    results = [
        result
        for result in record["primitive_results"].values()
        if result["status"] != "not_in_profile"
    ]
    statuses = Counter(result["status"] for result in results)
    return {
        "selected": len(results),
        "claimed": sum(1 for result in results if result["raw_present"]),
        "present": statuses["present"],
        "unverified": statuses["unverified"],
        "absent": statuses["absent"],
        "missing": statuses["missing"],
        "malformed": statuses["malformed"],
    }


def _stratum_table(
    title: str,
    records: list[dict],
    tallies: list[dict[str, int]],
    field: str,
) -> None:
    grouped: dict[object, list[dict[str, int]]] = defaultdict(list)
    for record, tally in zip(records, tallies):
        grouped[record.get(field)].append(tally)

    print(f"\n{title}")
    print(f"  {'':<34} {'n':>4} {'claimed':>9} {'present':>9} "
          f"{'no-present':>11} {'no-claim':>9}")
    for key in sorted(grouped, key=lambda k: str(k)):
        group = grouped[key]
        n = len(group)
        no_present = sum(1 for t in group if t["present"] == 0)
        no_claim = sum(1 for t in group if t["claimed"] == 0)
        print(
            f"  {str(key)[:34]:<34} {n:>4} "
            f"{sum(t['claimed'] for t in group) / n:>9.2f} "
            f"{sum(t['present'] for t in group) / n:>9.2f} "
            f"{no_present / n:>10.0%} {no_claim / n:>8.0%}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--profile",
        choices=sorted(profile.id for profile in PROFILES),
        default="dev_full_audit_v2",
    )
    parser.add_argument("--tag", default="pilot")
    parser.add_argument("--output-root", default=None)
    parser.add_argument(
        "--block",
        type=int,
        default=10,
        help="write-order block size for the degradation profile",
    )
    args = parser.parse_args(argv)

    path = paths_for(args.output_root, args.profile, args.tag).primitives
    if not path.exists():
        raise SystemExit(f"{path} not found")

    records = list(read_jsonl(path))
    if not records:
        raise SystemExit(f"{path} is empty")
    tallies = [_counts(record) for record in records]
    n = len(records)

    selected = tallies[0]["selected"]
    print(f"{path.name}")
    print(f"{n} items, {selected} primitives asked per item, "
          f"profile {args.profile}\n")

    no_present = [i for i, t in enumerate(tallies) if t["present"] == 0]
    no_claim = [i for i, t in enumerate(tallies) if t["claimed"] == 0]
    lost_to_quotes = [
        i for i, t in enumerate(tallies) if t["claimed"] > 0 and t["present"] == 0
    ]
    print(f"items marked complete        : "
          f"{sum(1 for r in records if r.get('complete'))}/{n}")
    print(f"items fully observed         : "
          f"{sum(1 for r in records if r.get('fully_observed'))}/{n}")
    print(f"mean primitives claimed      : "
          f"{sum(t['claimed'] for t in tallies) / n:.2f} of {selected}")
    print(f"mean surviving quote check   : "
          f"{sum(t['present'] for t in tallies) / n:.2f}")
    claimed_total = sum(t["claimed"] for t in tallies)
    kept_total = sum(t["present"] for t in tallies)
    print(f"quote keep rate              : "
          f"{kept_total / claimed_total:.1%}" if claimed_total
          else "quote keep rate              : n/a, nothing was claimed")

    malformed = sum(t["malformed"] for t in tallies)
    print("\nwhich fault, if any")
    print(f"  items with no surviving structure : {len(no_present)}/{n} "
          f"({len(no_present) / n:.0%})")
    print(f"    because the model claimed none  : {len(no_claim)}")
    print(f"    because quotes failed the check : {len(lost_to_quotes)}")
    if malformed:
        # A reply carrying no boolean verdict means the schema was not applied, so
        # every probe in it is unknown rather than absent. Left unreported it would
        # read as an absence of structure.
        print(f"  answers with no boolean verdict    : {malformed} "
              f"-- the schema was not enforced; check schema_downgrades in the "
              f"run summary")
    if len(no_claim) == n:
        print("\n  The model claimed nothing anywhere. That is not a corpus in which")
        print("  no one reasons; it is the extractor not doing the task. Check the")
        print("  raw reply with tools_probe_model before spending more.")
    elif not no_claim:
        print("\n  Every item produced at least one claim, so the extractor is")
        print("  engaging with the task. Empty items below are about the documents.")

    _stratum_table("by category", records, tallies, "category")
    _stratum_table("by model", records, tallies, "model")
    _stratum_table("by language", records, tallies, "lang")

    print("\nby skeleton dimension, present rate over selected probes")
    for skeleton in SKELETONS:
        present = sum(
            record["skeleton_summary"][skeleton]["n_present"] for record in records
        )
        total = sum(
            record["skeleton_summary"][skeleton]["n_selected"] for record in records
        )
        unknown = sum(
            record["skeleton_summary"][skeleton]["n_unknown"] for record in records
        )
        bar = "#" * int(round(40 * present / total)) if total else ""
        print(f"  {skeleton:<14} {present:>6}/{total:<7} "
              f"{present / total if total else 0:>6.1%}  unknown {unknown:>5}  {bar}")

    # A probe that never fires anywhere is either genuinely rare or unanswerable as
    # worded. Only the pilot can catch the second kind cheaply, before the wording
    # is frozen into the analysis pass.
    never: list[str] = []
    for primitive_id in records[0]["primitive_results"]:
        in_profile = any(
            record["primitive_results"][primitive_id]["status"] != "not_in_profile"
            for record in records
        )
        if in_profile and not any(
            record["primitive_results"][primitive_id]["raw_present"]
            for record in records
        ):
            never.append(primitive_id)
    print(f"\nprobes never claimed on any item: {len(never)} of {selected}")
    for primitive_id in never[:30]:
        print(f"  {primitive_id}")
    if len(never) > 30:
        print(f"  ... and {len(never) - 30} more")

    print(f"\nwrite-order profile, blocks of {args.block}")
    for start in range(0, n, args.block):
        chunk = tallies[start : start + args.block]
        mean = sum(t["present"] for t in chunk) / len(chunk)
        zeros = sum(1 for t in chunk if t["present"] == 0) / len(chunk)
        print(f"  {start:>4}-{start + len(chunk) - 1:<4} present {mean:>6.2f}  "
              f"empty {zeros:>4.0%}  {'#' * int(round(mean))}")
    print("\nA fault is contiguous in write order; an absence of structure is")
    print("scattered. The corpus is shuffled, so contiguity here means the run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
