"""Primitives surfaced by blind open coding of the development split.

This file is authored by hand *after* running the inductive track:

    python -m structural_coding.run_open_coding code
    python -m structural_coding.run_open_coding cluster

then reading ``outputs/open_coding/motifs_report.md`` and asking, motif by
motif, whether it names a structural move that the deductive skeleton does not
already cover.

Two disciplines apply when adding entries here:

1. A motif concentrated in one model is a habit of that model, not a structural
   primitive. Prefer motifs spread across many models.
2. If the motif restates something the deductive skeleton already asks, do not
   add a new primitive. Instead record the id in ``CONFIRMS_DEDUCTIVE`` so the
   reconciliation step can promote that primitive's provenance to ``both``.
   Those promotions are the evidence that the two tracks agree, and they are
   reported as the track-overlap number.

The list starts empty. ``primitives.py`` refuses to silently pretend the
inductive track has run: it stamps ``inductive_track: pending`` into the
manifest until this file is populated.
"""

from __future__ import annotations

from structural_coding.primitive_types import Primitive, PrimitiveSet

# Deductive primitive ids that blind open coding independently rediscovered.
# Populated from motifs_report.md; drives the deductive/inductive overlap stat.
CONFIRMS_DEDUCTIVE: set[str] = set()

# Structural moves the deductive skeleton missed. Same wording rules apply:
# plain language, no framework names, an ``excludes`` clause where the obvious
# failure is over-detection. Set provenance="inductive".
INDUCTIVE_PRIMITIVES = PrimitiveSet([
    # Example of the intended shape, kept commented so the set stays honest:
    #
    # Primitive(
    #     id="reframes_who_the_problem_belongs_to",
    #     group="N",
    #     skeleton="agents",
    #     question="Does the text reassign responsibility for the problem to a "
    #              "different party than the one the asker assumed?",
    #     provenance="inductive",
    # ),
])

TRACK_COMPLETE = bool(len(INDUCTIVE_PRIMITIVES)) or bool(CONFIRMS_DEDUCTIVE)


if __name__ == "__main__":
    print(f"inductive primitives: {len(INDUCTIVE_PRIMITIVES)}")
    print(f"confirms deductive:   {len(CONFIRMS_DEDUCTIVE)}")
    print(f"track complete:       {TRACK_COMPLETE}")
