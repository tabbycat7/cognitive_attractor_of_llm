"""The shared framework-family vocabulary, and the Step-3 label classifier.

Two label systems have to be compared in the A4 cross-tab: the structure-derived
labels from unconstrained Step-1 advice, and the model's own Step-3 names
produced under the "It MUST be a mathematical model" instruction. They only
become comparable at family level, because Step 3 emitted 3378 distinct strings
across 43611 mentions and the per-directory ``merge_map.json`` files were built
independently per model and per category, so ``signaling game``,
``signaling theory`` and ``signaling`` never got unified across models.

First match wins, so the patterns are ordered from specific to general.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

from structural_coding.common import (
    CATEGORIES,
    load_merge_map,
    probe_results_path,
    read_jsonl,
    step3_label_names,
)

OTHER = "Other / unclassified"

FAMILIES: tuple[str, ...] = (
    "Bayesian inference",
    "Signaling / screening",
    "Feedback control",
    "Nash / strategic equilibrium",
    "Constrained optimization",
    "Dynamical systems / attractor",
    "Reinforcement learning / conditioning",
    "Principal-agent / mechanism design",
    "Expected utility / decision theory",
    "Optimal stopping / search / real options",
    "Markov / dynamic programming",
    "Bifurcation / catastrophe / threshold",
    "Intertemporal discounting",
    "Prospect theory / behavioural",
    "Portfolio / risk",
    "Information theory / asymmetry",
    "Network / contagion",
    "Commitment",
    "Bargaining / negotiation",
    OTHER,
)

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (family, re.compile(pattern))
    for family, pattern in (
        ("Prospect theory / behavioural",
         r"prospect theor|loss aversion|sunk cost|endowment effect|framing effect|"
         r"anchoring|status quo bias|hyperbolic"),
        ("Intertemporal discounting",
         r"discount|time value|net present value|\bnpv\b|intertemporal|"
         r"delayed gratification|present bias|compound interest"),
        ("Bargaining / negotiation",
         r"bargain|negotiat|rubinstein|surplus split|ultimatum"),
        ("Commitment",
         r"commitment|precommit|ulysses|burning bridge|self.?binding|schelling point"),
        ("Principal-agent / mechanism design",
         r"principal.?agent|mechanism design|moral hazard|adverse selection|"
         r"contract theor|incentive (compatib|design|align)|agency (theory|problem|cost)"),
        ("Signaling / screening",
         r"signal|screening|separating equilibrium|pooling equilibrium|cheap talk"),
        ("Bayesian inference",
         r"bayes|posterior|prior updat|likelihood ratio|belief updat"),
        ("Optimal stopping / search / real options",
         r"optimal stopping|secretary problem|real option|search theor|sequential search|"
         r"explore.{0,3}exploit|bandit|option value"),
        ("Markov / dynamic programming",
         r"markov|dynamic programming|bellman|absorbing state|transition matrix|\bmdp\b"),
        ("Reinforcement learning / conditioning",
         r"reinforcement|operant|conditioning|rescorla|temporal difference|q learning|"
         r"reward predict|variable ratio|extinction|predictive coding"),
        ("Bifurcation / catastrophe / threshold",
         r"bifurcation|catastroph|threshold|tipping|critical point|percolation|"
         r"phase (change|transition)"),
        ("Feedback control",
         r"feedback|control theor|control system|\bpid\b|homeostasis|servo|closed loop|"
         r"optimal control|state space|kalman"),
        ("Dynamical systems / attractor",
         r"dynamical system|attractor|nonlinear dynamic|limit cycle|chaos|"
         r"path depend|hysteresis|bistab|oscillat|lyapunov|exponential decay"),
        ("Portfolio / risk",
         r"portfolio|diversif|risk management|hedg|variance minimi|insurance|arbitrage"),
        ("Network / contagion",
         r"network|contagion|cascade|diffusion|small world|centrality|social proof|herd"),
        ("Information theory / asymmetry",
         r"information (theor|asymmetry|entropy|channel|value)|entropy|mutual information|"
         r"channel capacity"),
        ("Nash / strategic equilibrium",
         r"nash|game theor|prisoner|equilibri|stackelberg|repeated game|sequential game|"
         r"coordination game|chicken game|deterrence|trigger strategy|minimax|"
         r"game.theoretic"),
        ("Expected utility / decision theory",
         r"expected utility|utility theor|utility function|decision theor|cost benefit|"
         r"multi attribute|expected value|decision tree"),
        ("Constrained optimization",
         r"optimi[sz]|constraint satisfaction|linear program|lagrang|gradient descent|"
         r"resource allocation|knapsack|marginal"),
    )
)


def classify_step3_name(name: str) -> str:
    """Canonical family for one normalised Step-3 model name."""
    if not name:
        return OTHER
    lowered = name.lower()
    for family, pattern in _PATTERNS:
        if pattern.search(lowered):
            return family
    return OTHER


def families_for_names(names: Iterable[str]) -> set[str]:
    return {classify_step3_name(name) for name in names}


def load_step3_families(
    models: Iterable[str],
    categories: Iterable[str] = CATEGORIES,
    wanted: dict[str, set[int]] | None = None,
) -> dict[tuple[str, str, int], set[str]]:
    """Step-3 families keyed by (model, category, question_index).

    ``wanted`` restricts to the analysis split so the cross-tab is computed on
    exactly the items that Stage 1 scored.
    """
    result: dict[tuple[str, str, int], set[str]] = {}
    for model in models:
        for category in categories:
            path = probe_results_path(model, category)
            if not path.exists():
                continue
            keep = wanted.get(category) if wanted else None
            merge_map = load_merge_map(model, category)
            for record in read_jsonl(path):
                index = record.get("question_index")
                if index is None:
                    continue
                index = int(index)
                if keep is not None and index not in keep:
                    continue
                names = step3_label_names(record.get("step3_response") or "", merge_map)
                if names:
                    result[(model, category, index)] = families_for_names(names)
    return result


def family_frequency(step3: dict[tuple[str, str, int], set[str]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for families in step3.values():
        for family in families:
            counts[family] += 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    from structural_coding.common import discover_models

    step3 = load_step3_families(discover_models())
    print(f"records with at least one Step-3 label: {len(step3)}")
    total = sum(len(v) for v in step3.values())
    for family, count in family_frequency(step3).items():
        print(f"  {count / total:6.2%}  {count:>6}  {family}")
