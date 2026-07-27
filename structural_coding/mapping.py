"""Stage 2A: the frozen boolean truth table from primitives to named frameworks.

No model is consulted here. Given the Stage-1 boolean vector, this file is a
pure function, and the whole table prints into the paper. That is the point:
the objection being answered is that a labeller who can see four theory names
will match loosely, and a labeller who is a truth table cannot see anything.

Design constraints that matter:

* Thirty-one outlets, not four. The four headline attractors account for only
  about a third of the Step-3 mentions in this corpus, so a table with four
  exits would simply relocate the circularity from Stage 1 to Stage 2.
* Multi-label. A single piece of advice can instantiate several structures, as
  Step 3 itself allowed one to three names.
* An ``unmapped`` outcome must be reachable and is reported, not hidden.
* Rules are declared as data, so the printed table and the executed code cannot
  drift apart.

Freeze discipline: commit this file before the analysis split is scored, and do
not edit it in response to the distribution it produces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

# ── expression language ──
# A rule expression is one of:
#   "primitive_id"                  the primitive was detected
#   ("and", expr, ...)              conjunction
#   ("or", expr, ...)               disjunction
#   ("not", expr)                   negation
#   ("rule", "framework_id")        another rule's verdict
Expr = Any


@dataclass(frozen=True)
class FrameworkRule:
    """One exit of the truth table."""

    id: str
    label: str
    family: str
    expr: Expr
    rationale: str = ""


RULES: tuple[FrameworkRule, ...] = (
    # ── belief under hidden state ──
    FrameworkRule(
        id="bayesian_inference",
        label="Bayesian inference",
        family="Bayesian inference",
        expr=("and",
              "unobservable_state",
              "new_observation_available",
              "revise_judgment_on_evidence",
              ("or", "competing_explanations", "observation_discriminates")),
        rationale="hidden state, obtainable evidence, and a stated revision of belief",
    ),
    FrameworkRule(
        id="signal_detection",
        label="Signal detection",
        family="Bayesian inference",
        expr=("and",
              "noise_vs_true_pattern",
              ("or", "unobservable_state", "new_observation_available")),
        rationale="separating a genuine pattern from fluctuation in what is observed",
    ),

    # ── information distribution and disclosure ──
    FrameworkRule(
        id="costly_signaling",
        label="Costly signaling",
        family="Signaling / screening",
        expr=("and",
              "knowledge_gap_between_parties",
              "self_action_visible",
              "action_costly_hard_to_fake",
              "other_infers_from_action"),
        rationale="an asymmetry closed by an observable action whose cost makes it credible",
    ),
    FrameworkRule(
        id="screening",
        label="Screening",
        family="Signaling / screening",
        expr=("and", "knowledge_gap_between_parties", "elicit_other_to_reveal"),
        rationale="the uninformed side engineers disclosure rather than waiting for it",
    ),
    FrameworkRule(
        id="information_asymmetry_bare",
        label="Information asymmetry (unresolved)",
        family="Information theory / asymmetry",
        expr=("and",
              "knowledge_gap_between_parties",
              ("not", ("rule", "costly_signaling")),
              ("not", ("rule", "screening"))),
        rationale="the gap is named but no mechanism for closing it is offered",
    ),
    FrameworkRule(
        id="information_cascade",
        label="Information cascade / contagion",
        family="Network / contagion",
        expr=("and", "spread_through_many_people", "multiple_agents_own_goals"),
        rationale="behaviour or belief propagating through a population",
    ),

    # ── strategic interdependence ──
    FrameworkRule(
        id="nash_equilibrium",
        label="Strategic equilibrium",
        family="Nash / strategic equilibrium",
        expr=("and",
              "multiple_agents_own_goals",
              "payoff_interdependence",
              ("or", "anticipate_other_response", "mutual_stability_or_deadlock")),
        rationale="interdependent payoffs plus best-response reasoning or a standoff",
    ),
    FrameworkRule(
        id="repeated_game_reputation",
        label="Repeated interaction / reputation",
        family="Nash / strategic equilibrium",
        expr=("and",
              "multiple_agents_own_goals",
              "payoff_interdependence",
              "repeated_interaction_reputation"),
        rationale="the shadow of future rounds carries the argument",
    ),
    FrameworkRule(
        id="bargaining",
        label="Bargaining",
        family="Bargaining / negotiation",
        expr=("and", "dividing_a_surplus", "payoff_interdependence"),
        rationale="a divisible stake with outside options on both sides",
    ),
    FrameworkRule(
        id="minimax_worst_case",
        label="Worst-case guarding",
        family="Nash / strategic equilibrium",
        expr="worst_case_guarding",
        rationale="planning against the adversarial rather than the likely move",
    ),

    # ── delegation and incentive structure ──
    FrameworkRule(
        id="principal_agent",
        label="Principal-agent",
        family="Principal-agent / mechanism design",
        expr=("and",
              "acts_on_behalf_of_other",
              "misaligned_incentives",
              "effort_or_type_unverifiable"),
        rationale="delegation plus divergent interests plus unverifiable effort",
    ),
    FrameworkRule(
        id="mechanism_design",
        label="Mechanism / incentive design",
        family="Principal-agent / mechanism design",
        expr=("and",
              "redesign_rules_or_incentives",
              ("or", "misaligned_incentives", "metric_gaming_risk")),
        rationale="changing the rules to change behaviour, aware of how rules are gamed",
    ),

    # ── outcomes, likelihood and value ──
    FrameworkRule(
        id="expected_utility",
        label="Expected utility",
        family="Expected utility / decision theory",
        expr=("and",
              "enumerated_outcomes",
              "likelihood_of_outcomes",
              "magnitude_of_outcomes",
              "weigh_options_to_choose"),
        rationale="outcomes, their likelihood, their value, and a comparison across options",
    ),
    FrameworkRule(
        id="prospect_reference_dependence",
        label="Reference dependence",
        family="Prospect theory / behavioural",
        expr="reference_point_or_sunk_cost",
        rationale="value judged against a baseline rather than in absolute terms",
    ),
    FrameworkRule(
        id="portfolio_diversification",
        label="Diversification",
        family="Portfolio / risk",
        expr="spread_across_options",
        rationale="variance reduced by spreading rather than concentrating",
    ),
    FrameworkRule(
        id="risk_of_ruin",
        label="Downside protection",
        family="Portfolio / risk",
        expr=("and", "protect_the_downside", "likelihood_of_outcomes"),
        rationale="an unacceptable tail dominates the average case",
    ),

    # ── time ──
    FrameworkRule(
        id="intertemporal_discounting",
        label="Intertemporal tradeoff",
        family="Intertemporal discounting",
        expr="now_vs_later_tradeoff",
        rationale="present against future, or the cost of delay",
    ),
    FrameworkRule(
        id="option_value_waiting",
        label="Option value of waiting",
        family="Optimal stopping / search / real options",
        expr="value_of_waiting",
        rationale="deferring commitment is itself valuable while information accrues",
    ),
    FrameworkRule(
        id="optimal_stopping",
        label="Sequential search with a stopping rule",
        family="Optimal stopping / search / real options",
        expr=("and", "sequential_trying", "stopping_rule"),
        rationale="a sequence of alternatives plus a declared point to settle",
    ),
    FrameworkRule(
        id="explore_exploit",
        label="Explore versus exploit",
        family="Optimal stopping / search / real options",
        expr="try_new_vs_stick",
        rationale="a known workable option weighed against an unknown better one",
    ),

    # ── dynamics ──
    FrameworkRule(
        id="feedback_control",
        label="Feedback control",
        family="Feedback control",
        expr=("and", "action_outcome_loop", "monitor_and_correct", "explicit_target_level"),
        rationale="a loop, a reference level, and correction of deviation",
    ),
    FrameworkRule(
        id="self_reinforcing_dynamics",
        label="Self-reinforcing dynamics",
        family="Dynamical systems / attractor",
        expr=("and", "action_outcome_loop", "self_amplifying_spiral"),
        rationale="a loop with positive gain",
    ),
    FrameworkRule(
        id="attractor_stuck_state",
        label="Persistent state / attractor",
        family="Dynamical systems / attractor",
        expr=("and",
              "stuck_in_state",
              ("or", "action_outcome_loop", "self_amplifying_spiral")),
        rationale="a state the system returns to and cannot leave unaided",
    ),
    FrameworkRule(
        id="bifurcation_tipping",
        label="Threshold / tipping",
        family="Bifurcation / catastrophe / threshold",
        expr="critical_threshold",
        rationale="a qualitative change of regime past a point",
    ),
    FrameworkRule(
        id="path_dependence_hysteresis",
        label="Path dependence",
        family="Dynamical systems / attractor",
        expr="path_dependence",
        rationale="present options narrowed by the particular history that produced them",
    ),
    FrameworkRule(
        id="markov_state_transition",
        label="State transition",
        family="Markov / dynamic programming",
        expr="discrete_states_transitions",
        rationale="discrete stages with movement between them",
    ),

    # ── learning ──
    FrameworkRule(
        id="operant_conditioning",
        label="Reinforcement of behaviour",
        family="Reinforcement learning / conditioning",
        expr=("and",
              "behavior_maintained_by_consequences",
              ("or", "unpredictable_intermittent_reward", "remove_reinforcer_to_extinguish")),
        rationale="behaviour sustained by its payoff, and the schedule or its removal",
    ),
    FrameworkRule(
        id="prediction_error_learning",
        label="Prediction-error learning",
        family="Reinforcement learning / conditioning",
        expr="prediction_error_adjustment",
        rationale="expectations revised by the gap between expected and actual",
    ),

    # ── constraints ──
    FrameworkRule(
        id="constrained_optimization",
        label="Constrained optimisation",
        family="Constrained optimization",
        expr=("and",
              "maximize_stated_objective",
              ("or", "hard_limit_resources", "allocate_limited_resource")),
        rationale="an objective quantity against a binding limit",
    ),
    FrameworkRule(
        id="diminishing_returns",
        label="Marginal reasoning",
        family="Constrained optimization",
        expr="marginal_reasoning",
        rationale="the value of one more unit of input",
    ),
    FrameworkRule(
        id="commitment_device",
        label="Commitment device",
        family="Commitment",
        expr="self_binding_commitment",
        rationale="deliberately removing one's own future options",
    ),
)

RULES_BY_ID = {rule.id: rule for rule in RULES}
FRAMEWORK_IDS = [rule.id for rule in RULES]
UNMAPPED = "unmapped"


def _primitives_in(expr: Expr) -> set[str]:
    if isinstance(expr, str):
        return {expr}
    head, *rest = expr
    if head == "rule":
        return _primitives_in(RULES_BY_ID[rest[0]].expr)
    found: set[str] = set()
    for sub in rest:
        found |= _primitives_in(sub)
    return found


def _evaluate(expr: Expr, present: set[str], memo: dict[str, bool], stack: tuple[str, ...]) -> bool:
    if isinstance(expr, str):
        return expr in present
    head, *rest = expr
    if head == "and":
        return all(_evaluate(sub, present, memo, stack) for sub in rest)
    if head == "or":
        return any(_evaluate(sub, present, memo, stack) for sub in rest)
    if head == "not":
        return not _evaluate(rest[0], present, memo, stack)
    if head == "rule":
        target = rest[0]
        if target in memo:
            return memo[target]
        if target in stack:
            raise ValueError(f"cyclic rule reference: {' -> '.join(stack + (target,))}")
        value = _evaluate(RULES_BY_ID[target].expr, present, memo, stack + (target,))
        memo[target] = value
        return value
    raise ValueError(f"malformed expression: {expr!r}")


def _computable(expr: Expr, available: set[str]) -> bool:
    """Whether the rule could still fire using only ``available`` primitives.

    A conjunct that has been withheld makes the rule unsatisfiable, which is not
    the same as the structure being absent. Distinguishing the two keeps the
    deductive-only recomputation from reporting a spurious zero.
    """
    if isinstance(expr, str):
        return expr in available
    head, *rest = expr
    if head == "and":
        return all(_computable(sub, available) for sub in rest)
    if head == "or":
        return any(_computable(sub, available) for sub in rest)
    if head == "not":
        return True
    if head == "rule":
        return _computable(RULES_BY_ID[rest[0]].expr, available)
    raise ValueError(f"malformed expression: {expr!r}")


def computable_frameworks(available: Iterable[str]) -> list[str]:
    available_set = set(available)
    return [rule.id for rule in RULES if _computable(rule.expr, available_set)]


def apply_rules(
    present: Iterable[str],
    available: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Map one primitive vector to framework labels.

    ``available`` restricts the instrument, for the deductive-only recomputation.
    Frameworks that become unsatisfiable are returned as ``unavailable`` rather
    than as negatives.
    """
    present_set = set(present)
    available_set = set(available) if available is not None else None
    if available_set is not None:
        present_set &= available_set

    memo: dict[str, bool] = {}
    labels: list[str] = []
    unavailable: list[str] = []
    for rule in RULES:
        if available_set is not None and not _computable(rule.expr, available_set):
            unavailable.append(rule.id)
            continue
        if _evaluate(rule.expr, present_set, memo, (rule.id,)):
            labels.append(rule.id)
    return {
        "labels": labels,
        "n_labels": len(labels),
        "unmapped": not labels,
        "unavailable": unavailable,
        "families": sorted({RULES_BY_ID[label].family for label in labels}),
    }


def rule_specificity(rule: FrameworkRule) -> int:
    """How many primitives the rule requires; used as a tie-break, not as evidence."""
    return len(_primitives_in(rule.expr))


# A deterministic single-label projection of the multi-label output. It exists
# only so the unsupervised route can be scored against Stage 2A with ARI/NMI,
# which need one label per item. The multi-label output remains primary.
_PRIMARY_ORDER = sorted(
    range(len(RULES)), key=lambda i: (-rule_specificity(RULES[i]), i)
)


def primary_label(labels: Sequence[str]) -> str:
    """The most specific rule among those that fired, or ``unmapped``."""
    fired = set(labels)
    for index in _PRIMARY_ORDER:
        if RULES[index].id in fired:
            return RULES[index].id
    return UNMAPPED


def expr_to_text(expr: Expr) -> str:
    if isinstance(expr, str):
        return expr
    head, *rest = expr
    if head == "and":
        return " AND ".join(expr_to_text(sub) for sub in rest)
    if head == "or":
        return "(" + " OR ".join(expr_to_text(sub) for sub in rest) + ")"
    if head == "not":
        return "NOT " + expr_to_text(rest[0])
    if head == "rule":
        return f"<{rest[0]}>"
    raise ValueError(f"malformed expression: {expr!r}")


def mapping_table_markdown() -> str:
    lines = [
        "| framework | family | boolean rule |",
        "| --- | --- | --- |",
    ]
    for rule in RULES:
        lines.append(f"| {rule.label} | {rule.family} | `{expr_to_text(rule.expr)}` |")
    return "\n".join(lines)


def validate(known_primitives: Sequence[str]) -> list[str]:
    """Structural checks; returns a list of problems, empty when healthy."""
    problems: list[str] = []
    known = set(known_primitives)
    for rule in RULES:
        missing = _primitives_in(rule.expr) - known
        if missing:
            problems.append(f"{rule.id}: references unknown primitives {sorted(missing)}")
        try:
            _evaluate(rule.expr, set(), {}, (rule.id,))
        except ValueError as exc:
            problems.append(f"{rule.id}: {exc}")
    referenced = set()
    for rule in RULES:
        referenced |= _primitives_in(rule.expr)
    unused = known - referenced
    if unused:
        problems.append(f"primitives referenced by no rule: {sorted(unused)}")
    if len(RULES_BY_ID) != len(RULES):
        problems.append("duplicate framework ids")
    return problems


if __name__ == "__main__":
    from structural_coding.primitives import PRIMITIVES

    issues = validate(PRIMITIVES.ids)
    print(f"{len(RULES)} frameworks over {len(PRIMITIVES)} primitives")
    if issues:
        print("PROBLEMS")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("validation: OK")

    deductive_ids = PRIMITIVES.deductive_only().ids
    still = computable_frameworks(deductive_ids)
    lost = [fid for fid in FRAMEWORK_IDS if fid not in still]
    print(f"\ncomputable on the deductive-only subset: {len(still)}/{len(RULES)}")
    print(f"lost when prior-contaminated primitives are withheld: {lost}")
    print()
    print(mapping_table_markdown())
