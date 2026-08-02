"""Documentation-only relationships between v1 probes and v2 atoms.

This module is deliberately *not* a data migration utility.  Even a simple
rename may have a narrower v2 inclusion boundary, while a v1 compound ``True``
cannot identify which of several v2 atoms was present.  Every v2 profile must
therefore be re-extracted from the source text.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from structural_coding.v2.catalog import PRIMITIVES_BY_ID


AUTO_BACKFILL_SUPPORTED = False
RELATION_VALUES = frozenset({"renamed", "split", "retired", "narrower", "broader"})


@dataclass(frozen=True)
class LegacyRelation:
    legacy_id: str
    v2_primitive_ids: tuple[str, ...]
    relation: str
    note: str
    safe_to_backfill: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "v2_primitive_ids", tuple(self.v2_primitive_ids))
        if self.safe_to_backfill:
            raise ValueError("v1 truth values must never be auto-backfilled into v2")


def _r(
    legacy_id: str,
    targets: Sequence[str],
    relation: str,
    note: str,
) -> LegacyRelation:
    return LegacyRelation(legacy_id, tuple(targets), relation, note)


V1_PRIMITIVE_IDS: tuple[str, ...] = (
    "multiple_agents_own_goals",
    "payoff_interdependence",
    "anticipate_other_response",
    "mutual_stability_or_deadlock",
    "repeated_interaction_reputation",
    "dividing_a_surplus",
    "worst_case_guarding",
    "acts_on_behalf_of_other",
    "misaligned_incentives",
    "effort_or_type_unverifiable",
    "redesign_rules_or_incentives",
    "metric_gaming_risk",
    "unobservable_state",
    "competing_explanations",
    "new_observation_available",
    "observation_discriminates",
    "revise_judgment_on_evidence",
    "noise_vs_true_pattern",
    "knowledge_gap_between_parties",
    "self_action_visible",
    "action_costly_hard_to_fake",
    "other_infers_from_action",
    "elicit_other_to_reveal",
    "spread_through_many_people",
    "enumerated_outcomes",
    "likelihood_of_outcomes",
    "magnitude_of_outcomes",
    "weigh_options_to_choose",
    "reference_point_or_sunk_cost",
    "spread_across_options",
    "protect_the_downside",
    "now_vs_later_tradeoff",
    "value_of_waiting",
    "stopping_rule",
    "sequential_trying",
    "try_new_vs_stick",
    "action_outcome_loop",
    "self_amplifying_spiral",
    "monitor_and_correct",
    "explicit_target_level",
    "critical_threshold",
    "stuck_in_state",
    "path_dependence",
    "discrete_states_transitions",
    "behavior_maintained_by_consequences",
    "unpredictable_intermittent_reward",
    "remove_reinforcer_to_extinguish",
    "prediction_error_adjustment",
    "self_binding_commitment",
    "hard_limit_resources",
    "allocate_limited_resource",
    "maximize_stated_objective",
    "marginal_reasoning",
)


LEGACY_RELATIONS: tuple[LegacyRelation, ...] = (
    _r("multiple_agents_own_goals",
       ("multiple_parties_present", "party_aim_stated"), "split",
       "Presence of multiple parties and attribution of aims are separate v2 facts."),
    _r("payoff_interdependence",
       ("outcome_depends_on_other_action",), "narrower",
       "v2 requires an action-to-outcome dependency, not mere emotional influence."),
    _r("anticipate_other_response",
       ("response_to_action_predicted",), "narrower",
       "v2 requires a response to a specific contemplated action."),
    _r("mutual_stability_or_deadlock",
       ("multiple_parties_present", "outcome_depends_on_other_action",
       "unilateral_change_not_beneficial"), "retired",
       "Stability/deadlock is composed at the mechanism layer."),
    _r("repeated_interaction_reputation",
       ("interaction_expected_to_recur", "present_action_changes_future_treatment"),
       "split", "Recurrence and future treatment are independently coded."),
    _r("dividing_a_surplus",
       ("divisible_stake_identified", "outside_option_available"), "split",
       "A divisible stake does not itself establish an outside option."),
    _r("worst_case_guarding",
       ("least_favorable_other_action_considered", "minimum_acceptable_outcome_stated",
        "floor_protection_prioritized"), "retired",
       "Worst-case policy is prior-informed and composed above the atomic layer."),
    _r("acts_on_behalf_of_other",
       ("one_party_acts_for_another",), "narrower",
       "The v2 boundary requires actual delegated action."),
    _r("misaligned_incentives",
       ("parties_interests_diverge",), "narrower",
       "v2 records explicitly divergent interests without assuming an incentive model."),
    _r("effort_or_type_unverifiable",
       ("hidden_action_or_effort", "hidden_private_attribute"), "split",
       "Hidden action and hidden attribute are different information structures."),
    _r("redesign_rules_or_incentives",
       ("rules_of_interaction_changed", "action_consequences_changed"), "split",
       "Changing permissions and changing consequences are independently coded."),
    _r("metric_gaming_risk",
       ("proxy_measure_differs_from_underlying_goal", "behavior_redirected_to_proxy"),
       "retired", "Proxy divergence and redirected behaviour form the mechanism."),
    _r("unobservable_state",
       ("hidden_private_attribute", "hidden_action_or_effort", "hidden_external_condition"),
       "split", "The over-broad hidden-state parent is no longer an extracted feature."),
    _r("competing_explanations",
       ("mutually_exclusive_hypotheses",), "narrower",
       "v2 explicitly requires mutually exclusive explanations."),
    _r("new_observation_available",
       ("specific_evidence_obtainable",), "narrower",
       "v2 requires a named observation, record, answer, or test result."),
    _r("observation_discriminates",
       ("evidence_discriminates_hypotheses",), "narrower",
       "v2 requires a stated link from alternative hypotheses to different evidence."),
    _r("revise_judgment_on_evidence",
       ("belief_revision_condition",), "narrower",
       "v2 requires a stated evidence-conditioned revision."),
    _r("noise_vs_true_pattern",
       ("single_case_vs_repeated_pattern",), "narrower",
       "v2 codes the observable contrast without importing a signal model."),
    _r("knowledge_gap_between_parties",
       ("information_gap_between_parties",), "narrower",
       "v2 requires a relevant fact known by one party and not the other."),
    _r("self_action_visible",
       ("action_observable_to_other",), "narrower",
       "v2 requires visibility to a relevant other party."),
    _r("action_costly_hard_to_fake",
       ("action_has_nontrivial_cost", "action_hard_to_imitate"), "split",
       "Cost and difficulty of imitation are not interchangeable."),
    _r("other_infers_from_action",
       ("observer_infers_from_action",), "narrower",
       "v2 requires the inferred content to be stated."),
    _r("elicit_other_to_reveal",
       ("action_prompts_other_response", "specific_evidence_obtainable",
        "evidence_discriminates_hypotheses"), "retired",
       "Designed disclosure is composed from an eliciting action and diagnostic evidence."),
    _r("spread_through_many_people",
       ("multi_step_information_transmission", "observed_others_behavior_influences_own"),
       "split", "Transmission and behavioural imitation are separate."),
    _r("enumerated_outcomes",
       ("multiple_distinct_outcomes",), "narrower",
       "v2 retains only genuinely distinct consequences."),
    _r("likelihood_of_outcomes",
       ("outcome_likelihood_assessed",), "narrower",
       "v2 still requires an explicit qualitative or quantitative likelihood judgment."),
    _r("magnitude_of_outcomes",
       ("outcome_value_assessed",), "narrower",
       "v2 requires value, harm, cost, or severity to be assessed."),
    _r("weigh_options_to_choose",
       ("alternatives_compared",), "narrower",
       "Comparison is atomic; selecting a winner is not bundled into the probe."),
    _r("reference_point_or_sunk_cost",
       ("evaluation_baseline_stated", "gain_loss_asymmetry_stated",
        "irrecoverable_past_cost_treated_irrelevant"), "split",
       "Baseline, asymmetric valuation, and irrecoverable cost are distinct."),
    _r("spread_across_options",
       ("exposure_spread_across_options", "option_outcomes_not_perfectly_coupled"),
       "narrower", "Formal risk spreading also requires outcomes not to move perfectly together."),
    _r("protect_the_downside",
       ("minimum_acceptable_outcome_stated", "floor_protection_prioritized"),
       "split", "Naming a floor and prioritising it are independent facts."),
    _r("now_vs_later_tradeoff",
       ("outcomes_at_different_times_compared", "time_changes_subjective_value"),
       "split", "Timing comparison and time-based valuation are separated."),
    _r("value_of_waiting",
       ("information_expected_later", "irreversible_commitment_present",
        "commitment_deferred_until_information"), "retired",
       "Waiting value is composed from later information and delayed commitment."),
    _r("stopping_rule",
       ("stopping_condition_stated",), "narrower",
       "v2 requires a concrete deadline or condition."),
    _r("sequential_trying",
       ("ordered_action_sequence",), "narrower",
       "v2 requires an explicit order rather than a list of attempts."),
    _r("try_new_vs_stick",
       ("opportunities_split_between_new_and_known",), "retired",
       "The prior probe captures explicit allocation between new and known options."),
    _r("action_outcome_loop",
       ("action_changes_later_outcome", "outcome_changes_next_action"),
       "retired", "The two directed links are extracted separately."),
    _r("self_amplifying_spiral",
       ("action_changes_later_outcome", "outcome_changes_next_action",
        "change_amplifies_further_change"), "retired",
       "Amplification is composed with the two feedback links."),
    _r("monitor_and_correct",
       ("repeated_monitoring", "correction_triggered_by_deviation"), "split",
       "Monitoring and correction are separate operations."),
    _r("explicit_target_level",
       ("minimum_acceptable_outcome_stated", "objective_direction_stated"), "split",
       "A safety floor and a directed objective have different functions."),
    _r("critical_threshold",
       ("threshold_causes_qualitative_change", "external_parameter_changes_regime_stability"),
       "split", "A threshold observation does not itself establish a stability change."),
    _r("stuck_in_state",
       ("state_persists_without_intervention", "state_returns_after_small_disturbance"),
       "narrower", "Persistence and return after disturbance are distinguished."),
    _r("path_dependence",
       ("past_sequence_limits_current_options",
        "same_conditions_different_state_due_to_history"), "split",
       "Historical constraint and history-dependent state are separately tested."),
    _r("discrete_states_transitions",
       ("state_transition_described", "earlier_history_irrelevant_given_current_state"),
       "narrower", "A state transition alone does not establish irrelevance of earlier history."),
    _r("behavior_maintained_by_consequences",
       ("consequence_changes_behavior_recurrence",), "narrower",
       "v2 requires an explicit consequence-to-recurrence relation."),
    _r("unpredictable_intermittent_reward",
       ("consequence_intermittent", "consequence_unpredictable"), "split",
       "Intermittence and unpredictability are independent properties."),
    _r("remove_reinforcer_to_extinguish",
       ("consequence_removal_reduces_behavior",), "narrower",
       "v2 requires both removal and a predicted reduction in recurrence."),
    _r("prediction_error_adjustment",
       ("expected_actual_gap_identified", "belief_revision_condition"), "retired",
       "The discrepancy and the revision are extracted separately."),
    _r("self_binding_commitment",
       ("future_options_deliberately_restricted", "future_self_expected_to_deviate"),
       "retired", "Restriction is Core; expected future deviation is prior-informed."),
    _r("hard_limit_resources",
       ("hard_resource_limit",), "narrower",
       "v2 requires a definite resource ceiling."),
    _r("allocate_limited_resource",
       ("resource_allocated_across_uses",), "narrower",
       "v2 requires an actually limited resource and multiple uses."),
    _r("maximize_stated_objective",
       ("objective_direction_stated",), "narrower",
       "v2 records the direction of a named quantity without assuming optimality."),
    _r("marginal_reasoning",
       ("incremental_effect_of_extra_input", "incremental_benefit_declines"), "split",
       "Incremental comparison does not itself imply declining added benefit."),
)

LEGACY_RELATIONS_BY_ID: Mapping[str, LegacyRelation] = MappingProxyType(
    {relation.legacy_id: relation for relation in LEGACY_RELATIONS}
)


def validate_compatibility_table() -> tuple[str, ...]:
    problems: list[str] = []
    if len(V1_PRIMITIVE_IDS) != 53:
        problems.append(f"expected 53 frozen v1 IDs, found {len(V1_PRIMITIVE_IDS)}")
    if len(set(V1_PRIMITIVE_IDS)) != len(V1_PRIMITIVE_IDS):
        problems.append("V1_PRIMITIVE_IDS contains duplicates")
    if set(LEGACY_RELATIONS_BY_ID) != set(V1_PRIMITIVE_IDS):
        missing = set(V1_PRIMITIVE_IDS) - set(LEGACY_RELATIONS_BY_ID)
        extra = set(LEGACY_RELATIONS_BY_ID) - set(V1_PRIMITIVE_IDS)
        problems.append(f"compatibility coverage mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
    for relation in LEGACY_RELATIONS:
        if relation.relation not in RELATION_VALUES:
            problems.append(
                f"{relation.legacy_id}: unknown relation {relation.relation!r}"
            )
        unknown = set(relation.v2_primitive_ids) - set(PRIMITIVES_BY_ID)
        if unknown:
            problems.append(f"{relation.legacy_id}: unknown v2 targets {sorted(unknown)}")
        if relation.safe_to_backfill:
            problems.append(f"{relation.legacy_id}: automatic backfill must remain disabled")
    return tuple(problems)


_IMPORT_PROBLEMS = validate_compatibility_table()
if _IMPORT_PROBLEMS:
    raise RuntimeError("invalid v1 compatibility table:\n- " + "\n- ".join(_IMPORT_PROBLEMS))


__all__ = [
    "AUTO_BACKFILL_SUPPORTED",
    "LEGACY_RELATIONS",
    "LEGACY_RELATIONS_BY_ID",
    "LegacyRelation",
    "RELATION_VALUES",
    "V1_PRIMITIVE_IDS",
    "validate_compatibility_table",
]
