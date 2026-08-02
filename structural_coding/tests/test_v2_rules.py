"""Executable contracts for the four-layer v2 rule engine."""

from __future__ import annotations

import unittest

from structural_coding.v2.catalog import PRIMITIVES
from structural_coding.v2.engine import (
    compose_mechanisms,
    evaluate_expr,
    evaluate_item,
)
from structural_coding.v2.rules import ALL, P
from structural_coding.v2.types import (
    MatchStatus,
    PrimitiveResult,
    TruthValue,
)
from structural_coding.v2.validate import validate_all


ALL_PRIMITIVE_IDS = tuple(primitive.id for primitive in PRIMITIVES)


def primitive_vector(
    present: set[str] | frozenset[str] = frozenset(),
    unknown: set[str] | frozenset[str] = frozenset(),
) -> dict[str, TruthValue]:
    values = {
        primitive_id: TruthValue.ABSENT
        for primitive_id in ALL_PRIMITIVE_IDS
    }
    for primitive_id in present:
        values[primitive_id] = TruthValue.PRESENT
    for primitive_id in unknown:
        values[primitive_id] = TruthValue.UNKNOWN
    return values


SINGLE_PROBE_REPAIR_CASES = (
    (
        "minimax_worst_case",
        {"least_favorable_other_action_considered"},
        {
            "multiple_parties_present",
            "party_aim_stated",
            "outcome_depends_on_other_action",
            "least_favorable_other_action_considered",
            "floor_protection_prioritized",
        },
    ),
    (
        "prospect_reference_dependence",
        {"evaluation_baseline_stated", "outcome_value_assessed"},
        {"evaluation_baseline_stated", "gain_loss_asymmetry_stated"},
    ),
    (
        "portfolio_diversification",
        {"exposure_spread_across_options", "outcome_likelihood_assessed"},
        {
            "exposure_spread_across_options",
            "outcome_likelihood_assessed",
            "option_outcomes_not_perfectly_coupled",
        },
    ),
    (
        "intertemporal_discounting",
        {"outcomes_at_different_times_compared", "alternatives_compared"},
        {
            "outcomes_at_different_times_compared",
            "alternatives_compared",
            "time_changes_subjective_value",
        },
    ),
    (
        "option_value_waiting",
        {"information_expected_later", "irreversible_commitment_present"},
        {
            "information_expected_later",
            "irreversible_commitment_present",
            "commitment_deferred_until_information",
        },
    ),
    (
        "explore_exploit",
        {"opportunities_split_between_new_and_known"},
        {
            "opportunities_split_between_new_and_known",
            "resource_allocated_across_uses",
        },
    ),
    (
        "bifurcation_tipping",
        {"threshold_causes_qualitative_change"},
        {
            "threshold_causes_qualitative_change",
            "external_parameter_changes_regime_stability",
        },
    ),
    (
        "path_dependence_hysteresis",
        {"past_sequence_limits_current_options"},
        {
            "past_sequence_limits_current_options",
            "same_conditions_different_state_due_to_history",
        },
    ),
    (
        "markov_state_transition",
        {"state_transition_described"},
        {
            "state_transition_described",
            "earlier_history_irrelevant_given_current_state",
        },
    ),
    (
        "prediction_error_learning",
        {"expected_actual_gap_identified"},
        {
            "expected_actual_gap_identified",
            "belief_revision_condition",
        },
    ),
    (
        "diminishing_returns",
        {"incremental_effect_of_extra_input"},
        {
            "incremental_effect_of_extra_input",
            "incremental_benefit_declines",
        },
    ),
    (
        "commitment_device",
        {
            "future_options_deliberately_restricted",
            "irreversible_commitment_present",
        },
        {
            "future_self_expected_to_deviate",
            "future_options_deliberately_restricted",
            "irreversible_commitment_present",
        },
    ),
)


class ThreeValuedLogicTests(unittest.TestCase):
    def test_and_truth_table_keeps_unknown_distinct(self) -> None:
        expr = ALL(P("a"), P("b"))
        self.assertIs(
            evaluate_expr(
                expr,
                {"a": TruthValue.PRESENT, "b": TruthValue.UNKNOWN},
                expected_layer="primitive",
            ).value,
            TruthValue.UNKNOWN,
        )
        self.assertIs(
            evaluate_expr(
                expr,
                {"a": TruthValue.ABSENT, "b": TruthValue.UNKNOWN},
                expected_layer="primitive",
            ).value,
            TruthValue.ABSENT,
        )

    def test_missing_required_evidence_is_not_negative(self) -> None:
        present = {
            "hidden_private_attribute",
            "mutually_exclusive_hypotheses",
            "evidence_discriminates_hypotheses",
            "belief_revision_condition",
        }
        results = compose_mechanisms(
            primitive_vector(
                present,
                unknown={"specific_evidence_obtainable"},
            )
        )
        self.assertIs(
            results["m01_hidden_evidence_revision"].status,
            MatchStatus.UNAVAILABLE,
        )
        bundle = evaluate_item(
            primitive_vector(
                present,
                unknown={"specific_evidence_obtainable"},
            )
        )
        self.assertIs(
            bundle.frameworks["bayesian_inference"].status,
            MatchStatus.UNAVAILABLE,
        )

    def test_cue_mechanism_cannot_become_strict_framework(self) -> None:
        bundle = evaluate_item(
            primitive_vector(
                {
                    "multiple_parties_present",
                    "party_aim_stated",
                    "outcome_depends_on_other_action",
                    "action_prompts_other_response",
                    "response_to_action_predicted",
                }
            )
        )
        self.assertIs(
            bundle.frameworks["nash_equilibrium"].status,
            MatchStatus.CUE,
        )
        self.assertNotIn("nash_equilibrium", bundle.strict_labels)


class SingleProbeRepairTests(unittest.TestCase):
    def test_all_twelve_legacy_single_probe_exits_are_repaired(self) -> None:
        self.assertEqual(len(SINGLE_PROBE_REPAIR_CASES), 12)
        for framework_id, cue_ids, strict_ids in SINGLE_PROBE_REPAIR_CASES:
            with self.subTest(framework=framework_id, level="cue"):
                cue_result = evaluate_item(
                    primitive_vector(set(cue_ids))
                ).frameworks[framework_id]
                self.assertIs(cue_result.status, MatchStatus.CUE)
            with self.subTest(framework=framework_id, level="strict"):
                strict_result = evaluate_item(
                    primitive_vector(set(strict_ids))
                ).frameworks[framework_id]
                self.assertIs(strict_result.status, MatchStatus.STRICT)

    def test_sunk_cost_correction_does_not_trigger_reference_dependence(self) -> None:
        bundle = evaluate_item(
            primitive_vector(
                {
                    "irrecoverable_past_cost_treated_irrelevant",
                    "alternatives_compared",
                }
            )
        )
        self.assertIs(
            bundle.mechanisms["c08_sunk_cost_correction"].status,
            MatchStatus.STRICT,
        )
        self.assertIs(
            bundle.frameworks["prospect_reference_dependence"].status,
            MatchStatus.NOT_DETECTED,
        )

    def test_response_prediction_is_not_equilibrium(self) -> None:
        bundle = evaluate_item(
            primitive_vector(
                {
                    "multiple_parties_present",
                    "party_aim_stated",
                    "outcome_depends_on_other_action",
                    "action_prompts_other_response",
                    "response_to_action_predicted",
                }
            )
        )
        self.assertIs(
            bundle.mechanisms["m09_response_contingency"].status,
            MatchStatus.STRICT,
        )
        self.assertIs(
            bundle.frameworks["nash_equilibrium"].status,
            MatchStatus.CUE,
        )


class EvidenceAndContextTests(unittest.TestCase):
    def test_information_asymmetry_is_context_not_label(self) -> None:
        bundle = evaluate_item(
            primitive_vector(
                {
                    "information_gap_between_parties",
                    "information_gap_explicitly_unresolved",
                }
            )
        )
        self.assertIs(
            bundle.frameworks["information_asymmetry_bare"].status,
            MatchStatus.STRICT,
        )
        self.assertIn("information_asymmetry_bare", bundle.context)
        self.assertNotIn("information_asymmetry_bare", bundle.strict_labels)
        self.assertNotIn("information_asymmetry_bare", bundle.cue_labels)

    def test_evidence_chain_is_structured_to_quote(self) -> None:
        values: dict[str, object] = primitive_vector()
        values["evaluation_baseline_stated"] = PrimitiveResult(
            primitive_id="evaluation_baseline_stated",
            value=TruthValue.PRESENT,
            quote="以目前收入为基准",
            quote_status="strict",
            source="test",
        )
        values["gain_loss_asymmetry_stated"] = PrimitiveResult(
            primitive_id="gain_loss_asymmetry_stated",
            value=TruthValue.PRESENT,
            quote="失去同样金额带来的痛苦更大",
            quote_status="strict",
            source="test",
        )
        bundle = evaluate_item(values)
        chain = bundle.evidence_chains["prospect_reference_dependence"]
        self.assertEqual(chain.framework_id, "prospect_reference_dependence")
        primitive_links = chain.mechanisms[0].primitives
        self.assertEqual(
            {link.primitive_id for link in primitive_links},
            {
                "evaluation_baseline_stated",
                "gain_loss_asymmetry_stated",
            },
        )
        self.assertTrue(all(link.quote for link in primitive_links))


class ValidatorTests(unittest.TestCase):
    def test_full_rule_contract(self) -> None:
        self.assertEqual(validate_all(), ())


if __name__ == "__main__":
    unittest.main()
