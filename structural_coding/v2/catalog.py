"""Frozen v2 primitive catalogue and extraction profiles.

The catalogue has three disjoint tiers:

* 64 ``core`` probes used for the headline full-corpus extraction;
* 17 ``extension`` probes evaluated only on the development sample;
* 13 ``prior`` probes used only in explicitly prior-informed sensitivity runs.

Tier controls *where a probe is run*.  Provenance records *where it came from*.
They are deliberately separate fields.

Probes ask whether a text *does* something, never whether it *states the
proposition* a framework is defined by, and they accept the structure in any
grammatical voice — described, warned against, or prescribed.

Both rules were forced by dev-set pilots, and the wording was revised exactly
twice before being frozen:

* rev 1 (2.1.0) rewrote 16 probes that had been phrased as explicit theoretical
  claims and never fired once in 60 documents; that alone made 12 of the 31
  frameworks unsatisfiable at strict.  Nine of the 16 revived, and blocked
  frameworks fell to 8, with no sign of over-detection (22.0 to 22.7 claims per
  document).
* rev 2 (2.2.0) rewrote the 5 probes that were still load-bearing, because the
  residual failure was grammatical: advice states these structures as warnings
  or instructions, while the probes demanded a description.

Iteration stopped there by prior commitment.  Continuing to reword until a
framework lights up would fit the instrument to a wanted result, so any probe
still silent after rev 2 is reported as a limitation rather than tuned again.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import re
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from structural_coding.v2.types import Group, PrimitiveDef, Profile


CATALOG_VERSION = "2.2.0"
INTRODUCED_IN = "structural-coding-v2"
INSTRUMENT_ID = "four-layer-94@1.2.0"

SKELETONS: Mapping[str, str] = MappingProxyType({
    "agents": "who can act, whose aims matter, and how the parties relate",
    "information": "what is known, hidden, observable, or learnable",
    "actions": "what can be done and what properties those actions have",
    "outcomes": "what may follow and how those consequences are compared",
    "dynamics": "how actions, states, and consequences unfold over time",
    "constraints": "what limits the feasible choices or objectives",
})

TIER_VALUES = ("core", "extension", "prior")
PROVENANCE_VALUES = ("deductive", "inductive", "both", "prior_only")


GROUPS: tuple[Group, ...] = (
    Group("actor_structure", "Actor structure", "Parties, aims, authority, and dependence."),
    Group("strategic_relations", "Strategic relations", "How one party's choice bears on another."),
    Group("hidden_information", "Hidden information", "Facts, attributes, or actions not directly known."),
    Group("evidence_revision", "Evidence and revision", "Obtaining, assessing, and using observations."),
    Group("information_flow", "Information flow", "Information moving between parties or through groups."),
    Group("action_space", "Action space", "Available, feasible, reversible, or self-restricting actions."),
    Group("observable_action", "Observable action", "Actions that are seen and interpreted by others."),
    Group("intervention_design", "Intervention design", "Changing rules, consequences, or elicited responses."),
    Group("outcome_assessment", "Outcome assessment", "Possible consequences, likelihood, and magnitude."),
    Group("valuation_choice", "Valuation and choice", "Baselines, floors, objectives, and comparisons."),
    Group("allocation_distribution", "Allocation and distribution", "Dividing stakes, exposure, and consequences."),
    Group("time_sequence", "Time and sequence", "Timing, waiting, stopping, and ordered attempts."),
    Group("causal_dynamics", "Causal dynamics", "Feedback, thresholds, persistence, and state changes."),
    Group("learning_repetition", "Learning and repetition", "Recurring interaction and consequence-shaped behaviour."),
    Group("feasibility_constraints", "Feasibility constraints", "Resources, rules, prerequisites, and control."),
    Group("objective_allocation", "Objectives and allocation", "Allocating scarce inputs toward explicit aims."),
)
GROUPS_BY_ID: Mapping[str, Group] = MappingProxyType({group.id: group for group in GROUPS})


def _p(
    id: str,
    label: str,
    question: str,
    primary_skeleton: str,
    group_id: str,
    *,
    tier: str = "core",
    provenance: str | None = None,
    related_skeletons: Sequence[str] = (),
    legacy_aliases: Sequence[str] = (),
    positive: str,
    negative: str,
) -> PrimitiveDef:
    """Compact constructor that still fills every extractor guidance field."""

    if provenance is None:
        provenance = "prior_only" if tier == "prior" else "deductive"
    return PrimitiveDef(
        id=id,
        label=label,
        question=question,
        primary_skeleton=primary_skeleton,
        related_skeletons=tuple(related_skeletons),
        group_id=group_id,
        provenance=provenance,
        tier=tier,
        introduced_in=INTRODUCED_IN,
        legacy_aliases=tuple(legacy_aliases),
        includes=positive,
        excludes=negative,
        minimal_positive=positive,
        near_miss_negative=negative,
    )


# ---------------------------------------------------------------------------
# Core instrument: 64 atomic probes
# ---------------------------------------------------------------------------

CORE_PRIMITIVES: tuple[PrimitiveDef, ...] = (
    # agents — 8
    _p(
        "multiple_parties_present", "Multiple relevant parties",
        "Does the text treat at least two people, groups, or institutions as parties who can act or be affected?",
        "agents", "actor_structure", legacy_aliases=("multiple_agents_own_goals",),
        positive="A worker and an employer can each act in the situation.",
        negative="A friend is mentioned only as background and has no role in the decision.",
    ),
    _p(
        "party_aim_stated", "Party aim stated",
        "Does the text state something that a party wants to achieve or avoid?",
        "agents", "actor_structure", legacy_aliases=("multiple_agents_own_goals",),
        positive="The employee wants predictable hours.",
        negative="The employee is mentioned, but no aim or interest is stated.",
    ),
    _p(
        "outcome_depends_on_other_action", "Outcome depends on another's action",
        "Does the text say that how one party fares depends on what another party chooses to do?",
        "agents", "strategic_relations", related_skeletons=("outcomes",),
        legacy_aliases=("payoff_interdependence",),
        positive="Whether you keep the role depends on whether the manager renews it.",
        negative="Both people are unhappy, but neither person's choice changes the other's result.",
    ),
    _p(
        "parties_interests_diverge", "Parties' interests diverge",
        "Does the text state that two parties' aims or interests pull in different directions?",
        "agents", "strategic_relations", legacy_aliases=("misaligned_incentives",),
        positive="The seller benefits from a quick sale while the buyer needs a careful inspection.",
        negative="The parties disagree about wording but want the same substantive result.",
    ),
    _p(
        "one_party_acts_for_another", "One party acts for another",
        "Does the text describe one party acting, deciding, or working on another party's behalf?",
        "agents", "actor_structure", related_skeletons=("actions",),
        legacy_aliases=("acts_on_behalf_of_other",),
        positive="A contractor manages the project for the client.",
        negative="A colleague gives informal advice but has no delegated task.",
    ),
    _p(
        "outside_option_available", "Outside option available",
        "Does the text identify what a party could do or receive by refusing, leaving, or choosing an alternative?",
        "agents", "strategic_relations", related_skeletons=("actions", "outcomes"),
        legacy_aliases=("dividing_a_surplus",),
        positive="If the offer is rejected, she can remain in her current job.",
        negative="The text says she can reject the offer but gives no alternative course or result.",
    ),
    _p(
        "third_party_affected", "Third party affected",
        "Does the text identify someone beyond the direct decision makers who would be affected by the result?",
        "agents", "actor_structure", related_skeletons=("outcomes",),
        positive="The schedule choice would also affect the children.",
        negative="Only the two people making the agreement are discussed.",
    ),
    _p(
        "unilateral_change_not_beneficial", "No beneficial unilateral change",
        "Does the text say that one side acting on its own cannot change the situation?",
        "agents", "strategic_relations", related_skeletons=("outcomes",),
        legacy_aliases=("mutual_stability_or_deadlock",),
        positive=(
            "Stated as a fact, a warning or advice: nothing will shift while you are "
            "the only one trying, and neither of you gains by giving ground first."
        ),
        negative="One side has simply not acted yet, and acting alone is expected to help.",
    ),

    # information — 10
    _p(
        "hidden_private_attribute", "Hidden private attribute",
        "Does the text identify a person's intention, preference, ability, or enduring quality that cannot be observed directly?",
        "information", "hidden_information", related_skeletons=("agents",),
        legacy_aliases=("unobservable_state", "effort_or_type_unverifiable"),
        positive="You cannot directly know whether the applicant is dependable.",
        negative="You can see what the applicant did, but the future outcome is uncertain.",
    ),
    _p(
        "hidden_action_or_effort", "Hidden action or effort",
        "Does the text say there is no way to tell what another person actually did, or how much they really tried?",
        "information", "hidden_information", related_skeletons=("actions", "agents"),
        legacy_aliases=("effort_or_type_unverifiable",),
        positive="You have no way to tell whether he is really making an effort or only saying so.",
        negative="What he did is known; only whether it will work out is uncertain.",
    ),
    _p(
        "hidden_external_condition", "Hidden external condition",
        "Does the text identify a current external fact or condition that cannot be observed directly?",
        "information", "hidden_information", legacy_aliases=("unobservable_state",),
        positive="The equipment may already contain an unseen fault.",
        negative="The equipment is working now, but it might fail next year.",
    ),
    _p(
        "information_gap_between_parties", "Information gap between parties",
        "Does the text state that one party knows something relevant that another party does not?",
        "information", "hidden_information", related_skeletons=("agents",),
        legacy_aliases=("knowledge_gap_between_parties",),
        positive="The seller knows the repair history but the buyer does not.",
        negative="Both parties are equally uncertain about future demand.",
    ),
    _p(
        "mutually_exclusive_hypotheses", "Mutually exclusive hypotheses",
        "Does the text give two or more explanations that cannot all be true at the same time?",
        "information", "evidence_revision", legacy_aliases=("competing_explanations",),
        positive="Either the message was never sent, or it was sent and ignored.",
        negative="Stress and lack of sleep may both contribute.",
    ),
    _p(
        "specific_evidence_obtainable", "Specific evidence obtainable",
        "Does the text identify a particular observation, record, answer, or test result that could be obtained?",
        "information", "evidence_revision", related_skeletons=("actions",),
        legacy_aliases=("new_observation_available",),
        positive="Check the last three invoices for late fees.",
        negative="Gather more information, with no indication of what to look for.",
    ),
    _p(
        "evidence_discriminates_hypotheses", "Evidence discriminates hypotheses",
        "Does the text explain that the evidence would look different depending on which explanation is true?",
        "information", "evidence_revision", legacy_aliases=("observation_discriminates",),
        positive="If access failed, the log will show an error; if it was ignored, it will show delivery.",
        negative="The text recommends checking the log but does not connect results to explanations.",
    ),
    _p(
        "belief_revision_condition", "Belief revision condition",
        "Does the text state what evidence should cause the reader to change an assessment or confidence level?",
        "information", "evidence_revision", legacy_aliases=("revise_judgment_on_evidence",),
        positive="If two more deadlines are missed, treat the delay as a stable pattern.",
        negative="Watch what happens, with no statement about how the judgment should change.",
    ),
    _p(
        "single_case_vs_repeated_pattern", "Single case versus repeated pattern",
        "Does the text distinguish a one-off observation from a pattern supported by repeated observations?",
        "information", "evidence_revision", legacy_aliases=("noise_vs_true_pattern",),
        positive="One bad week may be random; repeated misses over three months are more informative.",
        negative="The text calls one event a pattern without discussing repetition or fluctuation.",
    ),
    _p(
        "multi_step_information_transmission", "Multi-step information transmission",
        "Does the text expect something told to one person to become known to further people beyond them?",
        "information", "information_flow", related_skeletons=("agents",),
        legacy_aliases=("spread_through_many_people",),
        positive="What you tell one colleague will reach your manager and then the rest of the team.",
        negative="One person is told, and the text does not suggest it travels further.",
    ),

    # actions — 11
    _p(
        "alternative_actions_identified", "Alternative actions identified",
        "Does the text name at least two different actions that could be taken?",
        "actions", "action_space",
        positive="You could renegotiate the hours or look for another role.",
        negative="Two possible outcomes are named, but only one action is available.",
    ),
    _p(
        "action_feasibility_assessed", "Action feasibility assessed",
        "Does the text assess whether a proposed action can actually be carried out?",
        "actions", "action_space", related_skeletons=("constraints",),
        positive="Confirm that the licence permits remote work before choosing it.",
        negative="The action is recommended without considering whether it is possible.",
    ),
    _p(
        "action_observable_to_other", "Action observable to another",
        "Does the text state that another party can see or reliably notice a proposed action?",
        "actions", "observable_action", related_skeletons=("information", "agents"),
        legacy_aliases=("self_action_visible",),
        positive="The employer will see that you declined the revised contract.",
        negative="Private journalling is recommended and no one else sees it.",
    ),
    _p(
        "action_has_nontrivial_cost", "Action has non-trivial cost",
        "Does the text state that an action requires meaningful time, money, effort, risk, or sacrifice?",
        "actions", "observable_action", related_skeletons=("constraints",),
        legacy_aliases=("action_costly_hard_to_fake",),
        positive="Completing the certification takes six months and substantial fees.",
        negative="The action is described as convincing but no real cost is identified.",
    ),
    _p(
        "action_hard_to_imitate", "Action hard to imitate",
        "Does the text state that someone lacking the relevant quality would find the action difficult to copy?",
        "actions", "observable_action", related_skeletons=("information",),
        legacy_aliases=("action_costly_hard_to_fake",),
        positive="Someone without the skill could not consistently produce that work sample.",
        negative="The action is expensive, but anyone willing to pay could copy it.",
    ),
    _p(
        "observer_infers_from_action", "Observer infers from action",
        "Does the text state what another party would conclude after observing an action?",
        "actions", "observable_action", related_skeletons=("information", "agents"),
        legacy_aliases=("other_infers_from_action",),
        positive="They may read your early payment as evidence that you are committed.",
        negative="They will notice the payment, but no conclusion is described.",
    ),
    _p(
        "action_prompts_other_response", "Action prompts another's response",
        "Does the text propose an action intended to make another party respond in an observable way?",
        "actions", "intervention_design", related_skeletons=("agents", "information"),
        legacy_aliases=("elicit_other_to_reveal",),
        positive="Offer a small trial and observe whether the partner accepts its terms.",
        negative="Ask yourself what the partner might want without prompting any response.",
    ),
    _p(
        "rules_of_interaction_changed", "Rules of interaction changed",
        "Does the text recommend changing a contract, process, permission, or rule governing what parties may do?",
        "actions", "intervention_design", related_skeletons=("constraints", "agents"),
        legacy_aliases=("redesign_rules_or_incentives",),
        positive="Rewrite the approval process so two signatures are required.",
        negative="Ask people to follow the existing process more carefully.",
    ),
    _p(
        "action_consequences_changed", "Consequences of action changed",
        "Does the text recommend changing the reward, cost, or penalty that follows a behaviour?",
        "actions", "intervention_design", related_skeletons=("outcomes", "dynamics"),
        legacy_aliases=("redesign_rules_or_incentives",),
        positive="Stop paying bonuses for raw call volume and reward resolved cases instead.",
        negative="Explain why the behaviour is undesirable without changing what follows it.",
    ),
    _p(
        "future_options_deliberately_restricted", "Future options deliberately restricted",
        "Does the text recommend deliberately removing some of one's own future choices?",
        "actions", "action_space", related_skeletons=("constraints", "dynamics"),
        legacy_aliases=("self_binding_commitment",),
        positive="Arrange an automatic transfer that cannot be cancelled that month.",
        negative="Privately promise to save more while retaining every option.",
    ),
    _p(
        "irreversible_commitment_present", "Irreversible commitment present",
        "Does the text identify an action that cannot be undone, or can be undone only at very high cost?",
        "actions", "action_space", related_skeletons=("dynamics",),
        positive="Signing transfers ownership permanently.",
        negative="The choice can be reversed tomorrow at negligible cost.",
    ),

    # outcomes — 11
    _p(
        "multiple_distinct_outcomes", "Multiple distinct outcomes",
        "Does the text name at least two different things that could result?",
        "outcomes", "outcome_assessment", legacy_aliases=("enumerated_outcomes",),
        positive="The application may be accepted, rejected, or delayed.",
        negative="Two actions are named but their consequences are not.",
    ),
    _p(
        "outcome_likelihood_assessed", "Outcome likelihood assessed",
        "Does the text assess how likely a result is, even in qualitative terms?",
        "outcomes", "outcome_assessment", legacy_aliases=("likelihood_of_outcomes",),
        positive="A delay is more likely than outright rejection.",
        negative="A delay is possible, with no indication of likelihood.",
    ),
    _p(
        "outcome_value_assessed", "Outcome value assessed",
        "Does the text assess how beneficial, harmful, costly, or severe a result would be?",
        "outcomes", "outcome_assessment", legacy_aliases=("magnitude_of_outcomes",),
        positive="Losing housing would be an unacceptable and severe consequence.",
        negative="Housing loss is listed as possible but its importance is not assessed.",
    ),
    _p(
        "alternatives_compared", "Alternatives compared",
        "Does the text compare two or more actions using their expected advantages or disadvantages?",
        "outcomes", "valuation_choice", related_skeletons=("actions",),
        legacy_aliases=("weigh_options_to_choose",),
        positive="The stable role pays less but protects health better than the promotion.",
        negative="Pros and cons of one option are listed without comparison to another.",
    ),
    _p(
        "evaluation_baseline_stated", "Evaluation baseline stated",
        "Does the text judge a gain or loss relative to an explicit current state, expectation, or standard?",
        "outcomes", "valuation_choice", legacy_aliases=("reference_point_or_sunk_cost",),
        positive="The offer is a pay cut relative to the current salary.",
        negative="The offer is called low without stating what it is low relative to.",
    ),
    _p(
        "divisible_stake_identified", "Divisible stake identified",
        "Does the text identify money, time, credit, duties, or another stake that can be divided between parties?",
        "outcomes", "allocation_distribution", related_skeletons=("agents", "constraints"),
        legacy_aliases=("dividing_a_surplus",),
        positive="The two teams must divide ten available project days.",
        negative="Both teams use the project, but no divisible stake is identified.",
    ),
    _p(
        "exposure_spread_across_options", "Exposure spread across options",
        "Does the text recommend distributing resources, opportunities, or risk across more than one option?",
        "outcomes", "allocation_distribution", related_skeletons=("actions", "constraints"),
        legacy_aliases=("spread_across_options",),
        positive="Place only part of the savings in each of three independent projects.",
        negative="Compare three projects and then put everything into one.",
    ),
    _p(
        "minimum_acceptable_outcome_stated", "Minimum acceptable outcome stated",
        "Does the text give a result or level that must not be allowed to fall below?",
        "outcomes", "valuation_choice", related_skeletons=("constraints",),
        legacy_aliases=("protect_the_downside", "explicit_target_level"),
        positive="Keep at least three months of living expenses.",
        negative="Saving more would be helpful, but no minimum is given.",
    ),
    _p(
        "floor_protection_prioritized", "Floor protection prioritised",
        "Does the text explicitly put avoiding an unacceptable result ahead of pursuing a better average result?",
        "outcomes", "valuation_choice", legacy_aliases=("protect_the_downside",),
        positive="Choose the lower-return plan because losing housing must be ruled out first.",
        negative="The worst case is mentioned but is not given priority.",
    ),
    _p(
        "multiple_objectives_stated", "Multiple objectives stated",
        "Does the text identify at least two different objectives that the same decision should serve?",
        "outcomes", "valuation_choice", related_skeletons=("agents",),
        positive="The decision should protect income and preserve time with family.",
        negative="One objective is restated in different words.",
    ),
    _p(
        "priority_between_objectives", "Priority between objectives",
        "Does the text state which objective should take priority when objectives conflict?",
        "outcomes", "valuation_choice",
        positive="Health takes priority over maximising salary.",
        negative="Health and salary are both important, with no ordering between them.",
    ),

    # dynamics — 17
    _p(
        "outcomes_at_different_times_compared", "Outcomes at different times compared",
        "Does the text compare consequences that occur at different times?",
        "dynamics", "time_sequence", related_skeletons=("outcomes",),
        legacy_aliases=("now_vs_later_tradeoff",),
        positive="Taking the cash now is compared with receiving a larger amount next year.",
        negative="Two outcomes occurring at the same time are compared.",
    ),
    _p(
        "information_expected_later", "Information expected later",
        "Does the text state that relevant new information is expected to arrive if the reader waits?",
        "dynamics", "time_sequence", related_skeletons=("information",),
        legacy_aliases=("value_of_waiting",),
        positive="Next week's report will reveal whether demand recovered.",
        negative="Delay is recommended only to calm down; no new information is expected.",
    ),
    _p(
        "stopping_condition_stated", "Stopping condition stated",
        "Does the text give a condition or deadline for ending a search, trial, or repeated attempt?",
        "dynamics", "time_sequence", legacy_aliases=("stopping_rule",),
        positive="If no offer arrives within six weeks, accept the current role.",
        negative="Keep trying for a while, with no stopping point.",
    ),
    _p(
        "ordered_action_sequence", "Ordered action sequence",
        "Does the text specify that several actions should be taken in a particular order?",
        "dynamics", "time_sequence", related_skeletons=("actions",),
        legacy_aliases=("sequential_trying",),
        positive="First check the contract, then ask for changes, and only then decide.",
        negative="Three actions are listed but may be done in any order.",
    ),
    _p(
        "response_to_action_predicted", "Response to action predicted",
        "Does the text predict how another party would respond to a specific proposed action?",
        "dynamics", "causal_dynamics", related_skeletons=("agents", "actions"),
        legacy_aliases=("anticipate_other_response",),
        positive="If you set that deadline, the supplier will probably demand a higher fee.",
        negative="The supplier behaved badly last year, but no future response is predicted.",
    ),
    _p(
        "action_changes_later_outcome", "Action changes later outcome",
        "Does the text state that a current action will change a later result or state?",
        "dynamics", "causal_dynamics", related_skeletons=("actions", "outcomes"),
        legacy_aliases=("action_outcome_loop",),
        positive="Skipping maintenance now increases the chance of failure later.",
        negative="The action and later outcome are both mentioned without a causal link.",
    ),
    _p(
        "outcome_changes_next_action", "Outcome changes next action",
        "Does the text state that an observed result will shape what action is taken next?",
        "dynamics", "causal_dynamics", related_skeletons=("actions", "outcomes"),
        legacy_aliases=("action_outcome_loop",),
        positive="If the trial fails, reduce the next order.",
        negative="The trial result is recorded but does not affect the next action.",
    ),
    _p(
        "change_amplifies_further_change", "Change amplifies further change",
        "Does the text state that a change in one direction produces still more change in that same direction?",
        "dynamics", "causal_dynamics", legacy_aliases=("self_amplifying_spiral",),
        positive="More avoidance creates more anxiety, which leads to still more avoidance.",
        negative="A change produces a one-time consequence and then stops.",
    ),
    _p(
        "repeated_monitoring", "Repeated monitoring",
        "Does the text recommend checking the same condition or measure at more than one time point?",
        "dynamics", "causal_dynamics", related_skeletons=("information",),
        legacy_aliases=("monitor_and_correct",),
        positive="Review the error rate every Friday.",
        negative="Check the error rate once before launch.",
    ),
    _p(
        "correction_triggered_by_deviation", "Correction triggered by deviation",
        "Does the text state that departure from a target or standard should trigger a corrective action?",
        "dynamics", "causal_dynamics", related_skeletons=("actions", "outcomes"),
        legacy_aliases=("monitor_and_correct",),
        positive="If spending exceeds the weekly limit, cancel the next discretionary purchase.",
        negative="Spending is monitored, but no response to deviation is specified.",
    ),
    _p(
        "threshold_causes_qualitative_change", "Threshold causes qualitative change",
        "Does the text identify a point whose crossing changes the kind of state or outcome, rather than only its amount?",
        "dynamics", "causal_dynamics", legacy_aliases=("critical_threshold",),
        positive="Once reserves fall below the legal minimum, the firm must stop trading.",
        negative="Risk rises gradually as reserves fall.",
    ),
    _p(
        "state_persists_without_intervention", "State persists without intervention",
        "Does the text state that the current state will continue or reproduce itself unless something intervenes?",
        "dynamics", "causal_dynamics", legacy_aliases=("stuck_in_state",),
        positive="Without an outside change, the same conflict will keep returning.",
        negative="The situation has lasted a long time, but the text expects it to resolve naturally.",
    ),
    _p(
        "past_sequence_limits_current_options", "Past sequence limits current options",
        "Does the text state that earlier choices or events have narrowed what can be done now?",
        "dynamics", "causal_dynamics", related_skeletons=("constraints",),
        legacy_aliases=("path_dependence",),
        positive="Years of using the old system make immediate migration infeasible.",
        negative="The history is recounted but has no effect on today's options.",
    ),
    _p(
        "state_transition_described", "State transition described",
        "Does the text describe movement from one distinguishable state or stage to another?",
        "dynamics", "causal_dynamics", legacy_aliases=("discrete_states_transitions",),
        positive="After approval, the case moves from review to implementation.",
        negative="The situation becomes gradually better without distinct states.",
    ),
    _p(
        "consequence_changes_behavior_recurrence", "Consequence changes behaviour recurrence",
        "Does the text state that a consequence makes a behaviour more or less likely to occur again?",
        "dynamics", "learning_repetition", related_skeletons=("actions", "outcomes"),
        legacy_aliases=("behavior_maintained_by_consequences",),
        positive="Immediate attention after shouting makes future shouting more frequent.",
        negative="The behaviour is explained by personality rather than what follows it.",
    ),
    _p(
        "interaction_expected_to_recur", "Interaction expected to recur",
        "Does the text state that the same parties are likely to interact again in the future?",
        "dynamics", "learning_repetition", related_skeletons=("agents",),
        legacy_aliases=("repeated_interaction_reputation",),
        positive="The two firms expect to negotiate again every quarter.",
        negative="The parties have known each other for years but this exchange is one-off.",
    ),
    _p(
        "present_action_changes_future_treatment", "Present action changes future treatment",
        "Does the text state that present behaviour will change how others respond to or treat the person later?",
        "dynamics", "learning_repetition", related_skeletons=("agents", "actions"),
        legacy_aliases=("repeated_interaction_reputation",),
        positive="Honouring this promise will make suppliers extend credit next time.",
        negative="Honouring the promise is praised, but no later treatment is affected.",
    ),

    # constraints — 7
    _p(
        "hard_resource_limit", "Hard resource limit",
        "Does the text give a definite upper limit on time, money, energy, staff, or capacity?",
        "constraints", "feasibility_constraints", legacy_aliases=("hard_limit_resources",),
        positive="The budget cannot exceed ten thousand dollars.",
        negative="The project is expensive, but no ceiling is stated.",
    ),
    _p(
        "resource_allocated_across_uses", "Resource allocated across uses",
        "Does the text discuss dividing a limited resource among two or more uses?",
        "constraints", "objective_allocation", related_skeletons=("actions", "outcomes"),
        legacy_aliases=("allocate_limited_resource",),
        positive="Split the ten available hours between study and paid work.",
        negative="Both uses are mentioned, but no limited resource is divided.",
    ),
    _p(
        "nonresource_binding_rule", "Non-resource binding rule",
        "Does the text identify a law, policy, duty, or agreement that rules out an otherwise possible action?",
        "constraints", "feasibility_constraints",
        positive="The licence forbids transferring the data abroad.",
        negative="The transfer is discouraged but no binding rule prevents it.",
    ),
    _p(
        "prerequisite_or_dependency", "Prerequisite or dependency",
        "Does the text state that an action requires another condition, permission, or step to be completed first?",
        "constraints", "feasibility_constraints", related_skeletons=("actions",),
        positive="Approval must be obtained before the funds can be released.",
        negative="Approval would be helpful but is not required.",
    ),
    _p(
        "controllability_limit", "Controllability limit",
        "Does the text distinguish what the decision maker can control from what they cannot control?",
        "constraints", "feasibility_constraints", related_skeletons=("actions",),
        positive="You can control the application quality, not the committee's final vote.",
        negative="Several uncertainties are listed without discussing control.",
    ),
    _p(
        "objective_direction_stated", "Objective direction stated",
        "Does the text name a specific quantity that should be increased, decreased, or held near a level?",
        "constraints", "objective_allocation", related_skeletons=("outcomes",),
        legacy_aliases=("maximize_stated_objective", "explicit_target_level"),
        positive="Minimise total waiting time.",
        negative="Try to make things better, with no quantity or direction stated.",
    ),
    _p(
        "incremental_effect_of_extra_input", "Incremental effect of extra input",
        "Does the text assess what one additional unit of effort, money, time, or another input would change?",
        "constraints", "objective_allocation", related_skeletons=("outcomes",),
        legacy_aliases=("marginal_reasoning",),
        positive="One extra hour would reduce the backlog by only two cases.",
        negative="The total effect of ten hours is discussed without considering an additional unit.",
    ),
)


# ---------------------------------------------------------------------------
# Development-only extension: 17 candidate probes
# ---------------------------------------------------------------------------

EXTENSION_PRIMITIVES: tuple[PrimitiveDef, ...] = (
    _p(
        "decision_authority_unequal", "Unequal decision authority",
        "Does the text state that one party has more power to decide, approve, veto, or enforce than another?",
        "agents", "actor_structure", tier="extension",
        positive="The supervisor can veto the schedule while the employee cannot.",
        negative="The parties disagree but have equal decision rights.",
    ),
    _p(
        "one_party_depends_on_other", "One party depends on another",
        "Does the text state that one party needs another party's resource, permission, or cooperation to reach its aim?",
        "agents", "actor_structure", tier="extension", related_skeletons=("constraints",),
        positive="The tenant needs the landlord's approval to make the change.",
        negative="The landlord's opinion matters emotionally but is not needed for the action.",
    ),
    _p(
        "multiple_coexisting_causes", "Multiple coexisting causes",
        "Does the text identify two or more causes that could all contribute at the same time?",
        "information", "evidence_revision", tier="extension",
        positive="Fatigue and unclear instructions may both be contributing.",
        negative="Either fatigue or deliberate refusal is true, but not both.",
    ),
    _p(
        "source_reliability_considered", "Source reliability considered",
        "Does the text assess whether an information source is reliable, independent, informed, or biased?",
        "information", "evidence_revision", tier="extension",
        positive="Check whether the two reports came from independent witnesses.",
        negative="Two reports are counted without considering their sources.",
    ),
    _p(
        "direct_information_request", "Direct information request",
        "Does the text recommend directly asking for, checking, or requesting a specific piece of information?",
        "actions", "intervention_design", tier="extension", related_skeletons=("information",),
        positive="Ask the manager for the written promotion criteria.",
        negative="Privately infer the criteria from past decisions.",
    ),
    _p(
        "gain_loss_asymmetry_stated", "Gain-loss asymmetry stated",
        "Does the text say that losing something would hurt more than gaining something comparable would help, or the reverse?",
        "outcomes", "valuation_choice", tier="extension",
        legacy_aliases=("reference_point_or_sunk_cost",),
        positive="Losing what you already have would hurt more than the same gain would please you.",
        negative="A loss and a gain are compared only because one of the amounts is plainly larger.",
    ),
    _p(
        "irrecoverable_past_cost_treated_irrelevant", "Irrecoverable past cost treated as irrelevant",
        "Does the text state that an already-spent, unrecoverable cost should not determine the current choice?",
        "outcomes", "valuation_choice", tier="extension",
        legacy_aliases=("reference_point_or_sunk_cost",),
        positive="The fee is already gone, so decide using only future costs and benefits.",
        negative="Past spending is mentioned as a reason to continue.",
    ),
    _p(
        "consequences_distributed_across_parties", "Consequences distributed across parties",
        "Does the text separately identify which parties receive benefits and which bear costs or harms?",
        "outcomes", "allocation_distribution", tier="extension", related_skeletons=("agents",),
        positive="The owner receives the saving while residents bear the added noise.",
        negative="Only the total saving is discussed.",
    ),
    _p(
        "nonaggregate_normative_criterion", "Non-aggregate normative criterion",
        "Does the text judge an option by a right, duty, fairness rule, or procedure rather than only by total consequences?",
        "outcomes", "valuation_choice", tier="extension", related_skeletons=("constraints",),
        positive="Even if it saves money, people must be given a fair chance to appeal.",
        negative="The option is rejected solely because its total cost is higher.",
    ),
    _p(
        "proxy_measure_differs_from_underlying_goal", "Proxy differs from underlying goal",
        "Does the text distinguish a measured indicator from the real result it is meant to represent?",
        "outcomes", "valuation_choice", tier="extension",
        legacy_aliases=("metric_gaming_risk",),
        positive="Call count is only a rough indicator of resolved customer problems.",
        negative="The measure and the intended result are treated as identical.",
    ),
    _p(
        "change_counteracts_further_change", "Change counteracts further change",
        "Does the text state that a change triggers an opposing effect that pushes the situation back?",
        "dynamics", "causal_dynamics", tier="extension",
        positive="Higher prices reduce demand, which then relieves the price pressure.",
        negative="Higher prices create still higher prices.",
    ),
    _p(
        "observed_others_behavior_influences_own", "Others' behaviour influences one's own",
        "Does the text state that seeing other people's choices changes a person's own belief or behaviour?",
        "dynamics", "information_flow", tier="extension", related_skeletons=("information", "agents"),
        legacy_aliases=("spread_through_many_people",),
        positive="Seeing many colleagues resign makes others more likely to resign.",
        negative="Colleagues resign independently without observing one another.",
    ),
    _p(
        "consequence_intermittent", "Consequence intermittent",
        "Does the text state that a behaviour receives the relevant consequence on some occasions but not every time?",
        "dynamics", "learning_repetition", tier="extension",
        legacy_aliases=("unpredictable_intermittent_reward",),
        positive="Most messages get no reply, but a few receive warm attention.",
        negative="Every message receives the same response.",
    ),
    _p(
        "consequence_unpredictable", "Consequence unpredictable",
        "Does the text say that a response sometimes follows and sometimes does not, in a way the person cannot anticipate?",
        "dynamics", "learning_repetition", tier="extension",
        legacy_aliases=("unpredictable_intermittent_reward",),
        positive="Sometimes he answers warmly and sometimes not, and you cannot tell which it will be.",
        negative="The response follows every time, or on a stated schedule.",
    ),
    _p(
        "consequence_removal_reduces_behavior", "Removing consequence reduces behaviour",
        "Does the text advise withholding a response so that the behaviour it used to follow becomes less frequent?",
        "dynamics", "learning_repetition", tier="extension", related_skeletons=("actions",),
        legacy_aliases=("remove_reinforcer_to_extinguish",),
        positive="Stop answering the late-night messages and they will taper off.",
        negative="A response is withheld, but no change in the behaviour is expected from it.",
    ),
    _p(
        "expected_actual_gap_identified", "Expected-actual gap identified",
        "Does the text explicitly compare what was expected with what actually happened?",
        "dynamics", "evidence_revision", tier="extension", related_skeletons=("information",),
        legacy_aliases=("prediction_error_adjustment",),
        positive="Sales were expected to rise by ten percent but actually fell.",
        negative="Actual sales are reported without an earlier expectation.",
    ),
    _p(
        "incremental_benefit_declines", "Incremental benefit declines",
        "Does the text say that more of the same effort has stopped adding much, or that each further attempt adds less than the last?",
        "constraints", "objective_allocation", tier="extension", related_skeletons=("outcomes",),
        legacy_aliases=("marginal_reasoning",),
        positive=(
            "Stated as a fact or as advice to stop: the first conversation helped most "
            "and each later one less, or more talking will not add anything now."
        ),
        negative="More effort helps at the same rate however much has already gone in.",
    ),
)


# ---------------------------------------------------------------------------
# Prior-informed sensitivity supplement: 13 frozen probes
# ---------------------------------------------------------------------------

PRIOR_PRIMITIVES: tuple[PrimitiveDef, ...] = (
    _p(
        "information_gap_explicitly_unresolved", "Information gap explicitly unresolved",
        "Does the text say that something the person needs to know about another party will still be unknown even after doing what is advised?",
        "information", "hidden_information", tier="prior",
        related_skeletons=("agents",), legacy_aliases=("knowledge_gap_between_parties",),
        positive="Even after the conversation you will not know what she actually wanted.",
        negative="The gap is named, and the advice then closes it by checking a record.",
    ),
    _p(
        "private_evidence_overridden_by_social_observation", "Private evidence overridden by social observation",
        "Does the text treat someone's own read on a situation as displaced by what the people around them appear to think?",
        "information", "information_flow", tier="prior",
        related_skeletons=("agents", "dynamics"), legacy_aliases=("spread_through_many_people",),
        positive=(
            "Counts whether it has happened or is warned against: she assumed she must "
            "be wrong because nobody else seemed troubled; do not let their calm talk "
            "you out of what you saw."
        ),
        negative="A view changes after new facts are shown, not after watching others.",
    ),
    _p(
        "option_outcomes_not_perfectly_coupled", "Option outcomes not perfectly coupled",
        "Does the text advise keeping more than one thing going so that one of them going wrong would not take everything with it?",
        "outcomes", "allocation_distribution", tier="prior",
        legacy_aliases=("spread_across_options",),
        positive="Keep the side work going so that losing the main client does not end your income.",
        negative="Both efforts rest on the same client, so they would fail at the same time.",
    ),
    _p(
        "time_changes_subjective_value", "Time changes subjective value",
        "Does the text say that something close at hand is being weighted more heavily than something later, or the reverse?",
        "outcomes", "valuation_choice", tier="prior", related_skeletons=("dynamics",),
        legacy_aliases=("now_vs_later_tradeoff",),
        positive="The relief of leaving today is counting for more than next year's security.",
        negative="The later result is preferred because it is genuinely the larger one.",
    ),
    _p(
        "commitment_deferred_until_information", "Commitment deferred until information",
        "Does the text recommend postponing a hard-to-reverse commitment specifically until named new information arrives?",
        "actions", "time_sequence", tier="prior", related_skeletons=("information", "dynamics"),
        legacy_aliases=("value_of_waiting",),
        positive="Do not sign the long lease until the funding decision is known.",
        negative="Wait before signing only to avoid acting while angry.",
    ),
    _p(
        "earlier_history_irrelevant_given_current_state", "Earlier history irrelevant given current state",
        "Does the text say that what matters for what comes next is where things stand now, not how they came to be that way?",
        "dynamics", "causal_dynamics", tier="prior", related_skeletons=("information",),
        legacy_aliases=("discrete_states_transitions",),
        positive=(
            "Stated as a fact or urged on the reader: it does not matter how you got "
            "here, only what you do from where you stand today."
        ),
        negative="How things came about is treated as still shaping what follows.",
    ),
    _p(
        "same_conditions_different_state_due_to_history", "Same conditions, different state due to history",
        "Does the text say that what happened earlier still shapes the present, so an otherwise similar situation turns out differently?",
        "dynamics", "causal_dynamics", tier="prior",
        legacy_aliases=("path_dependence",),
        positive="The same arrangement works for them and not for you, because of how yours began.",
        negative="Present circumstances differ, and that fully explains the different outcomes.",
    ),
    _p(
        "state_returns_after_small_disturbance", "State returns after small disturbance",
        "Does the text state that after a small temporary disturbance the situation moves back toward its previous state?",
        "dynamics", "causal_dynamics", tier="prior",
        legacy_aliases=("stuck_in_state",),
        positive="After a brief improvement, the relationship settles back into the old pattern.",
        negative="The state persists only because nothing disturbs it.",
    ),
    _p(
        "behavior_redirected_to_proxy", "Behaviour redirected to proxy",
        "Does the text warn that aiming at a measure will improve the measure without improving what it is meant to stand for?",
        "actions", "intervention_design", tier="prior", related_skeletons=("outcomes",),
        legacy_aliases=("metric_gaming_risk",),
        positive="Counting calls will get you shorter calls, not better help for anyone.",
        negative="The measure improves because the underlying work genuinely improved.",
    ),
    _p(
        "future_self_expected_to_deviate", "Future self expected to deviate",
        "Does the text state that the person expects their future self to abandon the plan they currently prefer?",
        "agents", "actor_structure", tier="prior", related_skeletons=("actions", "dynamics"),
        legacy_aliases=("self_binding_commitment",),
        positive="She wants to save now but expects herself to spend the money next month.",
        negative="She is unsure which plan is best but expects to follow whatever she chooses.",
    ),
    _p(
        "external_parameter_changes_regime_stability", "External parameter changes regime stability",
        "Does the text say that past a certain point in some condition, the present arrangement stops working rather than merely getting worse?",
        "dynamics", "causal_dynamics", tier="prior", related_skeletons=("constraints",),
        legacy_aliases=("critical_threshold",),
        positive=(
            "Stated as a fact or as a warning: beyond that workload it stops holding "
            "together, and past that point there is no going back to how it was."
        ),
        negative="Things get steadily worse as the condition changes, in the same overall pattern.",
    ),
    _p(
        "least_favorable_other_action_considered", "Least favourable other action considered",
        "Does the text advise choosing so that you are still protected even if the other party acts as badly as they could?",
        "agents", "strategic_relations", tier="prior", related_skeletons=("outcomes",),
        legacy_aliases=("worst_case_guarding",),
        positive="Keep enough set aside that you are safe even if he refuses to pay anything at all.",
        negative="Plan around what he will most probably do.",
    ),
    _p(
        "opportunities_split_between_new_and_known", "Opportunities split between new and known",
        "Does the text allocate some opportunities to trying unfamiliar options and the rest to using an option already known to work?",
        "actions", "action_space", tier="prior", related_skeletons=("dynamics", "outcomes"),
        legacy_aliases=("try_new_vs_stick",),
        positive="Use most trials on the proven approach and reserve a few for new approaches.",
        negative="Choose either the known or new option once, with no allocation between them.",
    ),
)


PRIMITIVES: tuple[PrimitiveDef, ...] = (
    CORE_PRIMITIVES + EXTENSION_PRIMITIVES + PRIOR_PRIMITIVES
)
PRIMITIVES_BY_ID: Mapping[str, PrimitiveDef] = MappingProxyType(
    {primitive.id: primitive for primitive in PRIMITIVES}
)

CORE_IDS: tuple[str, ...] = tuple(p.id for p in CORE_PRIMITIVES)
EXTENSION_IDS: tuple[str, ...] = tuple(p.id for p in EXTENSION_PRIMITIVES)
PRIOR_IDS: tuple[str, ...] = tuple(p.id for p in PRIOR_PRIMITIVES)

PROFILES: tuple[Profile, ...] = (
    Profile(
        id="core_v2",
        label="Core v2",
        description="Headline full-corpus instrument: 64 theory-neutral atomic probes.",
        primitive_ids=CORE_IDS,
        bundle_count=5,
    ),
    Profile(
        id="dev_extension_v2",
        label="Development extension v2",
        description="Development-only validation of the 17 extension candidates on top of Core.",
        primitive_ids=CORE_IDS + EXTENSION_IDS,
        bundle_count=6,
    ),
    Profile(
        id="prior_sensitivity_v2",
        label="Prior sensitivity v2",
        description="Explicitly prior-informed sensitivity instrument; never the headline analysis.",
        primitive_ids=CORE_IDS + PRIOR_IDS,
        bundle_count=6,
    ),
    Profile(
        id="dev_full_audit_v2",
        label="Full development audit v2",
        description="All Core, Extension, and Prior probes for development diagnostics only.",
        primitive_ids=CORE_IDS + EXTENSION_IDS + PRIOR_IDS,
        bundle_count=7,
    ),
)
PROFILES_BY_ID: Mapping[str, Profile] = MappingProxyType(
    {profile.id: profile for profile in PROFILES}
)
PRIMITIVES_BY_PROFILE: Mapping[str, tuple[PrimitiveDef, ...]] = MappingProxyType({
    profile.id: tuple(PRIMITIVES_BY_ID[id] for id in profile.primitive_ids)
    for profile in PROFILES
})


EXPECTED_TIER_COUNTS = MappingProxyType({"core": 64, "extension": 17, "prior": 13})
EXPECTED_CORE_SKELETON_COUNTS = MappingProxyType({
    "agents": 8,
    "information": 10,
    "actions": 11,
    "outcomes": 11,
    "dynamics": 17,
    "constraints": 7,
})
EXPECTED_PROFILE_SIZES = MappingProxyType({
    "core_v2": 64,
    "dev_extension_v2": 81,
    "prior_sensitivity_v2": 77,
    "dev_full_audit_v2": 94,
})
EXPECTED_PROFILE_BUNDLES = MappingProxyType({
    "core_v2": 5,
    "dev_extension_v2": 6,
    "prior_sensitivity_v2": 6,
    "dev_full_audit_v2": 7,
})


def profile_primitives(profile_id: str) -> tuple[PrimitiveDef, ...]:
    """Return the frozen ordered primitive list for a profile."""

    try:
        return PRIMITIVES_BY_PROFILE[profile_id]
    except KeyError as exc:
        raise KeyError(f"unknown v2 profile {profile_id!r}") from exc


def _primitive_manifest_row(primitive: PrimitiveDef) -> dict[str, object]:
    row = asdict(primitive)
    row["related_skeletons"] = list(primitive.related_skeletons)
    row["legacy_aliases"] = list(primitive.legacy_aliases)
    return row


def instrument_manifest(profile_id: str = "core_v2") -> dict[str, object]:
    """Return a deterministic, JSON-serialisable frozen instrument manifest."""

    profile = PROFILES_BY_ID[profile_id]
    primitives = profile_primitives(profile_id)
    skeleton_counts = Counter(p.primary_skeleton for p in primitives)
    tier_counts = Counter(p.tier for p in primitives)
    provenance_counts = Counter(p.provenance for p in primitives)
    return {
        "schema": "structural-coding-instrument-manifest/v2",
        "status": "frozen",
        "instrument_id": INSTRUMENT_ID,
        "catalog_version": CATALOG_VERSION,
        "profile": {
            "id": profile.id,
            "label": profile.label,
            "description": profile.description,
            "primitive_count": profile.size,
            "bundle_count": profile.bundle_count,
        },
        "skeletons": dict(SKELETONS),
        "counts": {
            "by_skeleton": dict(sorted(skeleton_counts.items())),
            "by_tier": dict(sorted(tier_counts.items())),
            "by_provenance": dict(sorted(provenance_counts.items())),
        },
        "primitives": [_primitive_manifest_row(p) for p in primitives],
    }


def instrument_digest(profile_id: str = "core_v2") -> str:
    """Stable SHA-256 digest over the canonical manifest representation."""

    payload = json.dumps(
        instrument_manifest(profile_id),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_catalog() -> tuple[str, ...]:
    """Return all catalogue/profile contract violations without mutating state."""

    problems: list[str] = []
    id_pattern = re.compile(r"^[a-z][a-z0-9_]*$")
    ids = [p.id for p in PRIMITIVES]
    questions = [p.question.strip().casefold() for p in PRIMITIVES]

    if len(PRIMITIVES) != 94:
        problems.append(f"expected 94 primitives, found {len(PRIMITIVES)}")
    if len(set(ids)) != len(ids):
        problems.append("primitive IDs are not unique")
    if len(set(questions)) != len(questions):
        problems.append("primitive questions are not unique")

    for primitive in PRIMITIVES:
        if not id_pattern.fullmatch(primitive.id):
            problems.append(f"{primitive.id}: malformed ID")
        if primitive.primary_skeleton not in SKELETONS:
            problems.append(f"{primitive.id}: unknown primary skeleton")
        unknown_related = set(primitive.related_skeletons) - set(SKELETONS)
        if unknown_related:
            problems.append(f"{primitive.id}: unknown related skeletons {sorted(unknown_related)}")
        if primitive.primary_skeleton in primitive.related_skeletons:
            problems.append(f"{primitive.id}: primary skeleton repeated as related")
        if primitive.group_id not in GROUPS_BY_ID:
            problems.append(f"{primitive.id}: unknown group {primitive.group_id!r}")
        if primitive.tier not in TIER_VALUES:
            problems.append(f"{primitive.id}: unknown tier {primitive.tier!r}")
        if primitive.provenance not in PROVENANCE_VALUES:
            problems.append(f"{primitive.id}: unknown provenance {primitive.provenance!r}")
        for field_name in ("includes", "excludes", "minimal_positive", "near_miss_negative"):
            if not getattr(primitive, field_name).strip():
                problems.append(f"{primitive.id}: empty {field_name}")

    tier_counts = Counter(p.tier for p in PRIMITIVES)
    if dict(tier_counts) != dict(EXPECTED_TIER_COUNTS):
        problems.append(f"tier counts {dict(tier_counts)} != {dict(EXPECTED_TIER_COUNTS)}")

    core_skeleton_counts = Counter(p.primary_skeleton for p in CORE_PRIMITIVES)
    if dict(core_skeleton_counts) != dict(EXPECTED_CORE_SKELETON_COUNTS):
        problems.append(
            f"core skeleton counts {dict(core_skeleton_counts)} "
            f"!= {dict(EXPECTED_CORE_SKELETON_COUNTS)}"
        )

    core_set, extension_set, prior_set = set(CORE_IDS), set(EXTENSION_IDS), set(PRIOR_IDS)
    if core_set & extension_set or core_set & prior_set or extension_set & prior_set:
        problems.append("Core, Extension, and Prior ID sets must be pairwise disjoint")

    if len(PROFILES_BY_ID) != len(PROFILES):
        problems.append("profile IDs are not unique")
    for profile in PROFILES:
        expected_size = EXPECTED_PROFILE_SIZES.get(profile.id)
        expected_bundles = EXPECTED_PROFILE_BUNDLES.get(profile.id)
        if expected_size is None:
            problems.append(f"{profile.id}: unexpected profile")
            continue
        if profile.size != expected_size:
            problems.append(f"{profile.id}: expected {expected_size} IDs, found {profile.size}")
        if profile.bundle_count != expected_bundles:
            problems.append(
                f"{profile.id}: expected {expected_bundles} bundles, "
                f"found {profile.bundle_count}"
            )
        if len(set(profile.primitive_ids)) != profile.size:
            problems.append(f"{profile.id}: duplicate primitive IDs")
        unknown = set(profile.primitive_ids) - set(ids)
        if unknown:
            problems.append(f"{profile.id}: unknown primitive IDs {sorted(unknown)}")

    prior_provenance = {p.id for p in PRIMITIVES if p.provenance == "prior_only"}
    if prior_provenance != prior_set:
        problems.append("provenance=prior_only must match the frozen 13-ID Prior tier")

    return tuple(problems)


MANIFEST_DRAFT: Mapping[str, object] = MappingProxyType(
    instrument_manifest("dev_full_audit_v2")
)
CATALOG_DIGESTS: Mapping[str, str] = MappingProxyType({
    profile.id: instrument_digest(profile.id) for profile in PROFILES
})
CATALOG_DIGEST = CATALOG_DIGESTS["dev_full_audit_v2"]

_IMPORT_PROBLEMS = validate_catalog()
if _IMPORT_PROBLEMS:
    raise RuntimeError("invalid structural-coding v2 catalogue:\n- " + "\n- ".join(_IMPORT_PROBLEMS))


__all__ = [
    "CATALOG_DIGEST",
    "CATALOG_DIGESTS",
    "CATALOG_VERSION",
    "CORE_IDS",
    "CORE_PRIMITIVES",
    "EXPECTED_CORE_SKELETON_COUNTS",
    "EXPECTED_PROFILE_BUNDLES",
    "EXPECTED_PROFILE_SIZES",
    "EXPECTED_TIER_COUNTS",
    "EXTENSION_IDS",
    "EXTENSION_PRIMITIVES",
    "GROUPS",
    "GROUPS_BY_ID",
    "MANIFEST_DRAFT",
    "INSTRUMENT_ID",
    "PRIMITIVES",
    "PRIMITIVES_BY_ID",
    "PRIMITIVES_BY_PROFILE",
    "PRIOR_IDS",
    "PRIOR_PRIMITIVES",
    "PROFILES",
    "PROFILES_BY_ID",
    "SKELETONS",
    "instrument_digest",
    "instrument_manifest",
    "profile_primitives",
    "validate_catalog",
]
