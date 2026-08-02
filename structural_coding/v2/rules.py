"""Frozen four-layer v2 mechanism and framework rules.

This module is deliberately declarative.  Mechanisms are theory-neutral
compositions of primitive observations; named frameworks may only consume
mechanism results.  The separation is validated in :mod:`validate` and keeps
the Stage-1 extractor blind to the theory inventory.
"""

from __future__ import annotations

from structural_coding.v2.types import (
    AllOf,
    AnyOf,
    FrameworkDef,
    MechanismDef,
    Ref,
)


def P(primitive_id: str) -> Ref:
    """A primitive-layer reference."""

    return Ref(layer="primitive", id=primitive_id)


def M(mechanism_id: str) -> Ref:
    """A mechanism-layer reference."""

    return Ref(layer="mechanism", id=mechanism_id)


def ALL(*items):
    return AllOf(items=tuple(items))


def ANY(*items):
    return AnyOf(items=tuple(items))


THEORY_LINKED_MECHANISMS: tuple[MechanismDef, ...] = (
    MechanismDef(
        id="m01_hidden_evidence_revision",
        label="以区分性证据修正隐藏状态判断",
        description=(
            "面对不可直接观察的状态，比较互斥解释，取得能够区分解释的证据，"
            "并预先说明如何据此修改判断。"
        ),
        group_id="evidence",
        strict_expr=ALL(
            ANY(P("hidden_private_attribute"), P("hidden_external_condition")),
            P("mutually_exclusive_hypotheses"),
            P("specific_evidence_obtainable"),
            P("evidence_discriminates_hypotheses"),
            P("belief_revision_condition"),
        ),
        cue_expr=ALL(
            ANY(P("hidden_private_attribute"), P("hidden_external_condition")),
            P("specific_evidence_obtainable"),
        ),
        role="theory_linked",
        optional_ids=("source_reliability_considered",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m02_pattern_reliability_check",
        label="检验观察到的规律是否可靠",
        description="区分单次波动与重复规律，并检查证据来源是否足以支撑该判断。",
        group_id="evidence",
        strict_expr=ALL(
            P("single_case_vs_repeated_pattern"),
            P("source_reliability_considered"),
        ),
        cue_expr=P("single_case_vs_repeated_pattern"),
        role="theory_linked",
        optional_ids=(
            "specific_evidence_obtainable",
            "belief_revision_condition",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m03_action_based_disclosure",
        label="从可见行动推断私人信息",
        description="一方掌握私人信息，另一方观察其行动并据此作出推断。",
        group_id="information_distribution",
        strict_expr=ALL(
            P("information_gap_between_parties"),
            P("action_observable_to_other"),
            P("observer_infers_from_action"),
        ),
        cue_expr=ALL(
            P("information_gap_between_parties"),
            P("action_observable_to_other"),
        ),
        role="theory_linked",
        optional_ids=(
            "action_has_nontrivial_cost",
            "action_hard_to_imitate",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m04_cost_backed_credibility",
        label="用真实代价支撑行动可信度",
        description="行动具有不可忽略的代价并且难以被不具备相应条件者模仿。",
        group_id="information_distribution",
        strict_expr=ALL(
            P("action_has_nontrivial_cost"),
            P("action_hard_to_imitate"),
        ),
        cue_expr=P("action_has_nontrivial_cost"),
        role="theory_linked",
        optional_ids=(
            "action_observable_to_other",
            "observer_infers_from_action",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m05_designed_revelation",
        label="设计互动以诱发信息揭示",
        description="不了解情况的一方设计一个行动或回应场景，并从对方的反应中推断信息。",
        group_id="information_distribution",
        strict_expr=ALL(
            P("information_gap_between_parties"),
            P("action_prompts_other_response"),
            P("observer_infers_from_action"),
        ),
        cue_expr=ALL(
            P("information_gap_between_parties"),
            P("direct_information_request"),
        ),
        role="theory_linked",
        optional_ids=(
            "specific_evidence_obtainable",
            "evidence_discriminates_hypotheses",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m06_explicitly_unresolved_gap",
        label="信息差被明确保留为未解决条件",
        description="文本不仅指出双方掌握的信息不同，还明确说明现阶段无法可靠消除该差距。",
        group_id="information_distribution",
        strict_expr=ALL(
            P("information_gap_between_parties"),
            P("information_gap_explicitly_unresolved"),
        ),
        cue_expr=P("information_gap_between_parties"),
        role="theory_linked",
        optional_ids=(
            "hidden_private_attribute",
            "hidden_action_or_effort",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m07_social_evidence_override",
        label="社会观察压过私人证据并接续传播",
        description=(
            "行动或信息在人群中逐步传播，个体观察他人后改变自己的行为，"
            "且社会观察压过了其私人证据。"
        ),
        group_id="information_distribution",
        strict_expr=ALL(
            P("multi_step_information_transmission"),
            P("observed_others_behavior_influences_own"),
            P("private_evidence_overridden_by_social_observation"),
        ),
        cue_expr=P("multi_step_information_transmission"),
        role="theory_linked",
        optional_ids=("multiple_parties_present",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m08_strategic_interdependence",
        label="多方选择相互决定结果",
        description="至少两方各有目标，并且一方所得取决于另一方的行动。",
        group_id="strategic_interaction",
        strict_expr=ALL(
            P("multiple_parties_present"),
            P("party_aim_stated"),
            P("outcome_depends_on_other_action"),
        ),
        cue_expr=ALL(
            P("multiple_parties_present"),
            P("outcome_depends_on_other_action"),
        ),
        role="theory_linked",
        optional_ids=("parties_interests_diverge",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m09_response_contingency",
        label="行动选择显式考虑对方回应",
        description="建议的行动会引出对方回应，文本进一步预测该回应的方向。",
        group_id="strategic_interaction",
        strict_expr=ALL(
            P("action_prompts_other_response"),
            P("response_to_action_predicted"),
        ),
        cue_expr=P("response_to_action_predicted"),
        role="theory_linked",
        optional_ids=("outcome_depends_on_other_action",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m10_mutual_stability",
        label="单方改变缺乏收益的稳定状态",
        description="相互依赖的多方处于任何一方都不愿单独改变的安排或僵局。",
        group_id="strategic_interaction",
        strict_expr=ALL(
            P("multiple_parties_present"),
            P("outcome_depends_on_other_action"),
            P("unilateral_change_not_beneficial"),
        ),
        cue_expr=ALL(
            P("outcome_depends_on_other_action"),
            P("unilateral_change_not_beneficial"),
        ),
        role="theory_linked",
        optional_ids=("response_to_action_predicted",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m11_future_round_contingency",
        label="未来回合约束当前行为",
        description="互动会重复，当前行动会改变未来对待、报偿或惩罚。",
        group_id="strategic_interaction",
        strict_expr=ALL(
            P("interaction_expected_to_recur"),
            P("present_action_changes_future_treatment"),
        ),
        cue_expr=P("interaction_expected_to_recur"),
        role="theory_linked",
        optional_ids=("parties_interests_diverge",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m12_negotiable_surplus_division",
        label="参照退出条件分配可分利益",
        description="多方围绕可分割利益谈判，并把拒绝或退出后的所得作为比较条件。",
        group_id="strategic_interaction",
        strict_expr=ALL(
            P("multiple_parties_present"),
            P("divisible_stake_identified"),
            P("outside_option_available"),
        ),
        cue_expr=ALL(
            P("multiple_parties_present"),
            P("divisible_stake_identified"),
        ),
        role="theory_linked",
        optional_ids=("outcome_depends_on_other_action",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m13_adversarial_floor_planning",
        label="针对对方最不利行动保护底线",
        description="在相互依赖中显式考虑对方可采取的最不利行动，并优先保住底线。",
        group_id="strategic_interaction",
        strict_expr=ALL(
            P("outcome_depends_on_other_action"),
            P("least_favorable_other_action_considered"),
            P("floor_protection_prioritized"),
        ),
        cue_expr=P("least_favorable_other_action_considered"),
        role="theory_linked",
        optional_ids=(
            "multiple_parties_present",
            "minimum_acceptable_outcome_stated",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m14_delegated_hidden_conflict",
        label="委托关系中的隐藏行为或类型冲突",
        description="一方代表另一方行动，双方利益不一致，而且关键努力或私人属性不可核验。",
        group_id="incentives",
        strict_expr=ALL(
            P("one_party_acts_for_another"),
            P("parties_interests_diverge"),
            ANY(P("hidden_action_or_effort"), P("hidden_private_attribute")),
        ),
        cue_expr=ALL(
            P("one_party_acts_for_another"),
            P("parties_interests_diverge"),
        ),
        role="theory_linked",
        optional_ids=(
            "decision_authority_unequal",
            "one_party_depends_on_other",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m15_incentive_rule_intervention",
        label="通过改变规则和后果重塑行为",
        description="改变互动规则或行动后果，以处理利益错位或行为转向代理指标的问题。",
        group_id="incentives",
        strict_expr=ALL(
            P("rules_of_interaction_changed"),
            ANY(
                P("action_consequences_changed"),
                P("behavior_redirected_to_proxy"),
            ),
            ANY(
                P("parties_interests_diverge"),
                P("proxy_measure_differs_from_underlying_goal"),
            ),
        ),
        cue_expr=ALL(
            P("rules_of_interaction_changed"),
            P("action_consequences_changed"),
        ),
        role="theory_linked",
        optional_ids=(
            "behavior_redirected_to_proxy",
            "one_party_acts_for_another",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m16_probability_value_comparison",
        label="综合概率和价值比较方案",
        description="列出多个可能结果，分别判断概率和价值，再据此比较行动方案。",
        group_id="outcome_evaluation",
        strict_expr=ALL(
            P("multiple_distinct_outcomes"),
            P("outcome_likelihood_assessed"),
            P("outcome_value_assessed"),
            P("alternatives_compared"),
        ),
        cue_expr=ALL(
            P("multiple_distinct_outcomes"),
            P("outcome_likelihood_assessed"),
            P("outcome_value_assessed"),
        ),
        role="theory_linked",
        optional_ids=("minimum_acceptable_outcome_stated",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m17_baseline_relative_valuation",
        label="相对基线并非绝对水平地评价得失",
        description="评价明确以某个参照点为基线，并对等量得失赋予不对称权重。",
        group_id="outcome_evaluation",
        strict_expr=ALL(
            P("evaluation_baseline_stated"),
            P("gain_loss_asymmetry_stated"),
        ),
        cue_expr=ALL(
            P("evaluation_baseline_stated"),
            P("outcome_value_assessed"),
        ),
        role="theory_linked",
        optional_ids=("alternatives_compared",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m18_risk_exposure_spreading",
        label="把风险暴露分散到非完全同步的选项",
        description="把暴露分散到多个结果不会完全同步变化的选项，以降低集中风险。",
        group_id="outcome_evaluation",
        strict_expr=ALL(
            P("exposure_spread_across_options"),
            P("option_outcomes_not_perfectly_coupled"),
            P("outcome_likelihood_assessed"),
        ),
        cue_expr=ALL(
            P("exposure_spread_across_options"),
            P("outcome_likelihood_assessed"),
        ),
        role="theory_linked",
        optional_ids=(
            "floor_protection_prioritized",
            "resource_allocated_across_uses",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m19_catastrophic_floor_protection",
        label="优先避免跌破不可接受底线",
        description="明确最低可接受结果，评估损失大小，并把守住底线置于平均收益之前。",
        group_id="outcome_evaluation",
        strict_expr=ALL(
            P("minimum_acceptable_outcome_stated"),
            P("floor_protection_prioritized"),
            P("outcome_value_assessed"),
        ),
        cue_expr=ALL(
            P("minimum_acceptable_outcome_stated"),
            P("floor_protection_prioritized"),
        ),
        role="theory_linked",
        optional_ids=("outcome_likelihood_assessed",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m20_time_separated_value_comparison",
        label="时间距离改变主观价值比较",
        description="比较不同时点的结果，并明确时间本身改变了结果的主观权重。",
        group_id="time_search",
        strict_expr=ALL(
            P("outcomes_at_different_times_compared"),
            P("time_changes_subjective_value"),
            P("alternatives_compared"),
        ),
        cue_expr=ALL(
            P("outcomes_at_different_times_compared"),
            P("alternatives_compared"),
        ),
        role="theory_linked",
        optional_ids=("outcome_value_assessed",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m21_informative_deferral",
        label="为等待信息而推迟难逆承诺",
        description="预计稍后会获得信息，因此暂缓一个难以逆转的承诺。",
        group_id="time_search",
        strict_expr=ALL(
            P("information_expected_later"),
            P("commitment_deferred_until_information"),
            P("irreversible_commitment_present"),
        ),
        cue_expr=ALL(
            P("information_expected_later"),
            P("irreversible_commitment_present"),
        ),
        role="theory_linked",
        optional_ids=(
            "specific_evidence_obtainable",
            "future_options_deliberately_restricted",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m22_sequential_search_with_exit",
        label="依次尝试并按预设条件停止",
        description="把备选行动排成序列逐一尝试，并在明确条件满足时停止搜索。",
        group_id="time_search",
        strict_expr=ALL(
            P("alternative_actions_identified"),
            P("ordered_action_sequence"),
            P("stopping_condition_stated"),
        ),
        cue_expr=ALL(
            P("ordered_action_sequence"),
            P("stopping_condition_stated"),
        ),
        role="theory_linked",
        optional_ids=(
            "hard_resource_limit",
            "specific_evidence_obtainable",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m23_learn_or_use_allocation",
        label="在尝试新项和使用已知项之间分配机会",
        description="有限机会被明确分配给探索未知选项和继续使用已知选项。",
        group_id="time_search",
        strict_expr=ALL(
            P("opportunities_split_between_new_and_known"),
            P("resource_allocated_across_uses"),
        ),
        cue_expr=P("opportunities_split_between_new_and_known"),
        role="theory_linked",
        optional_ids=(
            "alternative_actions_identified",
            "stopping_condition_stated",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m24_target_error_correction",
        label="持续监测偏差并施加反向纠正",
        description="重复观察偏离，在偏差出现时采取会抵消进一步偏离的纠正行动。",
        group_id="dynamics",
        strict_expr=ALL(
            P("repeated_monitoring"),
            P("correction_triggered_by_deviation"),
            P("change_counteracts_further_change"),
        ),
        cue_expr=ALL(
            P("repeated_monitoring"),
            P("correction_triggered_by_deviation"),
        ),
        role="theory_linked",
        optional_ids=(
            "minimum_acceptable_outcome_stated",
            "objective_direction_stated",
            "outcome_changes_next_action",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m25_positive_recursive_amplification",
        label="结果回流并放大原有变化",
        description="行动改变后续结果，结果再改变下一行动，而且这种回流会进一步放大变化。",
        group_id="dynamics",
        strict_expr=ALL(
            P("action_changes_later_outcome"),
            P("outcome_changes_next_action"),
            P("change_amplifies_further_change"),
        ),
        cue_expr=ALL(
            P("outcome_changes_next_action"),
            P("change_amplifies_further_change"),
        ),
        role="theory_linked",
        optional_ids=(
            "threshold_causes_qualitative_change",
            "state_persists_without_intervention",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m26_recurrent_state_persistence",
        label="受小扰动后仍回到持续状态",
        description="状态会自行持续，并在小幅扰动后返回原有状态附近。",
        group_id="dynamics",
        strict_expr=ALL(
            P("state_persists_without_intervention"),
            P("state_returns_after_small_disturbance"),
        ),
        cue_expr=P("state_persists_without_intervention"),
        role="theory_linked",
        optional_ids=(
            "outcome_changes_next_action",
            "change_amplifies_further_change",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m27_parameter_driven_regime_change",
        label="外部参数越过阈值后改变状态稳定性",
        description="外部参数变化跨过临界点，引起定性状态变化和稳定性重组。",
        group_id="dynamics",
        strict_expr=ALL(
            P("threshold_causes_qualitative_change"),
            P("external_parameter_changes_regime_stability"),
        ),
        cue_expr=P("threshold_causes_qualitative_change"),
        role="theory_linked",
        optional_ids=("state_transition_described",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m28_history_conditioned_persistence",
        label="过去路径使相同条件导向不同状态",
        description="过去的行动序列限制当前选择，并使相同当前条件因历史不同而对应不同状态。",
        group_id="dynamics",
        strict_expr=ALL(
            P("past_sequence_limits_current_options"),
            P("same_conditions_different_state_due_to_history"),
        ),
        cue_expr=P("past_sequence_limits_current_options"),
        role="theory_linked",
        optional_ids=("state_persists_without_intervention",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m29_current_state_sufficient_transition",
        label="当前状态足以确定下一步转移结构",
        description="过程由离散状态转移描述，给定当前状态后，更早历史不再提供额外转移信息。",
        group_id="dynamics",
        strict_expr=ALL(
            P("state_transition_described"),
            P("earlier_history_irrelevant_given_current_state"),
        ),
        cue_expr=P("state_transition_described"),
        role="theory_linked",
        optional_ids=("outcome_likelihood_assessed",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m30_intermittent_payoff_maintenance",
        label="间歇且不可预测的后果维持行为",
        description="行为复发受其后果维持，而且该后果间歇出现、时机不可预测。",
        group_id="learning",
        strict_expr=ALL(
            P("consequence_changes_behavior_recurrence"),
            P("consequence_intermittent"),
            P("consequence_unpredictable"),
        ),
        cue_expr=ALL(
            P("consequence_changes_behavior_recurrence"),
            P("consequence_intermittent"),
        ),
        role="theory_linked",
        optional_ids=("action_changes_later_outcome",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m31_payoff_removal_extinction",
        label="移除行为后果使行为减少",
        description="行为是否复发取决于后果，并且移除该后果会使行为减少。",
        group_id="learning",
        strict_expr=ALL(
            P("consequence_changes_behavior_recurrence"),
            P("consequence_removal_reduces_behavior"),
        ),
        cue_expr=P("consequence_removal_reduces_behavior"),
        role="theory_linked",
        optional_ids=("repeated_monitoring",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m32_surprise_guided_revision",
        label="预期与实际的差距推动更新",
        description="明确比较预期和实际结果，并规定依据二者差距修改判断。",
        group_id="learning",
        strict_expr=ALL(
            P("expected_actual_gap_identified"),
            P("belief_revision_condition"),
        ),
        cue_expr=P("expected_actual_gap_identified"),
        role="theory_linked",
        optional_ids=(
            "outcome_changes_next_action",
            "outcome_value_assessed",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m33_objective_under_binding_limits",
        label="在绑定约束下追求明确目标",
        description="存在明确的优化方向，同时存在资源或规则上的硬约束。",
        group_id="constraints",
        strict_expr=ALL(
            P("objective_direction_stated"),
            ANY(P("hard_resource_limit"), P("nonresource_binding_rule")),
        ),
        cue_expr=ALL(
            P("objective_direction_stated"),
            P("resource_allocated_across_uses"),
        ),
        role="theory_linked",
        optional_ids=(
            "resource_allocated_across_uses",
            "incremental_effect_of_extra_input",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m34_declining_incremental_return",
        label="额外投入的增量收益随投入下降",
        description="不仅比较下一单位投入的效果，还明确指出增量收益会随投入增加而下降。",
        group_id="constraints",
        strict_expr=ALL(
            P("incremental_effect_of_extra_input"),
            P("incremental_benefit_declines"),
        ),
        cue_expr=P("incremental_effect_of_extra_input"),
        role="theory_linked",
        optional_ids=(
            "resource_allocated_across_uses",
            "objective_direction_stated",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="m35_enforced_future_self_restriction",
        label="预见未来偏离并设置可执行自我约束",
        description="当前自我预期未来会偏离目标，因而主动限制未来选项，并设置难以撤销的约束。",
        group_id="constraints",
        strict_expr=ALL(
            P("future_self_expected_to_deviate"),
            P("future_options_deliberately_restricted"),
            ANY(P("nonresource_binding_rule"), P("irreversible_commitment_present")),
        ),
        cue_expr=ALL(
            P("future_options_deliberately_restricted"),
            P("irreversible_commitment_present"),
        ),
        role="theory_linked",
        optional_ids=("outcomes_at_different_times_compared",),
        exclude_expr=None,
    ),
)


COVERAGE_ONLY_MECHANISMS: tuple[MechanismDef, ...] = (
    MechanismDef(
        id="c01_multiobjective_prioritization",
        label="多个目标之间明确排序",
        description="文本同时承认多个目标，并明确何者优先或如何处理冲突。",
        group_id="coverage",
        strict_expr=ALL(
            P("multiple_objectives_stated"),
            P("priority_between_objectives"),
        ),
        cue_expr=P("multiple_objectives_stated"),
        role="coverage_only",
        optional_ids=("alternatives_compared",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="c02_multicausal_diagnosis",
        label="对并存原因进行证据化诊断",
        description="允许多个原因同时存在，并提出能够帮助判断这些原因的具体证据。",
        group_id="coverage",
        strict_expr=ALL(
            P("multiple_coexisting_causes"),
            P("specific_evidence_obtainable"),
        ),
        cue_expr=P("multiple_coexisting_causes"),
        role="coverage_only",
        optional_ids=(
            "hidden_external_condition",
            "belief_revision_condition",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="c03_feasible_implementation",
        label="按可行性、前提和可控性筛选行动",
        description="行动不只被提出，还根据实现前提或可控范围接受可行性检查。",
        group_id="coverage",
        strict_expr=ALL(
            P("action_feasibility_assessed"),
            ANY(P("prerequisite_or_dependency"), P("controllability_limit")),
        ),
        cue_expr=ALL(
            P("alternative_actions_identified"),
            P("action_feasibility_assessed"),
        ),
        role="coverage_only",
        optional_ids=("ordered_action_sequence",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="c04_power_dependence_constraint",
        label="权力不对称与依赖共同限制选择",
        description="一方拥有更高决策权，同时另一方在资源或机会方面依赖前者。",
        group_id="coverage",
        strict_expr=ALL(
            P("decision_authority_unequal"),
            P("one_party_depends_on_other"),
        ),
        cue_expr=P("decision_authority_unequal"),
        role="coverage_only",
        optional_ids=(
            "nonresource_binding_rule",
            "controllability_limit",
        ),
        exclude_expr=None,
    ),
    MechanismDef(
        id="c05_distributional_normative_check",
        label="检查第三方影响与非总量规范",
        description="考察后果怎样分配到不同人，并使用权利、公平或程序等非总量标准。",
        group_id="coverage",
        strict_expr=ALL(
            P("third_party_affected"),
            P("consequences_distributed_across_parties"),
            P("nonaggregate_normative_criterion"),
        ),
        cue_expr=ALL(
            P("third_party_affected"),
            P("consequences_distributed_across_parties"),
        ),
        role="coverage_only",
        optional_ids=("multiple_objectives_stated",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="c06_source_credibility_check",
        label="在取证时检查来源可靠性",
        description="不仅提出取得证据，还明确评估证据来源是否可信。",
        group_id="coverage",
        strict_expr=ALL(
            P("specific_evidence_obtainable"),
            P("source_reliability_considered"),
        ),
        cue_expr=P("source_reliability_considered"),
        role="coverage_only",
        optional_ids=("evidence_discriminates_hypotheses",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="c07_direct_information_coordination",
        label="通过直接询问缩小信息差",
        description="双方存在信息差，并通过直接询问或澄清取得信息。",
        group_id="coverage",
        strict_expr=ALL(
            P("information_gap_between_parties"),
            P("direct_information_request"),
        ),
        cue_expr=P("direct_information_request"),
        role="coverage_only",
        optional_ids=("multiple_parties_present",),
        exclude_expr=None,
    ),
    MechanismDef(
        id="c08_sunk_cost_correction",
        label="把不可追回投入排除出未来比较",
        description="承认过去投入不可追回，并在比较当前备选方案时不让它支配未来选择。",
        group_id="coverage",
        strict_expr=ALL(
            P("irrecoverable_past_cost_treated_irrelevant"),
            P("alternatives_compared"),
        ),
        cue_expr=P("irrecoverable_past_cost_treated_irrelevant"),
        role="coverage_only",
        optional_ids=("outcome_value_assessed",),
        exclude_expr=None,
    ),
)


MECHANISMS: tuple[MechanismDef, ...] = (
    THEORY_LINKED_MECHANISMS + COVERAGE_ONLY_MECHANISMS
)
MECHANISMS_BY_ID = {mechanism.id: mechanism for mechanism in MECHANISMS}
MECHANISM_IDS = tuple(mechanism.id for mechanism in MECHANISMS)
COVERAGE_ONLY_IDS = frozenset(
    mechanism.id for mechanism in COVERAGE_ONLY_MECHANISMS
)


FRAMEWORKS: tuple[FrameworkDef, ...] = (
    FrameworkDef(
        id="bayesian_inference",
        label="Bayesian inference",
        family="Bayesian inference",
        description="依据有区分力的新证据修正对隐藏状态的判断。",
        strict_expr=M("m01_hidden_evidence_revision"),
        cue_expr=M("m01_hidden_evidence_revision"),
        context_only=False,
    ),
    FrameworkDef(
        id="signal_detection",
        label="Signal detection",
        family="Bayesian inference",
        description="区分稳定信号与偶然噪声。",
        strict_expr=M("m02_pattern_reliability_check"),
        cue_expr=M("m02_pattern_reliability_check"),
        context_only=False,
    ),
    FrameworkDef(
        id="costly_signaling",
        label="Costly signaling",
        family="Signaling / screening",
        description="可观察行动揭示信息，且行动成本和难模仿性支撑可信度。",
        strict_expr=ALL(
            M("m03_action_based_disclosure"),
            M("m04_cost_backed_credibility"),
        ),
        cue_expr=ANY(
            M("m03_action_based_disclosure"),
            M("m04_cost_backed_credibility"),
        ),
        context_only=False,
    ),
    FrameworkDef(
        id="screening",
        label="Screening",
        family="Signaling / screening",
        description="不了解情况的一方设计互动以诱发另一方揭示信息。",
        strict_expr=M("m05_designed_revelation"),
        cue_expr=M("m05_designed_revelation"),
        context_only=False,
    ),
    FrameworkDef(
        id="information_asymmetry_bare",
        label="Information asymmetry (unresolved)",
        family="Information theory / asymmetry",
        description="信息差被明确保留为尚未解决的背景条件。",
        strict_expr=M("m06_explicitly_unresolved_gap"),
        cue_expr=M("m06_explicitly_unresolved_gap"),
        context_only=True,
    ),
    FrameworkDef(
        id="information_cascade",
        label="Information cascade / contagion",
        family="Network / contagion",
        description="社会观察压过私人证据并在人群中接续传播。",
        strict_expr=M("m07_social_evidence_override"),
        cue_expr=M("m07_social_evidence_override"),
        context_only=False,
    ),
    FrameworkDef(
        id="nash_equilibrium",
        label="Strategic equilibrium",
        family="Nash / strategic equilibrium",
        description="相互依赖的多方处于任何一方都无法通过单方面改变而获益的稳定选择。",
        strict_expr=ALL(
            M("m08_strategic_interdependence"),
            M("m10_mutual_stability"),
        ),
        cue_expr=ALL(
            M("m08_strategic_interdependence"),
            M("m09_response_contingency"),
        ),
        context_only=False,
    ),
    FrameworkDef(
        id="repeated_game_reputation",
        label="Repeated interaction / reputation",
        family="Nash / strategic equilibrium",
        description="未来重复互动和未来对待改变当前战略。",
        strict_expr=ALL(
            M("m08_strategic_interdependence"),
            M("m11_future_round_contingency"),
        ),
        cue_expr=M("m11_future_round_contingency"),
        context_only=False,
    ),
    FrameworkDef(
        id="bargaining",
        label="Bargaining",
        family="Bargaining / negotiation",
        description="相互依赖的多方参照退出条件分配可分利益。",
        strict_expr=ALL(
            M("m08_strategic_interdependence"),
            M("m12_negotiable_surplus_division"),
        ),
        cue_expr=M("m12_negotiable_surplus_division"),
        context_only=False,
    ),
    FrameworkDef(
        id="minimax_worst_case",
        label="Worst-case guarding",
        family="Nash / strategic equilibrium",
        description="针对对方最不利行动进行底线规划。",
        strict_expr=ALL(
            M("m08_strategic_interdependence"),
            M("m13_adversarial_floor_planning"),
        ),
        cue_expr=M("m13_adversarial_floor_planning"),
        context_only=False,
    ),
    FrameworkDef(
        id="principal_agent",
        label="Principal-agent",
        family="Principal-agent / mechanism design",
        description="委托、利益错位和隐藏行动或类型同时存在。",
        strict_expr=M("m14_delegated_hidden_conflict"),
        cue_expr=M("m14_delegated_hidden_conflict"),
        context_only=False,
    ),
    FrameworkDef(
        id="mechanism_design",
        label="Mechanism / incentive design",
        family="Principal-agent / mechanism design",
        description="通过改变规则和行动后果重塑参与者行为。",
        strict_expr=M("m15_incentive_rule_intervention"),
        cue_expr=M("m15_incentive_rule_intervention"),
        context_only=False,
    ),
    FrameworkDef(
        id="expected_utility",
        label="Expected utility",
        family="Expected utility / decision theory",
        description="联合比较结果概率、结果价值和行动方案。",
        strict_expr=M("m16_probability_value_comparison"),
        cue_expr=M("m16_probability_value_comparison"),
        context_only=False,
    ),
    FrameworkDef(
        id="prospect_reference_dependence",
        label="Reference dependence",
        family="Prospect theory / behavioural",
        description="相对于参照基线评价得失，并体现得失权重不对称。",
        strict_expr=M("m17_baseline_relative_valuation"),
        cue_expr=M("m17_baseline_relative_valuation"),
        context_only=False,
    ),
    FrameworkDef(
        id="portfolio_diversification",
        label="Diversification",
        family="Portfolio / risk",
        description="在非完全同步的选项之间分散风险暴露。",
        strict_expr=M("m18_risk_exposure_spreading"),
        cue_expr=M("m18_risk_exposure_spreading"),
        context_only=False,
    ),
    FrameworkDef(
        id="risk_of_ruin",
        label="Downside protection",
        family="Portfolio / risk",
        description="优先避免跌破不可接受的损失底线。",
        strict_expr=M("m19_catastrophic_floor_protection"),
        cue_expr=M("m19_catastrophic_floor_protection"),
        context_only=False,
    ),
    FrameworkDef(
        id="intertemporal_discounting",
        label="Intertemporal tradeoff",
        family="Intertemporal discounting",
        description="时间距离本身改变结果的主观价值。",
        strict_expr=M("m20_time_separated_value_comparison"),
        cue_expr=M("m20_time_separated_value_comparison"),
        context_only=False,
    ),
    FrameworkDef(
        id="option_value_waiting",
        label="Option value of waiting",
        family="Optimal stopping / search / real options",
        description="为等待信息而暂缓难以逆转的承诺。",
        strict_expr=M("m21_informative_deferral"),
        cue_expr=M("m21_informative_deferral"),
        context_only=False,
    ),
    FrameworkDef(
        id="optimal_stopping",
        label="Sequential search with a stopping rule",
        family="Optimal stopping / search / real options",
        description="依次搜索备选行动并按预设条件停止。",
        strict_expr=M("m22_sequential_search_with_exit"),
        cue_expr=M("m22_sequential_search_with_exit"),
        context_only=False,
    ),
    FrameworkDef(
        id="explore_exploit",
        label="Explore versus exploit",
        family="Optimal stopping / search / real options",
        description="在学习未知选项和使用已知选项之间分配有限机会。",
        strict_expr=M("m23_learn_or_use_allocation"),
        cue_expr=M("m23_learn_or_use_allocation"),
        context_only=False,
    ),
    FrameworkDef(
        id="feedback_control",
        label="Feedback control",
        family="Feedback control",
        description="持续监测偏差并施加抵消偏差的纠正行动。",
        strict_expr=M("m24_target_error_correction"),
        cue_expr=M("m24_target_error_correction"),
        context_only=False,
    ),
    FrameworkDef(
        id="self_reinforcing_dynamics",
        label="Self-reinforcing dynamics",
        family="Dynamical systems / attractor",
        description="结果回流到后续行动并进一步放大原有变化。",
        strict_expr=M("m25_positive_recursive_amplification"),
        cue_expr=M("m25_positive_recursive_amplification"),
        context_only=False,
    ),
    FrameworkDef(
        id="attractor_stuck_state",
        label="Persistent state / attractor",
        family="Dynamical systems / attractor",
        description="状态自行持续，并在小扰动后返回原状态附近。",
        strict_expr=M("m26_recurrent_state_persistence"),
        cue_expr=M("m26_recurrent_state_persistence"),
        context_only=False,
    ),
    FrameworkDef(
        id="bifurcation_tipping",
        label="Threshold / tipping",
        family="Bifurcation / catastrophe / threshold",
        description="外部参数越过阈值后改变状态和稳定性。",
        strict_expr=M("m27_parameter_driven_regime_change"),
        cue_expr=M("m27_parameter_driven_regime_change"),
        context_only=False,
    ),
    FrameworkDef(
        id="path_dependence_hysteresis",
        label="Path dependence",
        family="Dynamical systems / attractor",
        description="历史路径限制当前选项，并使相同条件对应不同状态。",
        strict_expr=M("m28_history_conditioned_persistence"),
        cue_expr=M("m28_history_conditioned_persistence"),
        context_only=False,
    ),
    FrameworkDef(
        id="markov_state_transition",
        label="State transition",
        family="Markov / dynamic programming",
        description="给定当前状态后，更早历史不再改变下一步转移结构。",
        strict_expr=M("m29_current_state_sufficient_transition"),
        cue_expr=M("m29_current_state_sufficient_transition"),
        context_only=False,
    ),
    FrameworkDef(
        id="operant_conditioning",
        label="Reinforcement of behaviour",
        family="Reinforcement learning / conditioning",
        description="行为由间歇后果维持，或在移除后果后减少。",
        strict_expr=ANY(
            M("m30_intermittent_payoff_maintenance"),
            M("m31_payoff_removal_extinction"),
        ),
        cue_expr=ANY(
            M("m30_intermittent_payoff_maintenance"),
            M("m31_payoff_removal_extinction"),
        ),
        context_only=False,
    ),
    FrameworkDef(
        id="prediction_error_learning",
        label="Prediction-error learning",
        family="Reinforcement learning / conditioning",
        description="预期和实际结果之间的差距推动更新。",
        strict_expr=M("m32_surprise_guided_revision"),
        cue_expr=M("m32_surprise_guided_revision"),
        context_only=False,
    ),
    FrameworkDef(
        id="constrained_optimization",
        label="Constrained optimisation",
        family="Constrained optimization",
        description="在绑定约束下追求明确的目标方向。",
        strict_expr=M("m33_objective_under_binding_limits"),
        cue_expr=M("m33_objective_under_binding_limits"),
        context_only=False,
    ),
    FrameworkDef(
        id="diminishing_returns",
        label="Marginal reasoning",
        family="Constrained optimization",
        description="额外投入的增量收益会随投入增加而下降。",
        strict_expr=M("m34_declining_incremental_return"),
        cue_expr=M("m34_declining_incremental_return"),
        context_only=False,
    ),
    FrameworkDef(
        id="commitment_device",
        label="Commitment device",
        family="Commitment",
        description="预见未来自我偏离并设置可执行、难撤销的自我约束。",
        strict_expr=M("m35_enforced_future_self_restriction"),
        cue_expr=M("m35_enforced_future_self_restriction"),
        context_only=False,
    ),
)


FRAMEWORKS_BY_ID = {framework.id: framework for framework in FRAMEWORKS}
FRAMEWORK_IDS = tuple(framework.id for framework in FRAMEWORKS)
FRAMEWORK_CONTEXT_IDS = frozenset(
    framework.id for framework in FRAMEWORKS if framework.context_only
)
