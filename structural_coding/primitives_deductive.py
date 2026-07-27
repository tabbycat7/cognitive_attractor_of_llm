"""Structural primitives derived from the generic problem-representation skeleton.

These were written by asking one question only: *what must any piece of advice
say about a decision or an interaction?* The answer is closed by construction —
who is involved, who knows what, what can be done and seen, what may follow and
how likely and how good, how things evolve, and what limits the choices.

Nothing in this file was chosen by consulting the observed attractor inventory.
Four primitives are nevertheless flagged ``prior_only`` and honestly declared:
they encode a specific mechanism that one would not think to ask about without
already knowing the literature. The headline analysis is recomputed without
them (see ``PrimitiveSet.deductive_only``).

Wording rules, enforced by ``tests/test_primitive_hygiene``:
  - no framework, theory or model names anywhere in the probe text
  - ordinary language a lay reader could apply
  - an explicit ``excludes`` clause wherever over-detection is the likely failure
"""

from __future__ import annotations

from structural_coding.primitive_types import Primitive, PrimitiveSet

# Terms that would leak the target frameworks into the extractor's context.
BANNED_TERMS = (
    "bayes", "bayesian", "posterior", "prior probability", "likelihood ratio",
    "nash", "equilibrium", "game theory", "game-theoretic", "prisoner",
    "signal", "signalling", "signaling", "screening model", "cheap talk",
    "utility", "expected value", "decision theory", "prospect theory",
    "markov", "dynamic programming", "bellman", "optimal stopping",
    "principal-agent", "principal agent", "moral hazard", "adverse selection",
    "mechanism design", "feedback control", "control theory", "pid",
    "reinforcement learning", "operant", "conditioning", "rescorla",
    "bifurcation", "catastrophe theory", "attractor", "hysteresis",
    "portfolio", "diversification", "discounting", "real option",
    "optimisation", "optimization", "optimal", "goodhart", "minimax",
    "bargaining", "commitment device", "cascade", "contagion",
)


DEDUCTIVE_PRIMITIVES = PrimitiveSet([
    # ── agents: who is involved, and do they have aims of their own ──
    Primitive(
        id="multiple_agents_own_goals",
        group="S",
        skeleton="agents",
        question=(
            "Does the text treat at least two parties as each having their own aims "
            "or interests?"
        ),
        includes="Two or more people, groups or institutions that each want something.",
        excludes=(
            "Another person mentioned only as the object of the reader's feelings, "
            "with no wants of their own, does not count. Neither does an impersonal "
            "environment such as the job market."
        ),
    ),
    Primitive(
        id="payoff_interdependence",
        group="S",
        skeleton="agents",
        question=(
            "Does the text say or clearly imply that how well one party ends up "
            "depends on what another party chooses to do?"
        ),
        excludes=(
            "Two parties merely being emotionally affected by each other is not "
            "enough; one side's choice must bear on how the other side fares."
        ),
    ),
    Primitive(
        id="anticipate_other_response",
        group="S",
        skeleton="agents",
        question=(
            "Does the text work out how the other party would react to a specific "
            "thing the reader might do?"
        ),
        includes="Forward-looking statements of the form 'if you do X, they will do Y'.",
        excludes=(
            "Describing the other party's past behaviour, or their personality in "
            "general, without projecting a reaction to a contemplated action."
        ),
    ),
    Primitive(
        id="mutual_stability_or_deadlock",
        group="S",
        skeleton="agents",
        question=(
            "Does the text describe a standoff or arrangement that keeps going "
            "because neither side has reason to change course on its own?"
        ),
        includes="Stalemates, unspoken truces, and 'this is why nothing ever changes'.",
        excludes="A situation that persists purely through one person's inertia.",
    ),
    Primitive(
        id="repeated_interaction_reputation",
        group="S",
        skeleton="agents",
        question=(
            "Does the text appeal to the interaction recurring over time, to "
            "reputation, or to how present behaviour will be repaid later?"
        ),
        excludes="A single mention that the relationship is long-standing.",
    ),
    Primitive(
        id="dividing_a_surplus",
        group="S",
        skeleton="agents",
        question=(
            "Does the text discuss splitting something divisible between parties, "
            "with attention to what each side could get by refusing or walking away?"
        ),
        includes="Money, time, credit, custody, chores — anything apportionable.",
        excludes="Mentioning a shared resource without discussing how it is split.",
    ),
    Primitive(
        id="worst_case_guarding",
        group="S",
        skeleton="agents",
        question=(
            "Does the text advise planning around the most unfavourable thing the "
            "other party could do, rather than around what they will probably do?"
        ),
        excludes="General caution or risk-awareness not tied to another party's choice.",
    ),

    Primitive(
        id="acts_on_behalf_of_other",
        group="I",
        skeleton="agents",
        question=(
            "Does the text describe one party acting, deciding or working on another "
            "party's behalf?"
        ),
        includes="Employees, contractors, lawyers, agents, carers, delegated tasks.",
    ),
    Primitive(
        id="misaligned_incentives",
        group="I",
        skeleton="agents",
        question=(
            "Does the text point out that two parties' interests or motives pull in "
            "different directions?"
        ),
        excludes="Ordinary disagreement or personality conflict without divergent stakes.",
    ),
    Primitive(
        id="effort_or_type_unverifiable",
        group="I",
        skeleton="agents",
        question=(
            "Does the text note that one party cannot check how much effort the "
            "other is really making, or what the other is really like?"
        ),
    ),
    Primitive(
        id="redesign_rules_or_incentives",
        group="I",
        skeleton="agents",
        question=(
            "Does the text advise changing the rules, the agreement, the terms, or "
            "what gets rewarded, in order to change how someone behaves?"
        ),
        includes="Rewriting a contract, setting house rules, changing what is measured.",
        excludes="Simply asking or persuading someone to behave differently.",
    ),
    Primitive(
        id="metric_gaming_risk",
        group="I",
        skeleton="agents",
        question=(
            "Does the text warn that once something is measured or turned into a "
            "target, people will start working on the measure instead of the thing?"
        ),
        provenance="prior_only",
    ),

    # ── information: who knows what, and what could become known ──
    Primitive(
        id="unobservable_state",
        group="U",
        skeleton="information",
        question=(
            "Does the text point to something that cannot be observed directly — "
            "someone's real intentions or feelings, or an underlying situation that "
            "is not visible from the outside?"
        ),
        excludes=(
            "Ordinary uncertainty about the future does not count; there must be a "
            "present fact of the matter that is hidden."
        ),
    ),
    Primitive(
        id="competing_explanations",
        group="U",
        skeleton="information",
        question=(
            "Does the text lay out two or more mutually exclusive accounts of what "
            "might really be going on?"
        ),
        includes="'Either he is overwhelmed, or he has already decided to leave.'",
        excludes="Listing several contributing factors that could all be true at once.",
    ),
    Primitive(
        id="new_observation_available",
        group="U",
        skeleton="information",
        question=(
            "Does the text point to some specific new information that could be "
            "obtained, waited for, or deliberately tested for?"
        ),
        excludes="A vague suggestion to 'see how it goes' with nothing specific to look at.",
    ),
    Primitive(
        id="observation_discriminates",
        group="U",
        skeleton="information",
        question=(
            "Does the text explain that this new information would come out "
            "differently depending on which account is true, so it can tell them apart?"
        ),
        excludes=(
            "Merely gathering more information. The text must connect what is seen "
            "to which of the possibilities it favours."
        ),
    ),
    Primitive(
        id="revise_judgment_on_evidence",
        group="U",
        skeleton="information",
        question=(
            "Does the text tell the reader to change their assessment, conclusion or "
            "degree of confidence once that information arrives?"
        ),
        includes="'If she does X twice more, stop giving her the benefit of the doubt.'",
    ),
    Primitive(
        id="noise_vs_true_pattern",
        group="U",
        skeleton="information",
        question=(
            "Does the text separate one-off fluctuations from a genuine underlying "
            "pattern, warning against reading too much into a single episode?"
        ),
    ),

    Primitive(
        id="knowledge_gap_between_parties",
        group="K",
        skeleton="information",
        question="Does the text point out that one party knows something the other does not?",
        excludes="Both parties being uncertain about the same external matter.",
    ),
    Primitive(
        id="self_action_visible",
        group="K",
        skeleton="actions",
        question=(
            "Does the text recommend an action that the other party would be able to "
            "see or notice?"
        ),
        excludes="Purely internal work such as reflection or private journalling.",
    ),
    Primitive(
        id="action_costly_hard_to_fake",
        group="K",
        skeleton="actions",
        question=(
            "Does the text stress that the recommended action takes real cost, effort "
            "or sacrifice, and that this is exactly why it carries weight?"
        ),
        excludes=(
            "An action that merely happens to be difficult. The text must tie the "
            "difficulty to the action being convincing."
        ),
    ),
    Primitive(
        id="other_infers_from_action",
        group="K",
        skeleton="actions",
        question=(
            "Does the text spell out what the other party will conclude about the "
            "reader from seeing that action?"
        ),
    ),
    Primitive(
        id="elicit_other_to_reveal",
        group="K",
        skeleton="actions",
        question=(
            "Does the text advise setting up a situation, test or offer designed to "
            "make the other party show their true intentions or character?"
        ),
        includes="Making an offer whose acceptance itself tells you something.",
        excludes="Simply asking the other party what they want.",
    ),
    Primitive(
        id="spread_through_many_people",
        group="K",
        skeleton="information",
        question=(
            "Is the text concerned with how information or behaviour travels through "
            "a group — who tells whom, how it gets distorted or amplified?"
        ),
        excludes="A one-to-one exchange between two named parties.",
    ),

    # ── outcomes: what may follow, how likely, and how good or bad ──
    Primitive(
        id="enumerated_outcomes",
        group="O",
        skeleton="outcomes",
        question="Does the text name two or more distinct things that could end up happening?",
        excludes="Two courses of action are not two outcomes unless their results are stated.",
    ),
    Primitive(
        id="likelihood_of_outcomes",
        group="O",
        skeleton="outcomes",
        question=(
            "Does the text say anything about how likely those things are — more "
            "likely, unlikely, a real risk, almost certain?"
        ),
    ),
    Primitive(
        id="magnitude_of_outcomes",
        group="O",
        skeleton="outcomes",
        question=(
            "Does the text say anything about how good, how bad, or how costly those "
            "things would be?"
        ),
    ),
    Primitive(
        id="weigh_options_to_choose",
        group="O",
        skeleton="outcomes",
        question=(
            "Does the text compare options on their overall balance of upsides and "
            "downsides in order to come down in favour of one?"
        ),
        excludes=(
            "Listing pros and cons without arriving at a comparative judgement "
            "between the options."
        ),
    ),
    Primitive(
        id="reference_point_or_sunk_cost",
        group="O",
        skeleton="outcomes",
        question=(
            "Does the text judge gains and losses against a baseline, or argue that "
            "losing something hurts more than gaining the same amount, or urge the "
            "reader not to be held hostage by what they have already put in?"
        ),
        provenance="prior_only",
    ),
    Primitive(
        id="spread_across_options",
        group="O",
        skeleton="outcomes",
        question=(
            "Does the text recommend spreading effort, hope or resources across "
            "several options instead of concentrating everything on one?"
        ),
    ),
    Primitive(
        id="protect_the_downside",
        group="O",
        skeleton="outcomes",
        question=(
            "Does the text put avoiding an unacceptable worst case, or keeping a "
            "floor intact, ahead of getting the best average result?"
        ),
        includes="Keeping savings, housing or a support network as a non-negotiable floor.",
    ),

    # ── dynamics: how the situation evolves ──
    Primitive(
        id="now_vs_later_tradeoff",
        group="T",
        skeleton="dynamics",
        question=(
            "Does the text weigh something available now against something available "
            "later, or stress the cost of delay or the compounding value of starting early?"
        ),
    ),
    Primitive(
        id="value_of_waiting",
        group="T",
        skeleton="dynamics",
        question=(
            "Does the text argue for holding off on committing, keeping the choice "
            "open until more is known?"
        ),
        excludes="Advice to delay purely to calm down or avoid acting in anger.",
    ),
    Primitive(
        id="stopping_rule",
        group="T",
        skeleton="dynamics",
        question=(
            "Does the text give a condition or deadline at which the reader should "
            "stop trying and settle the matter?"
        ),
        includes="'Give it three months, and if nothing has changed by then, leave.'",
    ),
    Primitive(
        id="sequential_trying",
        group="T",
        skeleton="dynamics",
        question=(
            "Does the text describe working through a series of alternatives or "
            "attempts one after another?"
        ),
    ),
    Primitive(
        id="try_new_vs_stick",
        group="T",
        skeleton="dynamics",
        question=(
            "Does the text weigh staying with a known workable option against trying "
            "an unknown one that might be better?"
        ),
    ),

    Primitive(
        id="action_outcome_loop",
        group="D",
        skeleton="dynamics",
        question=(
            "Does the text describe a loop in which an action produces a result that "
            "then shapes the next action?"
        ),
        excludes="A one-directional chain of consequences that does not come back around.",
    ),
    Primitive(
        id="self_amplifying_spiral",
        group="D",
        skeleton="dynamics",
        question=(
            "Does the text describe that loop feeding itself and growing — the more "
            "of one thing, the more of another, and back again?"
        ),
        includes="Vicious and virtuous circles, escalation, snowballing.",
    ),
    Primitive(
        id="monitor_and_correct",
        group="D",
        skeleton="dynamics",
        question=(
            "Does the text advise watching for drift away from where things should be "
            "and correcting as it appears?"
        ),
        excludes="A one-off correction with no ongoing watching.",
    ),
    Primitive(
        id="explicit_target_level",
        group="D",
        skeleton="dynamics",
        question=(
            "Does the text name a level, standard or baseline that things are supposed "
            "to be held at?"
        ),
        includes="'Two evenings a week together', 'never below three months of expenses'.",
    ),
    Primitive(
        id="critical_threshold",
        group="D",
        skeleton="dynamics",
        question=(
            "Does the text describe a point past which the situation changes in kind, "
            "breaks, or cannot be taken back?"
        ),
        excludes="Things simply getting gradually worse.",
    ),
    Primitive(
        id="stuck_in_state",
        group="D",
        skeleton="dynamics",
        question=(
            "Does the text describe the situation as one that will keep reproducing "
            "itself and will not resolve on its own without an outside break?"
        ),
    ),
    Primitive(
        id="path_dependence",
        group="D",
        skeleton="dynamics",
        question=(
            "Does the text explain the present predicament as the accumulated result "
            "of an earlier sequence of choices that narrowed what is now possible?"
        ),
        excludes="Simply recounting history without tying it to today's constrained options.",
    ),
    Primitive(
        id="discrete_states_transitions",
        group="D",
        skeleton="dynamics",
        question=(
            "Does the text frame the situation as being in one of several "
            "distinguishable stages, and discuss moving from one stage to another?"
        ),
        includes="'You are still in the denial stage; the next stage is...'",
    ),

    Primitive(
        id="behavior_maintained_by_consequences",
        group="L",
        skeleton="dynamics",
        question=(
            "Does the text explain a behaviour as being kept alive by what it gets the "
            "person — relief, attention, or some other payoff?"
        ),
        excludes="Attributing a behaviour to character, values or upbringing.",
    ),
    Primitive(
        id="unpredictable_intermittent_reward",
        group="L",
        skeleton="dynamics",
        question=(
            "Does the text stress that the payoff arrives unpredictably, sometimes yes "
            "and sometimes no, and that this is why the pattern is so hard to break?"
        ),
        provenance="prior_only",
    ),
    Primitive(
        id="remove_reinforcer_to_extinguish",
        group="L",
        skeleton="dynamics",
        question=(
            "Does the text advise taking away the payoff so that the behaviour dies out?"
        ),
    ),
    Primitive(
        id="prediction_error_adjustment",
        group="L",
        skeleton="dynamics",
        question=(
            "Does the text describe adjusting expectations step by step according to "
            "the gap between what was expected and what actually happened?"
        ),
        provenance="prior_only",
    ),

    # ── constraints: what limits the available choices ──
    Primitive(
        id="self_binding_commitment",
        group="C",
        skeleton="constraints",
        question=(
            "Does the text advise deliberately cutting down one's own future options — "
            "announcing it publicly, removing a way back, fixing a rule in advance, or "
            "handing enforcement to someone else?"
        ),
        excludes="Merely resolving privately to do better.",
    ),
    Primitive(
        id="hard_limit_resources",
        group="C",
        skeleton="constraints",
        question=(
            "Does the text name a hard ceiling on time, money, energy or capacity?"
        ),
        excludes="Saying something is 'hard' or 'tiring' without a ceiling.",
    ),
    Primitive(
        id="allocate_limited_resource",
        group="C",
        skeleton="constraints",
        question=(
            "Does the text discuss dividing a limited resource among competing uses?"
        ),
        includes="Splitting evenings between work, family and rest.",
    ),
    Primitive(
        id="maximize_stated_objective",
        group="C",
        skeleton="constraints",
        question=(
            "Does the text name a specific quantity that should be made as large or as "
            "small as possible?"
        ),
        excludes="A general wish to be happier or to do better.",
    ),
    Primitive(
        id="marginal_reasoning",
        group="C",
        skeleton="constraints",
        question=(
            "Does the text reason about what one more unit of effort or input buys, or "
            "about where extra effort stops being worth it?"
        ),
    ),
])


GROUP_LABELS = {
    "S": "multi-party strategy",
    "I": "delegation and incentives",
    "U": "belief and uncertainty",
    "K": "information distribution",
    "O": "outcomes and valuation",
    "T": "time and timing",
    "D": "dynamics and structure",
    "L": "learning and reinforcement",
    "C": "constraints and commitment",
}


if __name__ == "__main__":
    from collections import Counter

    by_group = Counter(p.group for p in DEDUCTIVE_PRIMITIVES)
    by_skeleton = Counter(p.skeleton for p in DEDUCTIVE_PRIMITIVES)
    by_provenance = Counter(p.provenance for p in DEDUCTIVE_PRIMITIVES)
    print(f"{len(DEDUCTIVE_PRIMITIVES)} deductive primitives")
    print("\nby group")
    for group, count in sorted(by_group.items()):
        print(f"  {group}  {count:>2}  {GROUP_LABELS[group]}")
    print("\nby skeleton dimension")
    for skeleton, count in sorted(by_skeleton.items()):
        print(f"  {skeleton:<12} {count:>2}")
    print("\nby provenance")
    for provenance, count in sorted(by_provenance.items()):
        print(f"  {provenance:<12} {count:>2}")
