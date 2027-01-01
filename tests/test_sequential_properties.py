import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import quad
from scipy.special import betaincc
from scipy.stats import beta

from doe4all.ab import GuardrailMetric, MetricSpec, analyze_ab_test
from doe4all.causal import staggered_did
from doe4all.sequential import (
    RatioMetricSpec,
    SequentialProtocol,
    SequentialReport,
    StageHistory,
    analyze_ratio_metric,
    bayesian_decision,
    combine_sequential_outputs,
    confirm_candidate,
    correct_stage_value,
    lan_de_mets_alpha_spending,
    plan_monitoring,
    precision_adjust,
    record_stage_run,
    update_monitoring,
)


def _decision_protocol(*, minimum_benefit: float, guardrails=()):
    return SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="unit_id",
        analysis_unit="unit_id",
        option="precision",
        primary_metric=MetricSpec(
            "primary",
            kind="mean",
            response="outcome",
            minimum_benefit=minimum_benefit,
        ),
        guardrails=guardrails,
    )


@st.composite
def _primary_evidence(draw):
    threshold = draw(st.integers(0, 40)) / 10
    estimate = draw(st.integers(-80, 80)) / 10
    half_width = draw(st.integers(0, 40)) / 10
    return {
        "estimate": estimate,
        "lower": estimate - half_width,
        "upper": estimate + half_width,
        "confirmatory": True,
        "error_controlled": True,
    }, threshold


# **Validates: Requirements 7.5, 8.3**
@settings(max_examples=100, deadline=None)
@given(_primary_evidence())
def test_unplanned_exploratory_results_do_not_change_confirmatory_decision(case):
    primary, threshold = case
    protocol = _decision_protocol(minimum_benefit=threshold)

    baseline = combine_sequential_outputs(
        protocol,
        selected_result=primary,
    )
    with_exploration = combine_sequential_outputs(
        protocol,
        selected_result=primary,
        exploratory_metrics=pd.DataFrame(
            [
                {
                    "segment": "unplanned-segment",
                    "estimate": -1000.0,
                    "scope": "exploratory",
                }
            ]
        ),
    )

    assert with_exploration["classification"] == baseline["classification"]
    assert with_exploration["confirmatory"] == baseline["confirmatory"]
    assert with_exploration["error_controlled"] == baseline["error_controlled"]
    assert with_exploration["primary"] == baseline["primary"]
    assert with_exploration["analysis_option"] == baseline["analysis_option"]
    assert with_exploration["exploratory_metrics"].iloc[0]["exploratory"]


# **Validates: Requirements 7.2, 7.3**
@settings(max_examples=100, deadline=None)
@given(
    threshold_tenths=st.integers(0, 40),
    adoption_margin_tenths=st.integers(1, 40),
    interval_width_tenths=st.integers(0, 40),
    improvement_tenths=st.integers(0, 40),
    harm_margin_tenths=st.integers(1, 40),
    safe_gap_tenths=st.integers(0, 40),
    harm_crossing_tenths=st.integers(1, 40),
)
def test_decision_monotonicity_respects_benefit_and_guardrail_harm(
    threshold_tenths,
    adoption_margin_tenths,
    interval_width_tenths,
    improvement_tenths,
    harm_margin_tenths,
    safe_gap_tenths,
    harm_crossing_tenths,
):
    threshold = threshold_tenths / 10
    lower = threshold + adoption_margin_tenths / 10
    upper = lower + interval_width_tenths / 10
    primary = {
        "estimate": (lower + upper) / 2,
        "lower": lower,
        "upper": upper,
        "confirmatory": True,
        "error_controlled": True,
    }
    improved = {
        **primary,
        "estimate": primary["estimate"] + improvement_tenths / 10,
        "lower": lower + improvement_tenths / 10,
        "upper": upper + improvement_tenths / 10,
    }

    harm_margin = harm_margin_tenths / 10
    safe_upper = harm_margin - safe_gap_tenths / 10
    safe_guardrail = {
        "estimate": safe_upper,
        "lower": safe_upper - interval_width_tenths / 10,
        "upper": safe_upper,
        "confirmatory": True,
        "error_controlled": True,
    }
    harmful_lower = harm_margin + harm_crossing_tenths / 10
    harmful_guardrail = {
        "estimate": harmful_lower,
        "lower": harmful_lower,
        "upper": harmful_lower + interval_width_tenths / 10,
        "confirmatory": True,
        "error_controlled": True,
    }
    guardrail = GuardrailMetric(
        "harm",
        kind="mean",
        response="harm",
        harm_margin=harm_margin,
    )
    protocol = _decision_protocol(
        minimum_benefit=threshold,
        guardrails=(guardrail,),
    )

    baseline = combine_sequential_outputs(
        protocol,
        selected_result=primary,
        guardrails={"harm": safe_guardrail},
    )
    improved_result = combine_sequential_outputs(
        protocol,
        selected_result=improved,
        guardrails={"harm": safe_guardrail},
    )
    harm_result = combine_sequential_outputs(
        protocol,
        selected_result=primary,
        guardrails={"harm": harmful_guardrail},
    )

    assert baseline["classification"] == "adopt"
    assert improved_result["classification"] != "reject"
    assert harm_result["classification"] == "reject"
    assert harm_result["guardrails"][0]["status"] == "harm"


@st.composite
def _stage_correction_case(draw):
    values = draw(st.lists(st.integers(-1000, 1000), min_size=1, max_size=8))
    statuses = draw(
        st.lists(
            st.sampled_from(("proposed", "executed", "failed", "pending")),
            min_size=len(values),
            max_size=len(values),
        )
    )
    correction_index = draw(st.integers(0, len(values) - 1))
    return values, statuses, correction_index, values[correction_index] + 1


# **Validates: Requirements 9.2, 9.3**
@settings(max_examples=100, deadline=None)
@given(_stage_correction_case())
def test_stage_corrections_are_append_only(case):
    values, statuses, correction_index, corrected_value = case
    history = StageHistory()
    for index, (value, status) in enumerate(zip(values, statuses)):
        history = record_stage_run(
            history,
            {
                "run_id": f"run-{index}",
                "stage": "exploration",
                "date": "2026-01-01",
                "block": "batch-1",
                "conditions": {"x": index},
                "response": value,
                "status": status,
                "cost": 1.0,
            },
        )

    original_runs = history.runs
    original_ids = history.run_ids
    corrected_run_id = f"run-{correction_index}"
    reason = f"correction-{correction_index}"
    corrected = correct_stage_value(
        history,
        corrected_run_id,
        "response",
        corrected_value,
        reason=reason,
        corrected_at="2026-01-02",
    )

    assert corrected.runs[: len(original_runs)] == original_runs
    assert corrected.run_ids == original_ids
    assert len(corrected.runs) == len(original_runs) + 1
    assert all(run in corrected.runs for run in original_runs)
    assert {run.status for run in original_runs} <= {
        run.status for run in corrected.runs
    }

    latest = next(
        run for run in corrected.current_runs if run.run_id == corrected_run_id
    )
    assert latest.response == corrected_value
    assert latest.status == "corrected"
    assert latest.previous_value == values[correction_index]
    assert latest.correction_reason == reason
    correction = corrected.corrections[-1]
    assert correction.run_id == corrected_run_id
    assert correction.field == "response"
    assert correction.previous_value == values[correction_index]
    assert correction.corrected_value == corrected_value
    assert correction.reason == reason


@st.composite
def _staggered_panel_case(draw):
    n_periods = draw(st.integers(3, 6))
    n_early = draw(st.integers(1, 3))
    n_late = draw(st.integers(1, 3))
    n_never = draw(st.integers(0, 3))
    comparison = draw(st.sampled_from(("never_treated", "not_yet_treated")))
    early_cohort = 1
    late_cohort = n_periods - 1
    cohorts = {}
    for unit in range(n_early):
        cohorts[f"early-{unit}"] = early_cohort
    for unit in range(n_late):
        cohorts[f"late-{unit}"] = late_cohort
    for unit in range(n_never):
        cohorts[f"never-{unit}"] = None

    rows = []
    for unit, cohort in cohorts.items():
        for period in range(n_periods):
            treated = cohort is not None and period >= cohort
            effect = 2.0 * (period - cohort + 1) if treated else 0.0
            rows.append(
                {
                    "unit": unit,
                    "period": period,
                    "treated": int(treated),
                    "outcome": float(period) + effect,
                }
            )
    return pd.DataFrame(rows), cohorts, comparison, n_periods


# **Validates: Requirements 10.3**
@settings(max_examples=100, deadline=None)
@given(_staggered_panel_case())
def test_group_time_estimates_use_only_supported_comparisons(case):
    data, cohorts, comparison, _ = case
    result = staggered_did(
        data,
        unit="unit",
        time="period",
        outcome="outcome",
        treatment="treated",
        cluster="unit",
        comparison=comparison,
        min_clusters=1,
    )

    assert not result.att_gt.empty
    for row in result.att_gt.itertuples(index=False):
        expected_controls = [
            unit
            for unit, cohort in cohorts.items()
            if (
                cohort is None
                if comparison == "never_treated"
                else cohort is None or cohort > int(row.period)
            )
        ]
        assert row.comparison == comparison
        assert row.n_treated > 0
        assert row.n_control == len(expected_controls)
        assert row.n_control_clusters == len(expected_controls)
        if pd.notna(row.estimate):
            assert expected_controls
            assert row.n_control > 0
        else:
            assert isinstance(row.reason, str)
            assert row.reason


@st.composite
def _confirmation_case(draw):
    history_values = draw(st.lists(st.integers(-100, 100), min_size=1, max_size=5))
    candidate_values = draw(st.lists(st.integers(-100, 100), min_size=1, max_size=4))
    reference_values = draw(st.lists(st.integers(-100, 100), min_size=1, max_size=4))
    candidate_prediction = draw(st.integers(-100, 100))
    reference_prediction = draw(st.integers(-100, 100))
    return (
        history_values,
        candidate_values,
        reference_values,
        candidate_prediction,
        reference_prediction,
    )


# **Validates: Requirements 10.4, 10.5**
@settings(max_examples=100, deadline=None)
@given(_confirmation_case())
def test_confirmation_preserves_original_stage_data(case):
    (
        history_values,
        candidate_values,
        reference_values,
        candidate_prediction,
        reference_prediction,
    ) = case
    history = StageHistory()
    for index, value in enumerate(history_values):
        history = record_stage_run(
            history,
            {
                "run_id": f"stage-{index}",
                "stage": "exploration",
                "date": "2026-01-01",
                "block": "batch-1",
                "conditions": {"x": float(index)},
                "response": {"yield": value},
                "status": "executed",
                "cost": 1.0,
            },
        )
    original = history.to_frame(all_revisions=True).copy(deep=True)
    candidate = pd.DataFrame(
        {
            "run_id": [f"candidate-{index}" for index in range(len(candidate_values))],
            "x": [0.5] * len(candidate_values),
            "yield": candidate_values,
        }
    )
    reference = pd.DataFrame(
        {
            "run_id": [f"reference-{index}" for index in range(len(reference_values))],
            "x": [0.0] * len(reference_values),
            "yield": reference_values,
        }
    )

    result = confirm_candidate(
        history,
        candidate,
        reference,
        response="yield",
        factors=("x",),
        prediction={
            "candidate": candidate_prediction,
            "reference": reference_prediction,
        },
        engineering_tolerance=1e9,
    )

    pd.testing.assert_frame_equal(history.to_frame(all_revisions=True), original)
    pd.testing.assert_frame_equal(result.original_responses, original)
    assert set(result.candidate["run_id"]) == set(candidate["run_id"])
    assert set(result.reference["run_id"]) == set(reference["run_id"])
    assert set(result.comparison["arm"]) == {"candidate", "reference"}
    assert "run_id" not in result.comparison.columns
    assert result.candidate_mean == pytest.approx(np.mean(candidate_values))
    assert result.reference_mean == pytest.approx(np.mean(reference_values))
    assert result.observed_difference == pytest.approx(
        np.mean(candidate_values) - np.mean(reference_values)
    )


@st.composite
def _review_schedules(draw: Any) -> tuple[float, ...]:
    """Generate strictly increasing schedules that always close at 1.0."""
    internal = draw(
        st.lists(
            st.integers(min_value=1, max_value=19),
            min_size=0,
            max_size=4,
            unique=True,
        )
    )
    return tuple(value / 20 for value in sorted(internal)) + (1.0,)


@st.composite
def _resumable_monitoring_cases(draw: Any) -> tuple[tuple[float, ...], int, int]:
    """Generate schedules whose first look has both treatment groups."""
    internal = draw(
        st.lists(
            st.integers(min_value=5, max_value=19),
            min_size=1,
            max_size=3,
            unique=True,
        )
    )
    schedule = tuple(value / 20 for value in sorted(internal)) + (1.0,)
    maximum_sample_size = draw(st.integers(min_value=8, max_value=40))
    split = draw(st.integers(min_value=1, max_value=len(schedule) - 1))
    return schedule, maximum_sample_size, split


@st.composite
def _bayesian_count_cases(draw: Any) -> tuple[Any, ...]:
    """Generate small, well-conditioned beta-binomial reference cases."""
    control_trials = draw(st.integers(min_value=1, max_value=8))
    treatment_trials = draw(st.integers(min_value=1, max_value=8))
    control_successes = draw(st.integers(min_value=0, max_value=control_trials))
    treatment_successes = draw(st.integers(min_value=0, max_value=treatment_trials))
    prior_values = st.sampled_from((0.5, 1.0, 1.5, 2.0, 3.0, 5.0))
    control_prior = (draw(prior_values), draw(prior_values))
    treatment_prior = (draw(prior_values), draw(prior_values))
    threshold = draw(st.sampled_from(tuple(index / 20 for index in range(9))))
    return (
        control_successes,
        control_trials,
        treatment_successes,
        treatment_trials,
        control_prior,
        treatment_prior,
        threshold,
    )


def _monitoring_protocol() -> SequentialProtocol:
    return SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="user_id",
        analysis_unit="user_id",
        option="monitoring",
        primary_metric=MetricSpec(
            "conversion", kind="conversion", response="outcome", direction="higher"
        ),
    )


def _balanced_monitoring_data(sample_size: int) -> pd.DataFrame:
    outcomes = ([0, 0, 1, 1] * ((sample_size + 3) // 4))[:sample_size]
    variants = (["control", "new"] * ((sample_size + 1) // 2))[:sample_size]
    return pd.DataFrame(
        {
            "user_id": [f"u{index}" for index in range(sample_size)],
            "variant": variants,
            "outcome": outcomes,
        }
    )


def _conversion_table(
    control_successes: int,
    control_trials: int,
    treatment_successes: int,
    treatment_trials: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for variant, successes, trials in (
        ("control", control_successes, control_trials),
        ("new", treatment_successes, treatment_trials),
    ):
        rows.extend(
            {
                "unit_id": f"{variant}-{index}",
                "variant": variant,
                "converted": int(index < successes),
            }
            for index in range(trials)
        )
    return pd.DataFrame(rows)


def _direct_beta_difference_probability(
    treatment: tuple[float, float],
    control: tuple[float, float],
    threshold: float,
) -> float:
    """Compute P(treatment - control > threshold) by direct beta integration."""
    if threshold >= 1:
        return 0.0
    if threshold <= -1:
        return 1.0
    lower = max(0.0, -threshold)
    upper = min(1.0, 1.0 - threshold)

    def integrand(control_rate: float) -> float:
        cutoff = control_rate + threshold
        survival = (
            1.0
            if cutoff <= 0
            else (
                0.0
                if cutoff >= 1
                else float(betaincc(treatment[0], treatment[1], cutoff))
            )
        )
        return float(beta.pdf(control_rate, control[0], control[1])) * survival

    return float(quad(integrand, lower, upper, epsabs=1e-10, epsrel=1e-10)[0])


# **Validates: Requirements 5.2**
@given(
    schedule=_review_schedules(),
    alpha=st.floats(
        min_value=0.001,
        max_value=0.5,
        allow_nan=False,
        allow_infinity=False,
    ),
    alternative=st.sampled_from(("one-sided", "two-sided")),
)
def test_alpha_spending_is_monotone_bounded_and_complete(
    schedule: tuple[float, ...], alpha: float, alternative: str
) -> None:
    spending = lan_de_mets_alpha_spending(
        schedule, alpha=alpha, alternative=alternative
    )
    assert len(spending) == len(schedule)
    assert all(0.0 <= value <= alpha for value in spending)
    assert all(left <= right for left, right in zip(spending, spending[1:]))
    assert spending[-1] == pytest.approx(alpha, abs=1e-12)


# **Validates: Requirements 5.3**
@given(case=_resumable_monitoring_cases())
def test_monitoring_stopping_time_is_only_recorded_at_a_valid_look(
    case: tuple[tuple[float, ...], int, int],
) -> None:
    schedule, maximum_sample_size, split = case
    plan = plan_monitoring(
        _monitoring_protocol(),
        maximum_sample_size=maximum_sample_size,
        review_schedule=schedule,
    )
    result = update_monitoring(
        plan,
        _balanced_monitoring_data(maximum_sample_size),
        information_fraction=schedule[split],
    )
    assert result.information_fraction in plan.review_schedule
    assert all(
        look.information_fraction in plan.review_schedule for look in result.state.looks
    )
    if result.stopping_time is not None:
        assert result.stopping_time in plan.review_schedule
        assert result.stopping_time == pytest.approx(result.information_fraction)


# **Validates: Requirements 5.5**
@given(case=_resumable_monitoring_cases())
def test_monitoring_resume_matches_uninterrupted_processing(
    case: tuple[tuple[float, ...], int, int],
) -> None:
    schedule, maximum_sample_size, split = case
    plan = plan_monitoring(
        _monitoring_protocol(),
        maximum_sample_size=maximum_sample_size,
        review_schedule=schedule,
    )
    data = _balanced_monitoring_data(maximum_sample_size)

    uninterrupted_state = None
    uninterrupted_result = None
    for fraction in schedule[: split + 1]:
        uninterrupted_result = update_monitoring(
            plan, data, information_fraction=fraction, state=uninterrupted_state
        )
        uninterrupted_state = uninterrupted_result.state

    saved_state = None
    for fraction in schedule[:split]:
        saved_state = update_monitoring(
            plan, data, information_fraction=fraction, state=saved_state
        ).state
    assert saved_state is not None
    resumed = update_monitoring(
        plan,
        data,
        information_fraction=schedule[split],
        state=json.loads(saved_state.to_json()),
    )

    assert uninterrupted_result is not None
    assert resumed.state == uninterrupted_result.state
    assert resumed.decision == uninterrupted_result.decision
    assert resumed.state.cumulative_information == pytest.approx(schedule[split])
    assert resumed.state.alpha_spending == plan.alpha_spending
    assert resumed.state.boundary_history == uninterrupted_result.state.boundary_history


# **Validates: Requirements 6.1, 6.2, 6.5**
@given(case=_bayesian_count_cases())
def test_bayesian_results_match_direct_beta_binomial_reference(
    case: tuple[Any, ...],
) -> None:
    (
        control_successes,
        control_trials,
        treatment_successes,
        treatment_trials,
        control_prior,
        treatment_prior,
        threshold,
    ) = case
    data = _conversion_table(
        control_successes,
        control_trials,
        treatment_successes,
        treatment_trials,
    )
    result = bayesian_decision(
        data,
        response="converted",
        variant="variant",
        control="control",
        priors={"control": control_prior, "new": treatment_prior},
        threshold=threshold,
        unit="unit_id",
    )
    expected_control = (
        control_prior[0] + control_successes,
        control_prior[1] + control_trials - control_successes,
    )
    expected_treatment = (
        treatment_prior[0] + treatment_successes,
        treatment_prior[1] + treatment_trials - treatment_successes,
    )
    assert result.posterior_parameters == {
        "control": expected_control,
        "new": expected_treatment,
    }
    assert result.observed_successes == {
        "control": control_successes,
        "new": treatment_successes,
    }
    assert result.observed_trials == {
        "control": control_trials,
        "new": treatment_trials,
    }
    reference_probability = _direct_beta_difference_probability(
        expected_treatment, expected_control, threshold
    )
    assert result.posterior_probability["new"] == pytest.approx(
        reference_probability, abs=1e-8
    )
    for variant, parameters in result.posterior_parameters.items():
        expected_interval = (
            beta.ppf((1.0 - result.level) / 2.0, parameters[0], parameters[1]),
            beta.ppf(
                1.0 - (1.0 - result.level) / 2.0,
                parameters[0],
                parameters[1],
            ),
        )
        assert result.credible_intervals[variant] == pytest.approx(
            expected_interval, abs=1e-10
        )


# **Validates: Requirements 6.4**
@given(case=_bayesian_count_cases())
def test_bayesian_sensitivity_preserves_observations_and_counts(
    case: tuple[Any, ...],
) -> None:
    (
        control_successes,
        control_trials,
        treatment_successes,
        treatment_trials,
        control_prior,
        treatment_prior,
        threshold,
    ) = case
    data = _conversion_table(
        control_successes,
        control_trials,
        treatment_successes,
        treatment_trials,
    )
    original_data = data.copy(deep=True)
    priors = {"control": control_prior, "new": treatment_prior}
    alternate_priors = {
        "control": (control_prior[0] + 1.0, control_prior[1] + 0.5),
        "new": (treatment_prior[0] + 0.5, treatment_prior[1] + 1.0),
    }
    alternate_threshold = threshold + 0.05
    alternate_losses = {"false_positive": 2.0, "false_negative": 3.0}
    result = bayesian_decision(
        data,
        response="converted",
        variant="variant",
        control="control",
        priors=priors,
        threshold=threshold,
        losses={"false_positive": 1.0, "false_negative": 1.0},
        unit="unit_id",
        prior_sensitivity=[alternate_priors],
        threshold_sensitivity=[alternate_threshold],
        loss_sensitivity=[alternate_losses],
    )
    counts_before = (
        dict(result.observed_successes),
        dict(result.observed_trials),
        dict(result.posterior_parameters),
    )
    sensitivity = result.sensitivity_analysis(
        priors=alternate_priors,
        thresholds=[alternate_threshold],
        losses=alternate_losses,
    )
    assert counts_before == (
        {"control": control_successes, "new": treatment_successes},
        {"control": control_trials, "new": treatment_trials},
        result.posterior_parameters,
    )
    assert result.observed_successes == counts_before[0]
    assert result.observed_trials == counts_before[1]
    assert any(
        row_threshold == pytest.approx(alternate_threshold)
        for row_threshold in sensitivity["threshold"]
    )
    assert any(row_losses == alternate_losses for row_losses in sensitivity["losses"])
    pd.testing.assert_frame_equal(data, original_data)


@st.composite
def _task71_mean_data(draw):
    """Generate balanced assignment-unit data for fixed and precision analyses."""
    units_per_variant = draw(st.integers(min_value=2, max_value=8))
    total = 2 * units_per_variant
    outcomes = draw(
        st.lists(
            st.integers(min_value=-20, max_value=20),
            min_size=total,
            max_size=total,
        )
    )
    histories = draw(
        st.lists(
            st.integers(min_value=-20, max_value=20),
            min_size=total,
            max_size=total,
        )
    )
    return pd.DataFrame(
        {
            "unit_id": [
                *(f"control-{index}" for index in range(units_per_variant)),
                *(f"new-{index}" for index in range(units_per_variant)),
            ],
            "variant": ["control"] * units_per_variant + ["new"] * units_per_variant,
            "outcome": outcomes,
            "history": histories,
        }
    )


@st.composite
def _task71_protocols(draw):
    """Generate valid protocol declarations across the supported options."""
    variants = draw(
        st.sampled_from(
            [
                ("control", "new"),
                ("control", "variant_b"),
                ("control", "new", "variant_b"),
            ]
        )
    )
    weights = draw(
        st.lists(
            st.integers(min_value=1, max_value=10),
            min_size=len(variants),
            max_size=len(variants),
        )
    )
    primary = MetricSpec(
        "primary",
        kind=draw(st.sampled_from(["conversion", "mean"])),
        response="outcome",
        window_days=draw(st.integers(min_value=1, max_value=30)),
        minimum_benefit=draw(st.integers(min_value=0, max_value=5)) / 100,
    )
    guardrails = (
        (
            GuardrailMetric(
                "guardrail",
                kind="mean",
                response="guardrail_value",
                window_days=draw(st.integers(min_value=1, max_value=30)),
                harm_margin=draw(st.integers(min_value=0, max_value=5)) / 100,
            ),
        )
        if draw(st.booleans())
        else ()
    )
    ratio_metrics = (
        (
            RatioMetricSpec(
                "revenue_per_session",
                numerator="revenue",
                denominator="sessions",
                window_days=draw(st.integers(min_value=1, max_value=30)),
                missing=draw(st.sampled_from(["exclude", "failure"])),
            ),
        )
        if draw(st.booleans())
        else ()
    )
    pre_history = ("history",) if draw(st.booleans()) else ()
    schedule = draw(st.sampled_from([(), (0.5, 1.0), (0.5, 0.75, 1.0)]))
    unit_name = draw(st.sampled_from(["unit_id", "user_id"]))
    priors = {
        variant: (1.0 + index, 2.0 + index) for index, variant in enumerate(variants)
    }
    return SequentialProtocol(
        variants=variants,
        control="control",
        allocation=dict(zip(variants, weights)),
        assignment_unit=unit_name,
        analysis_unit=unit_name,
        contrast_family=draw(st.sampled_from(["control", "all"])),
        option=draw(st.sampled_from(["fixed", "precision", "monitoring", "bayesian"])),
        primary_metric=primary,
        guardrails=guardrails,
        pre_treatment_history=pre_history,
        ratio_metrics=ratio_metrics,
        review_schedule=schedule,
        spending_method="lan_de_mets_obrien_fleming",
        boundary_type="two-sided",
        priors=priors,
        practical_threshold=0.01,
        losses={"false_positive": 2.0, "false_negative": 3.0},
        calibration_id="calibration-v1",
        calibration_result={"validated": True},
    )


@st.composite
def _task71_ratio_representations(draw):
    """Generate equivalent assignment-unit and event-row ratio tables."""
    units_per_variant = draw(st.integers(min_value=2, max_value=6))
    total = 2 * units_per_variant
    revenue_multipliers = draw(
        st.lists(
            st.integers(min_value=0, max_value=20),
            min_size=total,
            max_size=total,
        )
    )
    session_multipliers = draw(
        st.lists(
            st.integers(min_value=1, max_value=20),
            min_size=total,
            max_size=total,
        )
    )
    event_parts = draw(
        st.lists(
            st.integers(min_value=1, max_value=3),
            min_size=total,
            max_size=total,
        )
    )

    unit_rows = []
    event_rows = []
    for index in range(total):
        variant = "control" if index < units_per_variant else "new"
        unit_id = f"{variant}-{index % units_per_variant}"
        revenue = revenue_multipliers[index] * 6
        sessions = session_multipliers[index] * 6
        unit_rows.append(
            {
                "unit_id": unit_id,
                "variant": variant,
                "revenue": revenue,
                "sessions": sessions,
            }
        )
        parts = event_parts[index]
        for _ in range(parts):
            event_rows.append(
                {
                    "unit_id": unit_id,
                    "variant": variant,
                    "revenue": revenue // parts,
                    "sessions": sessions // parts,
                }
            )
    return pd.DataFrame(unit_rows), pd.DataFrame(event_rows)


# **Validates: Requirements 1.1, 1.2, 1.3**
@given(_task71_mean_data())
def test_fixed_horizon_routing_and_reference_are_stable(data):
    metric = MetricSpec("primary", kind="mean", response="outcome")
    base = SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="unit_id",
        analysis_unit="unit_id",
        primary_metric=metric,
    )
    extended = SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="unit_id",
        analysis_unit="unit_id",
        primary_metric=metric,
        pre_treatment_history="history",
        ratio_metrics=(RatioMetricSpec("revenue_per_session", "revenue", "sessions"),),
        review_schedule=(0.5, 1.0),
        spending_method="lan_de_mets_obrien_fleming",
        boundary_type="two-sided",
    )

    assert base.option == extended.option == "fixed"
    assert base.fixed_horizon and extended.fixed_horizon
    baseline = analyze_ab_test(data, base.spec)
    extension_result = analyze_ab_test(data, extended.spec)
    pd.testing.assert_frame_equal(
        baseline.contrasts.reset_index(drop=True),
        extension_result.contrasts.reset_index(drop=True),
    )

    precision_protocol = SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="unit_id",
        analysis_unit="unit_id",
        option="precision",
        primary_metric=metric,
        pre_treatment_history="history",
    )
    selected = precision_adjust(
        data,
        response="outcome",
        treatment="variant",
        history="history",
        unit="unit_id",
    )
    report = SequentialReport(
        precision_protocol,
        data=data,
        selected_result=selected,
    )
    assert report.analysis_option == "precision"
    pd.testing.assert_frame_equal(
        report.fixed_horizon_reference_table.reset_index(drop=True),
        baseline.contrasts.reset_index(drop=True),
    )


# **Validates: Requirements 2.1, 2.3**
@given(_task71_protocols())
def test_protocol_round_trip_preserves_confirmatory_declarations(protocol):
    encoded = json.loads(json.dumps(protocol.to_dict()))
    restored = SequentialProtocol.from_dict(encoded)

    assert restored.control == protocol.control
    assert restored.variants == protocol.variants
    assert restored.allocation == pytest.approx(protocol.allocation)
    assert restored.assignment_unit == protocol.assignment_unit
    assert restored.analysis_unit == protocol.analysis_unit
    assert restored.contrast_family == protocol.contrast_family
    assert restored.selected_option == protocol.selected_option
    assert restored.primary_metric.to_dict() == protocol.primary_metric.to_dict()
    assert [metric.to_dict() for metric in restored.guardrails] == [
        metric.to_dict() for metric in protocol.guardrails
    ]
    assert [metric.to_dict() for metric in restored.ratio_metrics] == [
        metric.to_dict() for metric in protocol.ratio_metrics
    ]
    assert restored.pre_treatment_history == protocol.pre_treatment_history
    assert restored.review_schedule == protocol.review_schedule
    assert restored.priors == protocol.priors
    assert restored.losses == protocol.losses
    assert json.loads(json.dumps(restored.to_dict()))["option"] == encoded["option"]


# **Validates: Requirements 3.1**
@given(_task71_mean_data())
def test_precision_contrasts_are_assignment_invariant(data):
    baseline = precision_adjust(
        data,
        response="outcome",
        treatment="variant",
        history="history",
        unit="unit_id",
    )
    permuted = data.sample(frac=1.0, random_state=17).copy()
    permuted["ignored_metadata"] = np.arange(len(permuted))
    reordered = precision_adjust(
        permuted,
        response="outcome",
        treatment="variant",
        history="history",
        unit="unit_id",
    )

    for name in ("raw_effect", "adjusted_effect"):
        np.testing.assert_allclose(
            [getattr(baseline, name)],
            [getattr(reordered, name)],
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


# **Validates: Requirements 4.1, 4.4**
@given(_task71_ratio_representations())
def test_ratio_point_estimate_and_uncertainty_are_representation_invariant(
    representations,
):
    unit_data, event_data = representations
    metric = RatioMetricSpec(
        "revenue_per_session",
        numerator="revenue",
        denominator="sessions",
    )
    unit_result = analyze_ratio_metric(
        unit_data,
        metric,
        control="control",
        treatment="new",
    )
    event_result = analyze_ratio_metric(
        event_data,
        metric,
        control="control",
        treatment="new",
    )

    unit_row = unit_result.contrasts.iloc[0]
    event_row = event_result.contrasts.iloc[0]
    for column in ("estimate", "std_error", "lower", "upper"):
        np.testing.assert_allclose(
            [unit_row[column]], [event_row[column]], equal_nan=True
        )
    assert unit_row["n_control"] == event_row["n_control"]
    assert unit_row["n_treatment"] == event_row["n_treatment"]
    assert unit_result.contributing_units == event_result.contributing_units
    assert unit_result.numerator_totals == event_result.numerator_totals
    assert unit_result.denominator_totals == event_result.denominator_totals
