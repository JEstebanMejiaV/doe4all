import json

import numpy as np
import pytest
from scipy.stats import norm

from doe4all.ab import MetricSpec
from doe4all.sequential import (
    AAMonitoringResult,
    MonitoringBoundaryReference,
    SequentialProtocol,
    aa_false_positive_rates,
    check_monitoring_boundaries,
    compare_fixed_closeout_to_naive_peeking,
    independent_boundary_reference,
    plan_monitoring,
    simulate_aa_monitoring,
)


def _protocol():
    return SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="user_id",
        analysis_unit="user_id",
        option="monitoring",
        primary_metric=MetricSpec(
            "conversion", kind="conversion", response="converted"
        ),
    )


def test_stored_aa_reference_rates_include_monte_carlo_uncertainty():
    result = simulate_aa_monitoring()

    assert isinstance(result, AAMonitoringResult)
    assert 0.02 <= result.fixed_closeout_rate <= 0.08
    assert 0.15 <= result.naive_peeking_rate <= 0.30
    assert result.fixed_closeout_standard_error == pytest.approx(
        np.sqrt(result.fixed_closeout_rate * (1 - result.fixed_closeout_rate) / 2000)
    )
    assert result.naive_peeking_standard_error == pytest.approx(
        np.sqrt(result.naive_peeking_rate * (1 - result.naive_peeking_rate) / 2000)
    )
    assert result.fixed_closeout_interval[0] < result.fixed_closeout_rate
    assert result.fixed_closeout_rate < result.fixed_closeout_interval[1]
    assert result.naive_peeking_interval[0] < result.naive_peeking_rate
    assert result.naive_peeking_rate < result.naive_peeking_interval[1]
    assert result.naive_peeking_rate > result.fixed_closeout_rate
    assert result.naive_peeking_false_positives == round(
        result.naive_peeking_rate * result.n_simulations
    )
    assert result.fixed_closeout_false_positives == round(
        result.fixed_closeout_rate * result.n_simulations
    )


def test_aa_compatibility_names_and_comparison_share_one_simulation():
    result = compare_fixed_closeout_to_naive_peeking(
        n_sim=200,
        days=4,
        per_day=100,
        p=0.04,
        seed=11,
    )
    assert result.n_simulations == 200
    assert result.n_looks == 4
    assert result.per_look_sample_size == 100

    legacy = aa_false_positive_rates(
        n_sim=200,
        days=4,
        per_day=100,
        p=0.04,
        seed=11,
    )
    peeking, final_only = legacy
    assert peeking == pytest.approx(result.naive_peeking_rate)
    assert final_only == pytest.approx(result.fixed_closeout_rate)
    restored = json.loads(json.dumps(result.to_dict()))
    assert restored["simulation_uncertainty"][
        "fixed_closeout_standard_error"
    ] == pytest.approx(result.fixed_closeout_standard_error)


def test_independent_boundary_reference_matches_the_planned_values():
    plan = plan_monitoring(_protocol(), maximum_sample_size=1000)

    reference = independent_boundary_reference(plan)
    audit = check_monitoring_boundaries(plan)

    assert reference == pytest.approx(
        (2.771807648699362, 2.263171468152342, 1.959963984540054)
    )
    assert isinstance(audit, MonitoringBoundaryReference)
    assert audit.matches
    assert audit.passed
    assert audit.max_absolute_difference <= 1e-12
    assert audit.planned_boundaries == pytest.approx(audit.reference_boundaries)


def test_boundary_reference_supports_one_sided_schedules_without_reusing_plan_state():
    schedule = (0.5, 0.75, 1.0)
    reference = independent_boundary_reference(
        schedule, alpha=0.05, alternative="one-sided"
    )
    audit = check_monitoring_boundaries(schedule, alpha=0.05, alternative="one-sided")

    assert reference == pytest.approx(tuple(norm.isf(0.05) / np.sqrt(schedule)))
    assert audit.matches


def test_aa_simulation_rejects_unknown_peeking_rule_and_invalid_parameters():
    with pytest.raises(ValueError, match="stopping_rule"):
        simulate_aa_monitoring(stopping_rule="daily_p_value")
    with pytest.raises(ValueError, match="conversion_rate"):
        simulate_aa_monitoring(conversion_rate=1.1)
    with pytest.raises(ValueError, match="n_looks"):
        simulate_aa_monitoring(n_looks=0)
