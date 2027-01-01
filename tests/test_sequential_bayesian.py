import numpy as np
import pandas as pd
import pytest

from doe4all.ab import MetricSpec
from doe4all.sequential import BayesianResult, SequentialProtocol, bayesian_decision


def test_bayesian_updates_one_trial_per_assignment_unit_with_declared_priors():
    data = pd.DataFrame(
        {
            "user_id": ["c1", "c1", "c2", "c3", "n1", "n2", "n3", "n4"],
            "arm": [
                "control",
                "control",
                "control",
                "control",
                "new",
                "new",
                "new",
                "new",
            ],
            "converted": [1, 1, 0, None, 1, 0, 1, 0],
        }
    )
    priors = {"control": (1.0, 1.0), "new": (2.0, 3.0)}

    result = bayesian_decision(
        data,
        response="converted",
        variant="arm",
        control="control",
        priors=priors,
        threshold=0.05,
        unit="user_id",
    )

    assert isinstance(result, BayesianResult)
    assert result.prior_parameters == priors
    assert result.observed_successes == {"control": 1, "new": 2}
    assert result.observed_trials == {"control": 2, "new": 4}
    assert result.posterior_parameters == {
        "control": (2.0, 2.0),
        "new": (4.0, 5.0),
    }
    assert result.excluded_units == 1
    assert result.contrasts == (("new", "control"),)
    assert 0.0 <= result.posterior_probability["new"] <= 1.0
    assert result.contrast_probabilities[("new", "control")] == pytest.approx(
        result.posterior_probability["new"]
    )


def test_bayesian_probability_uses_practical_threshold_and_serializes_counts():
    data = pd.DataFrame(
        {
            "unit": [1, 2, 3, 4],
            "variant": ["control", "control", "new", "new"],
            "converted": [0, 1, 1, 1],
        }
    )
    result_at_zero = bayesian_decision(
        data,
        "converted",
        "variant",
        "control",
        priors={"control": (1, 1), "new": (1, 1)},
        threshold=0,
        unit="unit",
    )
    result_at_large_threshold = bayesian_decision(
        data,
        "converted",
        "variant",
        "control",
        priors={"control": (1, 1), "new": (1, 1)},
        threshold=1,
        unit="unit",
    )

    assert result_at_zero.posterior_probability["new"] > 0.5
    assert result_at_large_threshold.posterior_probability["new"] == 0.0
    encoded = result_at_zero.to_dict()
    assert encoded["observed_successes"] == {"control": 1, "new": 2}
    assert encoded["observed_trials"] == {"control": 2, "new": 2}


def test_bayesian_requires_binary_outcomes_and_a_prior_for_each_variant():
    data = pd.DataFrame(
        {
            "unit_id": [1, 2],
            "variant": ["control", "new"],
            "converted": [0, 2],
        }
    )
    with pytest.raises(ValueError, match="binary"):
        bayesian_decision(
            data,
            "converted",
            "variant",
            "control",
            priors={"control": (1, 1), "new": (1, 1)},
            threshold=0.0,
        )

    data.loc[1, "converted"] = 1
    with pytest.raises(ValueError, match="missing"):
        bayesian_decision(
            data,
            "converted",
            "variant",
            "control",
            priors={"control": (1, 1)},
            threshold=0.0,
        )


def test_bayesian_rejects_conflicting_assignment_units():
    data = pd.DataFrame(
        {
            "unit_id": [1, 1],
            "variant": ["control", "new"],
            "converted": [0, 1],
        }
    )

    with pytest.raises(ValueError, match="more than one variant"):
        bayesian_decision(
            data,
            "converted",
            "variant",
            "control",
            priors={"control": (1, 1), "new": (1, 1)},
            threshold=0.0,
        )


def test_bayesian_reports_beta_intervals_and_expected_loss_decision():
    data = pd.DataFrame(
        {
            "unit": ["c1", "c2", "c3", "n1", "n2", "n3"],
            "variant": ["control", "control", "control", "new", "new", "new"],
            "converted": [0, 1, 0, 1, 1, 0],
        }
    )
    result = bayesian_decision(
        data,
        "converted",
        "variant",
        "control",
        priors={"control": (1, 1), "new": (1, 1)},
        threshold=0.05,
        losses={"false_positive": 2.0, "false_negative": 3.0},
        unit="unit",
    )

    from scipy.stats import beta

    expected_control = (
        beta.ppf(0.025, 2, 3),
        beta.ppf(0.975, 2, 3),
    )
    expected_new = (
        beta.ppf(0.025, 3, 2),
        beta.ppf(0.975, 3, 2),
    )
    assert result.credible_intervals["control"] == pytest.approx(expected_control)
    assert result.credible_intervals["new"] == pytest.approx(expected_new)
    assert result.contrast_credible_intervals[("new", "control")][0] < 0
    assert result.contrast_credible_intervals[("new", "control")][1] > 0

    probability = result.contrast_probabilities[("new", "control")]
    assert result.expected_losses["new"] == pytest.approx(2.0 * (1.0 - probability))
    assert result.expected_losses["control"] == pytest.approx(3.0 * probability)
    assert result.decision == min(
        result.expected_losses, key=result.expected_losses.get
    )


def test_bayesian_sensitivity_reuses_observed_counts_without_mutating_input():
    data = pd.DataFrame(
        {
            "unit": ["c1", "c2", "n1", "n2"],
            "variant": ["control", "control", "new", "new"],
            "converted": [0, 1, 1, 1],
        }
    )
    original = data.copy(deep=True)
    result = bayesian_decision(
        data,
        "converted",
        "variant",
        "control",
        priors={"control": (1, 1), "new": (1, 1)},
        threshold=0.0,
        losses={"false_positive": 1.0, "false_negative": 1.0},
        unit="unit",
        prior_sensitivity=[{"control": (10, 10), "new": (10, 10)}],
        threshold_sensitivity=[0.10],
        loss_sensitivity=[{"false_positive": 5.0, "false_negative": 1.0}],
    )

    assert len(result.sensitivity) == 8
    assert set(result.sensitivity["threshold"]) == {0.0, 0.10}
    assert result.observed_successes == {"control": 1, "new": 2}
    assert result.observed_trials == {"control": 2, "new": 2}
    pd.testing.assert_frame_equal(data, original)
    assert result.to_dict()["sensitivity"]


def test_bayesian_extreme_rates_keep_intervals_and_probabilities_finite():
    data = pd.DataFrame(
        {
            "unit": ["c1", "c2", "n1", "n2"],
            "variant": ["control", "control", "new", "new"],
            "converted": [0, 0, 1, 1],
        }
    )
    result = bayesian_decision(
        data,
        "converted",
        "variant",
        "control",
        priors={"control": (0.5, 0.5), "new": (0.5, 0.5)},
        threshold=0.05,
        unit="unit",
    )

    values = [
        value for interval in result.credible_intervals.values() for value in interval
    ]
    values.extend(
        value
        for interval in result.contrast_credible_intervals.values()
        for value in interval
    )
    values.extend(result.posterior_probabilities.values())
    assert all(pd.notna(value) and pd.api.types.is_number(value) for value in values)
    assert all(np.isfinite(float(value)) for value in values)


def test_uncalibrated_bayesian_stopping_is_exploratory_and_not_error_controlled():
    data = pd.DataFrame(
        {
            "unit_id": [1, 2, 3, 4],
            "variant": ["control", "control", "new", "new"],
            "converted": [0, 1, 1, 1],
        }
    )

    result = bayesian_decision(
        data,
        "converted",
        "variant",
        "control",
        priors={"control": (1, 1), "new": (1, 1)},
        threshold=0.01,
        stopping_rule="posterior_probability",
    )

    assert isinstance(result, BayesianResult)
    assert result.status == "exploratory"
    assert result.exploratory
    assert not result.stopping_error_controlled
    assert not result.error_controlled
    assert any("not been calibrated" in reason for reason in result.exploratory_reasons)
    assert result.to_dict()["status"] == "exploratory"


def test_calibrated_bayesian_stopping_can_make_a_confirmatory_claim():
    protocol = SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="unit_id",
        analysis_unit="unit_id",
        option="bayesian",
        primary_metric=MetricSpec("conversion", response="converted"),
        calibration_id="simulation-v1",
    )
    data = pd.DataFrame(
        {
            "unit_id": [1, 2, 3, 4],
            "variant": ["control", "control", "new", "new"],
            "converted": [0, 1, 1, 1],
        }
    )

    result = bayesian_decision(
        data,
        "converted",
        "variant",
        "control",
        priors={"control": (1, 1), "new": (1, 1)},
        threshold=0.01,
        protocol=protocol,
        stopping_rule="posterior_probability",
    )

    assert result.status == "confirmatory"
    assert result.confirmatory
    assert result.stopping_error_controlled
    assert result.error_controlled
    assert result.calibration_id == "simulation-v1"


def test_unsupported_bayesian_segment_stopping_can_be_rejected():
    data = pd.DataFrame(
        {
            "unit_id": [1, 2, 3, 4],
            "variant": ["control", "control", "new", "new"],
            "converted": [0, 1, 1, 1],
        }
    )

    with pytest.raises(ValueError, match="jointly calibrated"):
        bayesian_decision(
            data,
            "converted",
            "variant",
            "control",
            priors={"control": (1, 1), "new": (1, 1)},
            threshold=0.01,
            stopping_rule="posterior_probability",
            segments=("country",),
            allow_exploratory=False,
        )
