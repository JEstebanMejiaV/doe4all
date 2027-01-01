"""Reference examples for the 0.11 beta-binomial Bayesian cases."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import betaincc
from scipy.stats import beta

from doe4all.sequential import bayesian_decision


def _conversion_table(
    control_successes: int,
    control_trials: int,
    treatment_successes: int,
    treatment_trials: int,
) -> pd.DataFrame:
    """Build one binary outcome per assignment unit for a reference case."""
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


def _reference_probability(
    left: tuple[float, float],
    right: tuple[float, float],
    threshold: float,
) -> float:
    """Evaluate P(Beta(left) - Beta(right) > threshold) independently."""
    if threshold >= 1:
        return 0.0
    if threshold <= -1:
        return 1.0

    lower = max(0.0, -threshold)
    upper = min(1.0, 1.0 - threshold)

    def integrand(right_rate: float) -> float:
        cutoff = right_rate + threshold
        if cutoff <= 0:
            survival = 1.0
        elif cutoff >= 1:
            survival = 0.0
        else:
            survival = float(betaincc(left[0], left[1], cutoff))
        return float(beta.pdf(right_rate, right[0], right[1])) * survival

    return float(quad(integrand, lower, upper, epsabs=1e-11, epsrel=1e-11)[0])


@pytest.mark.parametrize(
    ("name", "counts", "threshold"),
    [
        ("null", (8, 20, 8, 20), 0.05),
        ("small_effect", (8, 20, 9, 20), 0.05),
    ],
)
def test_bayesian_null_and_small_effect_reference_cases(name, counts, threshold):
    """Null and small effects match the direct beta-binomial reference."""
    result = bayesian_decision(
        _conversion_table(*counts),
        response="converted",
        variant="variant",
        control="control",
        priors={"control": (1.0, 1.0), "new": (1.0, 1.0)},
        threshold=threshold,
        losses={"false_positive": 2.0, "false_negative": 3.0},
        unit="unit_id",
        prior_sensitivity=[{"control": (2.0, 2.0), "new": (2.0, 2.0)}],
    )

    control_successes, control_trials, treatment_successes, treatment_trials = counts
    assert result.observed_successes == {
        "control": control_successes,
        "new": treatment_successes,
    }
    assert result.observed_trials == {
        "control": control_trials,
        "new": treatment_trials,
    }
    assert result.posterior_parameters == {
        "control": (1.0 + control_successes, 1.0 + control_trials - control_successes),
        "new": (
            1.0 + treatment_successes,
            1.0 + treatment_trials - treatment_successes,
        ),
    }

    expected_probability = _reference_probability(
        result.posterior_parameters["new"],
        result.posterior_parameters["control"],
        threshold,
    )
    assert result.posterior_probability["new"] == pytest.approx(
        expected_probability, abs=1e-9
    )
    assert result.expected_losses["new"] == pytest.approx(
        2.0 * (1.0 - expected_probability)
    )
    assert result.expected_losses["control"] == pytest.approx(
        3.0 * expected_probability
    )
    assert len(result.sensitivity) == 2
    assert (
        result.sensitivity["prior_parameters"].iloc[0]
        != result.sensitivity["prior_parameters"].iloc[1]
    )
    assert result.status == "confirmatory", name
    assert all(np.isfinite(value) for value in result.posterior_probability.values())
    assert all(
        np.isfinite(value)
        for interval in result.contrast_credible_intervals.values()
        for value in interval
    )


def test_bayesian_extreme_rate_reference_case_returns_finite_outputs():
    """All-zero versus all-one rates remain usable with weak extreme priors."""
    result = bayesian_decision(
        _conversion_table(0, 20, 20, 20),
        response="converted",
        variant="variant",
        control="control",
        priors={"control": (0.5, 0.5), "new": (0.5, 0.5)},
        threshold=0.05,
        losses={"false_positive": 2.0, "false_negative": 3.0},
        unit="unit_id",
        prior_sensitivity=[{"control": (1.0, 1.0), "new": (1.0, 1.0)}],
    )

    assert result.observed_successes == {"control": 0, "new": 20}
    assert result.observed_trials == {"control": 20, "new": 20}
    assert result.posterior_probability["new"] > 1.0 - 1e-10
    assert result.decision == "new"
    assert all(
        np.isfinite(value)
        for interval in result.credible_intervals.values()
        for value in interval
    )
    assert all(
        np.isfinite(value)
        for interval in result.contrast_credible_intervals.values()
        for value in interval
    )
    assert all(np.isfinite(value) for value in result.expected_losses.values())
    assert len(result.sensitivity) == 2


def test_bayesian_reference_probability_agrees_with_analytical_beta_binomial():
    """The reported posterior probability agrees with direct beta integration."""
    data = _conversion_table(2, 7, 5, 8)
    priors = {"control": (2.5, 3.5), "new": (1.5, 4.0)}
    threshold = 0.03
    result = bayesian_decision(
        data,
        response="converted",
        variant="variant",
        control="control",
        priors=priors,
        threshold=threshold,
        unit="unit_id",
    )

    reference = _reference_probability(
        (priors["new"][0] + 5, priors["new"][1] + 8 - 5),
        (priors["control"][0] + 2, priors["control"][1] + 7 - 2),
        threshold,
    )
    assert result.posterior_probability["new"] == pytest.approx(reference, abs=1e-9)
    assert result.posterior_parameters["control"] == pytest.approx((4.5, 8.5))
    assert result.posterior_parameters["new"] == pytest.approx((6.5, 7.0))
