"""Predictive assurance."""

import numpy as np
import pytest

import doe4all as doe


def test_fixed():
    a = doe.assurance(runs=34, effect_distribution=1, sigma_distribution=1, seed=42)
    assert isinstance(a, doe.AssuranceResult)
    assert a.mean_power == pytest.approx(doe.power_ttest(1, 17))
    assert abs(a.assurance - a.mean_power) < 0.02
    assert a.probability_meeting_target == 1
    b = doe.assurance(runs=34, effect_distribution=-1, sigma_distribution=1, seed=42)
    assert b.mean_power == pytest.approx(a.mean_power)
    assert b.assurance < 0.01


def test_uncertainty():
    args = dict(
        runs=24,
        effect_distribution=("normal", 1, 0.2),
        sigma_distribution=("uniform", 0.8, 1.5),
        seed=4,
    )
    a = doe.assurance(**args)
    assert a == doe.assurance(**args)
    assert np.diff(a.power_quantiles).min() > 0
    assert 0 < a.probability_meeting_target < 1
    with pytest.raises(ValueError):
        doe.assurance(**{**args, "sigma_distribution": ("normal", 1, 2)})
