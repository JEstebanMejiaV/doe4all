"""Adaptive power simulation."""

from functools import partial

import numpy as np
import pytest

import doe4all as doe


def test_adaptive_streams():
    def study(g):
        x = g.random()
        return doe.StudyOutcome(x, x, (-1, 1), 0.5)

    args = dict(seed=42, max_sim=500, batch_size=100, half_width=0.15)
    a = doe.simulate_studies(study, **args)
    assert isinstance(a, doe.SimulationCheck)
    assert a == doe.simulate_studies(study, workers=2, **args)
    assert a.n_sim == 100 and a.coverage == 1 and a.precision_met
    assert a.ci[0] <= 0.05 <= a.ci[1]


def test_failures_and_stress():
    bad = partial(doe.simulate_trial, runs=6, effect=1, loss_rates=(1, 0))
    a = doe.simulate_studies(bad, max_sim=20, batch_size=8)
    assert sum(a.failures.values()) == 20 and np.isnan(a.rejection_rate)
    f = partial(
        doe.simulate_trial,
        runs=30,
        effect=1,
        treated_sd_ratio=2,
        distribution="exponential",
        drift=2,
        loss_rates=(0.1, 0.2),
        loss_slope=0.2,
        unit_sd=1,
        outlier_rate=0.01,
        readings=3,
    )
    a = doe.simulate_studies(f, seed=5, max_sim=30, half_width=0.001)
    assert a.n_failed == 0 and not a.precision_met
    with pytest.raises(ValueError):
        doe.simulate_studies(f, workers=0)
