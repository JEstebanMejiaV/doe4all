"""Measurement system optimization."""

import numpy as np
import pandas as pd
import pytest

import doe4all as doe


def test_panels_and_prices():
    data = pd.DataFrame(
        [
            (p, o, p * 0.2 + 2 * o + e)
            for p in range(6)
            for o in range(3)
            for e in (-1, 1)
        ],
        columns=["part", "op", "y"],
    )
    gauge = doe.gauge_rr(data, "y", "part", "op")
    args = dict(
        runs=[8, 16],
        operators=[1, 2],
        readings=[1, 2],
        costs=doe.PlanCosts(per_run=5, per_reading=1),
        budget=200,
        instrument_cost=8,
        minimum_effect=2,
    )
    grid = doe.optimize_measurement(gauge, **args)
    other = doe.optimize_measurement(gauge, shared_operators=False, **args)
    assert grid.operator_variance.eq(0).all() and other.operator_variance.gt(0).all()
    assert grid.recommended.sum() == 1
    assert grid.next_reading_gain.ge(0).all()
    assert grid.next_reading_gain[grid.analytical_power < 0.99].gt(0).all()
    assert grid.iloc[1].repeatability_variance == pytest.approx(
        grid.iloc[0].repeatability_variance / 4
    )
    assert np.isfinite(grid.max_upgrade_price).any()
    with pytest.raises(ValueError):
        doe.optimize_measurement(gauge, **args, instrument_sd_factor=2)
