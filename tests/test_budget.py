"""Budget optimization."""

import numpy as np
import pytest

import doe4all as doe


def test_target_and_cap():
    r = doe.optimize_budget(
        budget=400, minimum_effect=1, sigma=1, costs=doe.PlanCosts(100, 25)
    )
    assert isinstance(r, doe.BudgetOptimization)
    assert r.best_affordable.runs == 12 and r.additional_budget == 550
    assert r.cheapest_target.required_runs == 34
    assert doe.power_ttest(doe.minimum_detectable_effect(12, 1), 6) == pytest.approx(
        0.8
    )
    assert doe.power_ttest(1 / r.best_affordable.max_sigma, 6) == pytest.approx(0.8)


def test_readings_search():
    c = doe.PlanCosts(per_run=20, per_reading=1)
    r = doe.optimize_budget(
        budget=220, minimum_effect=1, sigma=1, reading_sd=4, readings=[1, 2, 3], costs=c
    )
    assert r.best_affordable.readings == 3
    assert np.all(r.options.total_cost <= 220)
    assert (
        doe.optimize_budget(
            budget=1, minimum_effect=1, sigma=1, costs=c
        ).best_affordable
        is None
    )
    with pytest.raises(ValueError, match="max_runs"):
        doe.optimize_budget(budget=0, minimum_effect=1, sigma=1, costs=doe.PlanCosts())
    with pytest.raises(ValueError):
        doe.minimum_detectable_effect(5, 1)
