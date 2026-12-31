"""Joint power sensitivity."""

import matplotlib
import numpy as np
import pytest

import doe4all as doe

matplotlib.use("Agg")
from doe4all import plots


def test_crossed():
    args = dict(
        runs=[8, 12],
        effects=[0, 1, 2],
        sigma=[1, 2],
        loss_rates=[0, 0.2],
        batch_sd=[0, 1],
        seed=4,
        n_sim=200,
        budget=9,
    )
    grid = doe.power_sensitivity(**args)
    assert len(grid) == 48 and grid.equals(doe.power_sensitivity(**args))
    assert grid.within_budget.sum() == 24
    assert grid.min_power.le(grid.max_power).all()
    assert doe.sensitivity_drivers(grid).max() > 0
    with pytest.raises(ValueError):
        plots.power_heatmap(grid)
    assert plots.power_heatmap(
        grid.query("runs==8 and batch_sd==0 and loss_rate==0")
    ).images
    with pytest.raises(ValueError):
        doe.power_sensitivity(**{**args, "runs": [9]})


def test_plots():
    import matplotlib.pyplot as plt

    a = doe.compare_plans(
        [8, 12, 16],
        sigma=1,
        minimum_effect=1,
        assignment_unit="part",
        budget=400,
        costs=doe.PlanCosts(100, 25),
        benefit=doe.UnitBenefit(2, 10, 4),
        n_sim=0,
    )
    for fn in (
        plots.power_curve,
        plots.power_cost_plot,
        plots.cost_breakdown_plot,
        plots.break_even_plot,
        plots.minimum_detectable_effect_plot,
        plots.pareto_frontier,
    ):
        assert fn(a).has_data()
    assert plots.measurement_tradeoff_plot(
        a.plans.assign(option=["a", "b", "c"])
    ).has_data()
    assert np.isclose(plots.power_cost_plot(a).lines[1].get_xdata()[0], 400)
    plt.close("all")
