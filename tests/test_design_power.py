"""Power for designed experiments."""

import numpy as np
import pandas as pd
import pytest

import doe4all as doe


@pytest.mark.slow
def test_anova_and_factorial():
    a = doe.anova_power([1, 2, 3], 6, n_sim=5000, seed=2)
    assert a.analytical_power == pytest.approx(doe.power_anova(np.std([1, 2, 3]), 3, 6))
    assert abs(a.simulated_power - a.analytical_power) < 0.03
    assert doe.anova_power([1, 1], 3).analytical_power == 0.05
    d = doe.full_factorial({"A": [-1, 1], "B": [-1, 1]}, replicates=4)
    p = doe.design_power(d, "A+B", {"Intercept": 0, "A": 0.5, "B": 0}, "A")
    assert p.analytical_power == pytest.approx(doe.power_factorial(d, 1, 1))
    with pytest.raises(ValueError, match="aliased"):
        doe.design_power(
            d.assign(B=d.A), "A+B", {"Intercept": 0, "A": 0.5, "B": 0}, "A"
        )


@pytest.mark.slow
def test_whole_plot_and_count():
    d = pd.DataFrame({"A": np.repeat([-1, 1], 12), "plot": np.repeat(np.arange(8), 3)})
    args = (d, "A", {"Intercept": 0, "A": 0.5}, "A")
    p = doe.design_power(*args, random_sd={"plot": 1}, n_sim=3000, seed=3)
    assert p.noncentrality == pytest.approx(1.5)
    assert abs(p.analytical_power - p.simulated_power) < 0.04
    assert doe.design_power(*args, family="poisson", n_sim=5, seed=2).n_sim == 5
