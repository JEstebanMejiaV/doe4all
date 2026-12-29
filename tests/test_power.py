import pytest
from hypothesis import given
from hypothesis import strategies as st

import doe4all as d


# Feature: doe-library, Property 24: Power and sample size consistency
@given(st.floats(0.3, 2.0), st.floats(0.01, 0.2), st.floats(0.5, 0.95))
def test_ttest_sample_size_round_trip(es, alpha, target):
    n = d.sample_size_ttest(es, alpha, target)
    assert isinstance(n, int)
    assert d.power_ttest(es, n, alpha) >= target
    assert n == 2 or d.power_ttest(es, n - 1, alpha) < target


@given(
    st.floats(0.15, 0.8), st.integers(2, 6), st.floats(0.01, 0.2), st.floats(0.5, 0.95)
)
def test_anova_sample_size_round_trip(f, k, alpha, target):
    n = d.sample_size_anova(f, k, alpha, target)
    assert d.power_anova(f, k, n, alpha) >= target
    assert n == 2 or d.power_anova(f, k, n - 1, alpha) < target


@given(st.floats(0.2, 2.0), st.integers(2, 40), st.floats(0.01, 0.2))
def test_power_monotone(es, n, alpha):
    assert d.power_ttest(es, n + 1, alpha) >= d.power_ttest(es, n, alpha) - 1e-12
    assert d.power_ttest(es + 0.1, n, alpha) >= d.power_ttest(es, n, alpha) - 1e-12
    assert 0 < d.power_ttest(es, n, alpha) < 1
    assert (
        d.power_anova(es / 2, 3, n + 1, alpha)
        >= d.power_anova(es / 2, 3, n, alpha) - 1e-12
    )


@given(st.floats(0.5, 5.0), st.floats(0.5, 3.0))
def test_factorial_power_monotone(effect, sigma):
    design = d.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]}, replicates=2)
    p = d.power_factorial(design, effect, sigma)
    assert 0 < p <= 1
    assert d.power_factorial(design, effect * 1.5, sigma) >= p - 1e-12
    bigger = d.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]}, replicates=3)
    assert d.power_factorial(bigger, effect, sigma) >= p - 1e-12


def test_known_value():
    # Textbook value: d=0.5, alpha=0.05, power=0.8 needs about 64 per group.
    assert d.sample_size_ttest(0.5) == 64


@pytest.mark.parametrize("bad", [0, 1, -0.1, 1.5])
def test_invalid_alpha_and_power(bad):
    with pytest.raises(ValueError):
        d.power_ttest(0.5, 10, alpha=bad)
    with pytest.raises(ValueError):
        d.sample_size_ttest(0.5, power=bad)
    with pytest.raises(ValueError):
        d.sample_size_anova(0.3, 3, alpha=bad)


def test_power_factorial_errors():
    design = d.full_factorial({"A": [-1, 1]})
    with pytest.raises(ValueError):
        d.power_factorial(design, 1.0, 1.0)  # saturated model, no residual df
    with pytest.raises(ValueError):
        d.power_factorial(design.replace(1, 2), 1.0, 1.0)
