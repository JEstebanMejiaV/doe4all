import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats

import doe4all as doe


# Feature: doe-library, Property 24: Power and sample size consistency
@given(st.floats(0.3, 2.0), st.floats(0.01, 0.2), st.floats(0.5, 0.95))
def test_ttest_sample_size_round_trip(es, alpha, target):
    n = doe.sample_size_ttest(es, alpha, target)
    assert isinstance(n, int)
    assert doe.power_ttest(es, n, alpha) >= target
    assert n == 2 or doe.power_ttest(es, n - 1, alpha) < target


@given(
    st.floats(0.15, 0.8), st.integers(2, 6), st.floats(0.01, 0.2), st.floats(0.5, 0.95)
)
def test_anova_sample_size_round_trip(f, k, alpha, target):
    n = doe.sample_size_anova(f, k, alpha, target)
    assert doe.power_anova(f, k, n, alpha) >= target
    assert n == 2 or doe.power_anova(f, k, n - 1, alpha) < target


@given(st.floats(0.2, 2.0), st.integers(2, 40), st.floats(0.01, 0.2))
def test_power_monotone(es, n, alpha):
    assert doe.power_ttest(es, n + 1, alpha) >= doe.power_ttest(es, n, alpha) - 1e-12
    assert doe.power_ttest(es + 0.1, n, alpha) >= doe.power_ttest(es, n, alpha) - 1e-12
    assert 0 < doe.power_ttest(es, n, alpha) < 1
    assert (
        doe.power_anova(es / 2, 3, n + 1, alpha)
        >= doe.power_anova(es / 2, 3, n, alpha) - 1e-12
    )


@given(st.floats(0.5, 5.0), st.floats(0.5, 3.0))
def test_factorial_power_monotone(effect, sigma):
    design = doe.full_factorial(
        {"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]}, replicates=2
    )
    p = doe.power_factorial(design, effect, sigma)
    assert 0 < p <= 1
    assert doe.power_factorial(design, effect * 1.5, sigma) >= p - 1e-12
    bigger = doe.full_factorial(
        {"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]}, replicates=3
    )
    assert doe.power_factorial(bigger, effect, sigma) >= p - 1e-12


def test_known_value():
    # Textbook value: d=0.5, alpha=0.05, power=0.8 needs about 64 per group.
    assert doe.sample_size_ttest(0.5) == 64


def test_power_ttest_matches_independent_noncentral_t_reference():
    effect_size, n, alpha = 0.5, 20, 0.05
    degrees_of_freedom = 2 * n - 2
    noncentrality = effect_size * (n / 2.0) ** 0.5
    critical_value = stats.t.ppf(1 - alpha / 2, degrees_of_freedom)
    expected = stats.nct.sf(
        critical_value, degrees_of_freedom, noncentrality
    ) + stats.nct.cdf(-critical_value, degrees_of_freedom, noncentrality)

    assert doe.power_ttest(effect_size, n, alpha) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [0, 1, -0.1, 1.5])
def test_invalid_alpha_and_power(bad):
    with pytest.raises(ValueError):
        doe.power_ttest(0.5, 10, alpha=bad)
    with pytest.raises(ValueError):
        doe.sample_size_ttest(0.5, power=bad)
    with pytest.raises(ValueError):
        doe.sample_size_anova(0.3, 3, alpha=bad)


def test_power_factorial_errors():
    design = doe.full_factorial({"A": [-1, 1]})
    with pytest.raises(ValueError):
        doe.power_factorial(design, 1.0, 1.0)  # saturated model, no residual df
    with pytest.raises(ValueError):
        doe.power_factorial(design.replace(1, 2), 1.0, 1.0)
