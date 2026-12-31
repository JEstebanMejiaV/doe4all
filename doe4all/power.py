"""Power and sample size calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from doe4all._validate import (
    check_dataframe,
    check_int,
    check_open_unit,
    check_positive,
)


def _nct_sf(x: float, df: float, nc: float) -> float:
    """Survival function of the noncentral t, with a normal approximation fallback."""
    v = stats.nct.sf(x, df, nc)
    if np.isfinite(v):
        return float(v)
    z = (x * (1 - 1 / (4 * df)) - nc) / np.sqrt(1 + x**2 / (2 * df))
    return float(stats.norm.sf(z))


def _nct_cdf(x: float, df: float, nc: float) -> float:
    v = stats.nct.cdf(x, df, nc)
    if np.isfinite(v):
        return float(v)
    return 1.0 - _nct_sf(x, df, nc)


def _ncf_sf(x: float, df1: float, df2: float, nc: float) -> float:
    """Survival function of the noncentral F, with a Patnaik approximation fallback."""
    v = stats.ncf.sf(x, df1, df2, nc)
    if np.isfinite(v):
        return float(v)
    c = (df1 + 2 * nc) / (df1 + nc)
    nu = (df1 + nc) ** 2 / (df1 + 2 * nc)
    return float(stats.f.sf(x / (c * nu / df1), nu, df2))


_ALTERNATIVES = ("two-sided", "greater", "less")


def _check_alt(alternative: str) -> str:
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}")
    return alternative


def power_ttest(
    effect_size: float, n: int, alpha: float = 0.05, alternative: str = "two-sided"
) -> float:
    """Power of a two-sample t test with ``n`` per group and Cohen's d ``effect_size``."""
    check_positive("effect_size", effect_size)
    check_int("n", n, 2)
    check_open_unit("alpha", alpha)
    _check_alt(alternative)
    return _t_power(effect_size * np.sqrt(n / 2.0), 2 * n - 2, alpha, alternative)


def _t_power(nc: float, df: int, alpha: float, alternative: str = "two-sided") -> float:
    """Noncentral t power for a contrast with known planning standard error."""
    if alternative == "two-sided":
        tc = stats.t.ppf(1 - alpha / 2, df)
        return _nct_sf(tc, df, nc) + _nct_cdf(-tc, df, nc)
    tc = stats.t.ppf(1 - alpha, df)
    return _nct_sf(tc, df, nc)


class _SampleSizeLimit(ValueError):
    """The target lies beyond the supported sample size search."""


def _min_n(power_fn, target: float, n_min: int = 2, n_max: int = 10_000_000) -> int:
    n = n_min
    if power_fn(n) >= target:
        return n
    hi = n
    while power_fn(hi) < target:
        if hi >= n_max:
            raise _SampleSizeLimit("required sample size is too large")
        lo, hi = hi, min(hi * 2, n_max)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if power_fn(mid) >= target:
            hi = mid
        else:
            lo = mid
    return int(hi)


def sample_size_ttest(
    effect_size: float,
    alpha: float = 0.05,
    power: float = 0.8,
    alternative: str = "two-sided",
) -> int:
    """Smallest per-group sample size reaching ``power`` in a two-sample t test."""
    check_positive("effect_size", effect_size)
    check_open_unit("alpha", alpha)
    check_open_unit("power", power)
    _check_alt(alternative)
    return _min_n(lambda n: power_ttest(effect_size, n, alpha, alternative), power)


def power_anova(effect_size: float, k: int, n: int, alpha: float = 0.05) -> float:
    """Power of a one-way ANOVA with ``k`` groups of ``n`` and Cohen's f ``effect_size``."""
    check_positive("effect_size", effect_size)
    check_int("k", k, 2)
    check_int("n", n, 2)
    check_open_unit("alpha", alpha)
    total = k * n
    df1, df2 = k - 1, total - k
    nc = effect_size**2 * total
    fc = stats.f.ppf(1 - alpha, df1, df2)
    return _ncf_sf(fc, df1, df2, nc)


def sample_size_anova(
    effect_size: float, k: int, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Smallest per-group sample size reaching ``power`` in a one-way ANOVA."""
    check_positive("effect_size", effect_size)
    check_int("k", k, 2)
    check_open_unit("alpha", alpha)
    check_open_unit("power", power)
    return _min_n(lambda n: power_anova(effect_size, k, n, alpha), power)


def power_factorial(
    design: pd.DataFrame, effect: float, sigma: float, alpha: float = 0.05
) -> float:
    """Power to detect a main effect of size ``effect`` in a two-level design.

    ``design`` is coded -1/+1 and the model has an intercept plus one term per
    column. The effect is the difference between the high and low level means.
    """
    check_dataframe("design", design)
    check_positive("effect", effect)
    check_positive("sigma", sigma)
    check_open_unit("alpha", alpha)
    if not np.isin(design.to_numpy(), [-1, 1]).all():
        raise ValueError("design must be coded with -1/+1")
    N = len(design)
    df = N - (design.shape[1] + 1)
    if df <= 0:
        raise ValueError("design has no residual degrees of freedom for this model")
    nc = effect * np.sqrt(N) / (2.0 * sigma)
    return _t_power(nc, df, alpha)
