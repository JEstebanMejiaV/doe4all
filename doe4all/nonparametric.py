"""Nonparametric and heteroscedasticity-robust tests for designed experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from doe4all._validate import check_int, require_columns


def _groups(data: pd.DataFrame, response: str, factor: str):
    require_columns(data, (response, factor))
    df = data[[response, factor]].dropna()
    arrays = [g[response].to_numpy(float) for _, g in df.groupby(factor)]
    if len(arrays) < 2:
        raise ValueError(f"factor {factor!r} needs at least 2 levels")
    return arrays


def kruskal(data: pd.DataFrame, response: str, factor: str) -> pd.DataFrame:
    """Kruskal-Wallis rank test across the levels of ``factor``."""
    arrays = _groups(data, response, factor)
    r = stats.kruskal(*arrays)
    return pd.DataFrame(
        {
            "statistic": [float(r.statistic)],
            "df": [len(arrays) - 1],
            "p_value": [float(r.pvalue)],
        },
        index=["Kruskal-Wallis"],
    )


def friedman(
    data: pd.DataFrame, response: str, treatment: str, block: str
) -> pd.DataFrame:
    """Friedman test for a complete block design (one value per block and treatment)."""
    require_columns(data, (response, treatment, block))
    wide = data.pivot_table(
        index=block, columns=treatment, values=response, aggfunc="mean"
    )
    if wide.shape[1] < 3:
        raise ValueError("Friedman test needs at least 3 treatments")
    if wide.isna().any().any():
        raise ValueError("every block must contain every treatment")
    r = stats.friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
    return pd.DataFrame(
        {
            "statistic": [float(r.statistic)],
            "df": [wide.shape[1] - 1],
            "p_value": [float(r.pvalue)],
        },
        index=["Friedman"],
    )


def welch_anova(data: pd.DataFrame, response: str, factor: str) -> pd.DataFrame:
    """Welch's one-way ANOVA, which does not assume equal variances."""
    arrays = _groups(data, response, factor)
    if any(len(a) < 2 for a in arrays):
        raise ValueError("every level needs at least 2 observations")
    k = len(arrays)
    n = np.array([len(a) for a in arrays], float)
    means = np.array([a.mean() for a in arrays])
    var = np.array([a.var(ddof=1) for a in arrays])
    if (var == 0).any():
        raise ValueError("every level needs a non-zero variance")
    w = n / var
    wsum = w.sum()
    grand = (w * means).sum() / wsum
    a = ((w * (means - grand) ** 2).sum()) / (k - 1)
    lam = (((1 - w / wsum) ** 2) / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k**2 - 1) * lam
    f = a / b
    df2 = (k**2 - 1) / (3 * lam)
    return pd.DataFrame(
        {
            "F": [float(f)],
            "df1": [k - 1],
            "df2": [float(df2)],
            "p_value": [float(stats.f.sf(f, k - 1, df2))],
        },
        index=["Welch ANOVA"],
    )


def permutation_anova(
    data: pd.DataFrame,
    response: str,
    factor: str,
    n_perm: int = 9999,
    seed: int | None = None,
) -> pd.DataFrame:
    """One-way randomization test using the ANOVA F statistic.

    The p-value is ``(1 + #{F* >= F}) / (n_perm + 1)``, which is valid under
    random assignment of units to levels and never exactly zero.
    """
    check_int("n_perm", n_perm, 1)
    require_columns(data, (response, factor))
    df = data[[response, factor]].dropna()
    labels, _ = pd.factorize(df[factor])
    y = df[response].to_numpy(float)
    k, n = int(labels.max()) + 1, len(y)
    if k < 2:
        raise ValueError(f"factor {factor!r} needs at least 2 levels")
    if n <= k:
        raise ValueError("not enough observations for residual degrees of freedom")
    sst = float(((y - y.mean()) ** 2).sum())

    def fstat(lab: np.ndarray) -> float:
        cnt = np.bincount(lab, minlength=k)
        sums = np.bincount(lab, weights=y, minlength=k)
        ssb = float((sums**2 / cnt).sum() - y.sum() ** 2 / n)
        ssw = sst - ssb
        return (ssb / (k - 1)) / (ssw / (n - k)) if ssw > 0 else np.inf

    observed = fstat(labels)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        if fstat(rng.permutation(labels)) >= observed * (1 - 1e-12):
            count += 1
    return pd.DataFrame(
        {"F": [observed], "n_perm": [n_perm], "p_value": [(1 + count) / (n_perm + 1)]},
        index=["Permutation ANOVA"],
    )
