"""Multiple comparison procedures and p-value adjustments."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats

from doe4all._validate import check_open_unit, require_columns

METHODS = ("bonferroni", "holm", "hochberg", "bh", "by")


def adjust_pvalues(p: ArrayLike, method: str = "holm") -> np.ndarray:
    """Adjust p-values for multiple testing.

    ``method`` is one of ``"bonferroni"``, ``"holm"``, ``"hochberg"`` (family-wise
    error control) or ``"bh"``, ``"by"`` (false discovery rate). Results are in
    the order of the input and capped at 1.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    p = np.asarray(p, dtype=float)
    if p.ndim != 1:
        raise ValueError("p must be one-dimensional")
    if np.isnan(p).any() or ((p < 0) | (p > 1)).any():
        raise ValueError("p-values must be in [0, 1] and not NaN")
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    ps = p[order]
    i = np.arange(1, m + 1)
    if method == "bonferroni":
        adj = ps * m
    elif method == "holm":
        adj = np.maximum.accumulate((m - i + 1) * ps)
    elif method == "hochberg":
        adj = np.minimum.accumulate(((m - i + 1) * ps)[::-1])[::-1]
    else:
        c = 1.0 if method == "bh" else float(np.sum(1.0 / i))
        adj = np.minimum.accumulate((m * c / i * ps)[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def _groups(data: pd.DataFrame, response: str, factor: str):
    require_columns(data, (response, factor))
    df = data[[response, factor]].dropna()
    names, arrays = [], []
    for k, g in df.groupby(factor):
        names.append(k)
        arrays.append(g[response].to_numpy(float))
    if len(arrays) < 2:
        raise ValueError(f"factor {factor!r} needs at least 2 levels")
    if any(len(a) < 2 for a in arrays):
        raise ValueError("every level needs at least 2 observations")
    return names, arrays


def pairwise_tests(
    data: pd.DataFrame,
    response: str,
    factor: str,
    method: str = "holm",
    equal_var: bool = False,
) -> pd.DataFrame:
    """Pairwise t tests between all levels with adjusted p-values.

    ``equal_var=False`` (default) uses Welch's test.
    """
    names, arrays = _groups(data, response, factor)
    rows = []
    for i, j in itertools.combinations(range(len(names)), 2):
        r = stats.ttest_ind(arrays[i], arrays[j], equal_var=equal_var)
        rows.append(
            (
                names[i],
                names[j],
                arrays[i].mean() - arrays[j].mean(),
                float(r.statistic),
                float(r.df),
                float(r.pvalue),
            )
        )
    out = pd.DataFrame(rows, columns=["group1", "group2", "diff", "t", "df", "p_value"])
    out["p_adjusted"] = adjust_pvalues(out["p_value"].to_numpy(), method)
    return out


def scheffe(
    data: pd.DataFrame, response: str, factor: str, alpha: float = 0.05
) -> pd.DataFrame:
    """Scheffe pairwise comparisons using the pooled error variance."""
    check_open_unit("alpha", alpha)
    names, arrays = _groups(data, response, factor)
    k = len(arrays)
    n = sum(len(a) for a in arrays)
    mse = sum(((a - a.mean()) ** 2).sum() for a in arrays) / (n - k)
    crit = np.sqrt((k - 1) * stats.f.ppf(1 - alpha, k - 1, n - k))
    rows = []
    for i, j in itertools.combinations(range(k), 2):
        diff = arrays[i].mean() - arrays[j].mean()
        se = np.sqrt(mse * (1 / len(arrays[i]) + 1 / len(arrays[j])))
        f = diff**2 / (se**2 * (k - 1))
        rows.append(
            (
                names[i],
                names[j],
                diff,
                diff - crit * se,
                diff + crit * se,
                float(stats.f.sf(f, k - 1, n - k)),
            )
        )
    return pd.DataFrame(
        rows, columns=["group1", "group2", "diff", "lower", "upper", "p_value"]
    )


def games_howell(
    data: pd.DataFrame, response: str, factor: str, alpha: float = 0.05
) -> pd.DataFrame:
    """Games-Howell pairwise comparisons, which do not assume equal variances."""
    check_open_unit("alpha", alpha)
    names, arrays = _groups(data, response, factor)
    k = len(arrays)
    rows = []
    for i, j in itertools.combinations(range(k), 2):
        a, b = arrays[i], arrays[j]
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = np.sqrt(va + vb)
        diff = a.mean() - b.mean()
        df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
        p = float(stats.studentized_range.sf(abs(diff) / se * np.sqrt(2), k, df))
        q = stats.studentized_range.ppf(1 - alpha, k, df) / np.sqrt(2)
        rows.append((names[i], names[j], diff, diff - q * se, diff + q * se, p))
    return pd.DataFrame(
        rows, columns=["group1", "group2", "diff", "lower", "upper", "p_value"]
    )
