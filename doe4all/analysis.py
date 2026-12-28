"""Analysis of designed experiments."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats


def anova_oneway(data: pd.DataFrame, response: str, factor: str) -> pd.DataFrame:
    """One-way ANOVA table (SS, df, MS, F, p-value)."""
    for c in (response, factor):
        if c not in data:
            raise KeyError(c)
    df = data[[response, factor]].dropna()
    groups = [g[response].to_numpy(float) for _, g in df.groupby(factor)]
    if len(groups) < 2:
        raise ValueError("need at least 2 groups")
    n = sum(len(g) for g in groups)
    if n <= len(groups):
        raise ValueError("not enough observations for residual degrees of freedom")
    grand = df[response].mean()
    ss_b = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_w = sum(((g - g.mean()) ** 2).sum() for g in groups)
    df_b, df_w = len(groups) - 1, n - len(groups)
    ms_b, ms_w = ss_b / df_b, ss_w / df_w
    f = ms_b / ms_w if ms_w > 0 else np.inf
    p = float(stats.f.sf(f, df_b, df_w))
    return pd.DataFrame(
        {
            "sum_sq": [ss_b, ss_w],
            "df": [df_b, df_w],
            "mean_sq": [ms_b, ms_w],
            "F": [f, np.nan],
            "p_value": [p, np.nan],
        },
        index=[factor, "Residual"],
    )


def factorial_effects(
    design: pd.DataFrame, y: Sequence[float], max_order: int = 2
) -> pd.DataFrame:
    """Effect estimates for a two-level design coded -1/+1.

    Returns main effects and interactions up to ``max_order``, sorted by
    absolute size (useful for normal/half-normal plots).
    """
    from itertools import combinations

    y = np.asarray(y, dtype=float)
    if len(y) != len(design):
        raise ValueError("y and design must have the same length")
    if not np.isin(design.to_numpy(), [-1, 1]).all():
        raise ValueError("design must be coded with -1/+1")
    rows = {}
    for order in range(1, max_order + 1):
        for cols in combinations(design.columns, order):
            contrast = np.prod([design[c].to_numpy() for c in cols], axis=0)
            rows[":".join(cols)] = 2.0 * float(contrast @ y) / len(y)
    out = pd.DataFrame({"effect": pd.Series(rows)})
    return out.reindex(out["effect"].abs().sort_values(ascending=False).index)
