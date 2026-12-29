"""Analysis of covariance: adjusted ANOVA, adjusted means and slope homogeneity."""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np
import pandas as pd

from doe4all import _linmodel
from doe4all._formula import build_model_matrix
from doe4all._validate import check_dataframe, check_int, require_columns
from doe4all.analysis import _anova_marginal


def _prepare(data, response, factors, covariates):
    check_dataframe("data", data)
    factors, covariates = list(factors), list(covariates)
    if not factors:
        raise ValueError("at least one factor is required")
    if not covariates:
        raise ValueError("at least one covariate is required")
    require_columns(data, [response, *factors, *covariates])
    df = data[[response, *factors, *covariates]].dropna().reset_index(drop=True)
    for f in factors:
        if df[f].nunique() < 2:
            raise ValueError(f"factor {f!r} needs at least 2 levels")
    for c in covariates:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError(f"covariate {c!r} must be numeric")
    return df, factors, covariates


def ancova(
    data: pd.DataFrame,
    response: str,
    factors: Sequence[str],
    covariates: Sequence[str],
    typ: int = 3,
    max_order: int = 1,
) -> pd.DataFrame:
    """ANCOVA table: factor effects adjusted for the covariates.

    ``typ`` selects Type II or Type III sums of squares (default 3). The model
    has common slopes: covariates enter as main effects. Use
    :func:`homogeneity_of_slopes` to test that assumption.
    """
    check_int("max_order", max_order, 1)
    if typ not in (2, 3):
        raise ValueError(f"typ must be 2 or 3, got {typ!r}")
    df, factors, covariates = _prepare(data, response, factors, covariates)
    terms: list[tuple[str, ...]] = [(c,) for c in covariates]
    for r in range(1, min(max_order, len(factors)) + 1):
        terms.extend(itertools.combinations(factors, r))
    return _anova_marginal(df, response, terms, None, set(factors), typ)


def homogeneity_of_slopes(
    data: pd.DataFrame,
    response: str,
    factor: str,
    covariates: Sequence[str] | str,
) -> pd.DataFrame:
    """Test that the covariate slopes are equal across the levels of ``factor``.

    Fits the model with factor-by-covariate interactions and returns the F test
    for each interaction. A small p-value means the slopes differ and a standard
    ANCOVA is not appropriate.
    """
    covariates = [covariates] if isinstance(covariates, str) else list(covariates)
    df, _, covariates = _prepare(data, response, [factor], covariates)
    terms: list[tuple[str, ...]] = [(c,) for c in covariates]
    terms.append((factor,))
    terms += [(factor, c) for c in covariates]
    tab = _anova_marginal(df, response, terms, None, {factor}, 3)
    names = [f"{factor}:{c}" for c in covariates]
    return tab.loc[names]


def adjusted_means(
    data: pd.DataFrame,
    response: str,
    factor: str,
    covariates: Sequence[str] | str,
) -> pd.DataFrame:
    """Least-squares means of each factor level at the average covariate values."""
    covariates = [covariates] if isinstance(covariates, str) else list(covariates)
    df, _, covariates = _prepare(data, response, [factor], covariates)
    formula = " + ".join([factor, *covariates])
    X_df, _ = build_model_matrix(df, formula, categorical={factor})
    fit = _linmodel.ols(
        X_df.to_numpy(float), df[response].to_numpy(float), list(X_df.columns)
    )
    levels = sorted(df[factor].unique(), key=lambda v: str(v))
    grid = pd.DataFrame({factor: levels})
    for c in covariates:
        grid[c] = float(df[c].mean())
    Xg = build_model_matrix(grid, formula, categorical={factor})[0]
    Xg = Xg.reindex(columns=X_df.columns, fill_value=0.0).to_numpy(float)
    xtx_inv = np.linalg.inv(X_df.to_numpy(float).T @ X_df.to_numpy(float))
    se = np.sqrt(fit.sigma2 * np.einsum("ij,jk,ik->i", Xg, xtx_inv, Xg))
    counts = df[factor].value_counts()
    return pd.DataFrame(
        {
            factor: levels,
            "adjusted_mean": Xg @ fit.coef,
            "std_error": se,
            "n": [int(counts[lv]) for lv in levels],
        }
    )
