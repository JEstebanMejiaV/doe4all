"""Tools for observational studies: propensity scores, balance, matching."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, special


def propensity_scores(X: pd.DataFrame, treated, l2: float = 1e-6) -> np.ndarray:
    """Logistic-regression propensity scores P(treated=1 | X)."""
    t = np.asarray(treated, dtype=float)
    if len(t) != len(X):
        raise ValueError("X and treated must have the same length")
    if not set(np.unique(t)) <= {0.0, 1.0} or len(np.unique(t)) < 2:
        raise ValueError("treated must be binary with both groups present")
    A = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])

    def nll(w):
        z = A @ w
        reg = l2 * np.sum(w[1:] ** 2)
        return np.sum(np.logaddexp(0, z) - t * z) + reg

    def grad(w):
        g = A.T @ (special.expit(A @ w) - t)
        g[1:] += 2 * l2 * w[1:]
        return g

    res = optimize.minimize(nll, np.zeros(A.shape[1]), jac=grad, method="BFGS")
    return special.expit(A @ res.x)


def standardized_mean_difference(x, treated) -> float:
    """SMD of a covariate between treated and control (pooled SD)."""
    x = np.asarray(x, dtype=float)
    t = np.asarray(treated).astype(bool)
    x1, x0 = x[t], x[~t]
    if len(x1) < 2 or len(x0) < 2:
        raise ValueError("each group needs at least 2 observations")
    pooled = np.sqrt((x1.var(ddof=1) + x0.var(ddof=1)) / 2)
    if pooled == 0:
        return 0.0
    return float((x1.mean() - x0.mean()) / pooled)


def balance_table(X: pd.DataFrame, treated) -> pd.DataFrame:
    """Covariate means by group and SMD."""
    t = np.asarray(treated).astype(bool)
    return pd.DataFrame(
        {
            "mean_treated": X[t].mean(),
            "mean_control": X[~t].mean(),
            "smd": {c: standardized_mean_difference(X[c], t) for c in X.columns},
        }
    )


def ate_ipw(y, treated, ps, clip: float = 0.01) -> float:
    """Average treatment effect via normalized inverse-probability weighting."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(treated, dtype=float)
    p = np.clip(np.asarray(ps, dtype=float), clip, 1 - clip)
    w1, w0 = t / p, (1 - t) / (1 - p)
    return float((w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum())


def match_nearest(ps, treated, caliper: float | None = None) -> pd.DataFrame:
    """1:1 nearest-neighbour matching on the propensity score, with replacement.

    Returns a DataFrame with positional indices ``treated_idx``, ``control_idx``
    and the absolute score ``distance``. Pairs beyond ``caliper`` are dropped.
    """
    ps = np.asarray(ps, dtype=float)
    t = np.asarray(treated).astype(bool)
    ti, ci = np.flatnonzero(t), np.flatnonzero(~t)
    if len(ti) == 0 or len(ci) == 0:
        raise ValueError("both treated and control units are required")
    d = np.abs(ps[ti][:, None] - ps[ci][None, :])
    j = d.argmin(axis=1)
    out = pd.DataFrame(
        {"treated_idx": ti, "control_idx": ci[j], "distance": d[np.arange(len(ti)), j]}
    )
    if caliper is not None:
        out = out[out["distance"] <= caliper].reset_index(drop=True)
    return out
