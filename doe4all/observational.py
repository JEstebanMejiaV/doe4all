"""Tools for observational studies: propensity scores, balance, matching."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import optimize, special

from doe4all import _linmodel
from doe4all._validate import check_int, check_open_unit, require_columns


def _binary(treated, name: str = "treated") -> np.ndarray:
    t = np.asarray(treated)
    if t.dtype == bool:
        t = t.astype(float)
    t = t.astype(float)
    vals = set(np.unique(t))
    if not vals <= {0.0, 1.0} or len(vals) < 2:
        raise ValueError(f"{name} must be binary with both groups present")
    return t


def propensity_scores(
    X: pd.DataFrame, treated: ArrayLike, l2: float = 1e-6
) -> np.ndarray:
    """Logistic-regression propensity scores P(treated=1 | X), strictly in (0, 1)."""
    t = _binary(treated)
    if len(t) != len(X):
        raise ValueError("X and treated must have the same length")
    A = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])

    def nll(w):
        z = A @ w
        return np.sum(np.logaddexp(0, z) - t * z) + l2 * np.sum(w[1:] ** 2)

    def grad(w):
        g = A.T @ (special.expit(A @ w) - t)
        g[1:] += 2 * l2 * w[1:]
        return g

    res = optimize.minimize(nll, np.zeros(A.shape[1]), jac=grad, method="BFGS")
    return np.clip(special.expit(A @ res.x), 1e-10, 1 - 1e-10)


def _wstats(x: np.ndarray, w: np.ndarray):
    m = np.average(x, weights=w)
    v = np.average((x - m) ** 2, weights=w)
    return m, v


def standardized_mean_difference(
    x: ArrayLike, treated: ArrayLike, weights: ArrayLike | None = None
) -> float:
    """SMD of a covariate between treated and control (pooled SD)."""
    x = np.asarray(x, dtype=float)
    t = np.asarray(treated).astype(bool)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    x1, x0, w1, w0 = x[t], x[~t], w[t], w[~t]
    if len(x1) < 2 or len(x0) < 2:
        raise ValueError("each group needs at least 2 observations")
    m1, v1 = _wstats(x1, w1)
    m0, v0 = _wstats(x0, w0)
    if weights is None:
        v1, v0 = x1.var(ddof=1), x0.var(ddof=1)
    pooled = np.sqrt((v1 + v0) / 2)
    if pooled == 0:
        return 0.0
    return float((m1 - m0) / pooled)


def balance_table(
    X: pd.DataFrame, treated: ArrayLike, weights: ArrayLike | None = None
) -> pd.DataFrame:
    """Covariate means by group and SMD (optionally weighted)."""
    t = _binary(treated).astype(bool)
    w = np.ones(len(X)) if weights is None else np.asarray(weights, dtype=float)
    mean_t = {c: np.average(X[c].to_numpy(float)[t], weights=w[t]) for c in X.columns}
    mean_c = {c: np.average(X[c].to_numpy(float)[~t], weights=w[~t]) for c in X.columns}
    smd = {c: standardized_mean_difference(X[c], t, weights) for c in X.columns}
    return pd.DataFrame({"mean_treated": mean_t, "mean_control": mean_c, "smd": smd})


def ate_ipw(
    y: ArrayLike, treated: ArrayLike, ps: ArrayLike, clip: float = 0.01
) -> float:
    """Average treatment effect via normalized inverse-probability weighting."""
    y = np.asarray(y, dtype=float)
    t = _binary(treated)
    p = np.clip(np.asarray(ps, dtype=float), clip, 1 - clip)
    w1, w0 = t / p, (1 - t) / (1 - p)
    return float((w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum())


def ate_aipw(
    y: ArrayLike,
    X: pd.DataFrame,
    treated: ArrayLike,
    ps: ArrayLike | None = None,
    clip: float = 0.01,
) -> float:
    """Doubly robust (augmented IPW) estimate of the average treatment effect."""
    y = np.asarray(y, dtype=float)
    t = _binary(treated)
    A = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
    p = propensity_scores(X, t) if ps is None else np.asarray(ps, dtype=float)
    p = np.clip(p, clip, 1 - clip)
    mu = {}
    for arm in (0, 1):
        m = t == arm
        coef, *_ = np.linalg.lstsq(A[m], y[m], rcond=None)
        mu[arm] = A @ coef
    psi = mu[1] - mu[0] + t * (y - mu[1]) / p - (1 - t) * (y - mu[0]) / (1 - p)
    return float(psi.mean())


def ate_stratified(
    y: ArrayLike, treated: ArrayLike, ps: ArrayLike, n_strata: int = 5
) -> float:
    """Stratified estimate: difference in means within propensity quantile strata."""
    check_int("n_strata", n_strata, 1)
    y = np.asarray(y, dtype=float)
    t = _binary(treated).astype(bool)
    ps = np.asarray(ps, dtype=float)
    edges = np.quantile(ps, np.linspace(0, 1, n_strata + 1)[1:-1])
    strata = np.searchsorted(edges, ps, side="right")
    effects, sizes = [], []
    for s in np.unique(strata):
        m = strata == s
        if (m & t).any() and (m & ~t).any():
            effects.append(y[m & t].mean() - y[m & ~t].mean())
            sizes.append(m.sum())
    if not effects:
        raise ValueError("no stratum contains both treated and control units")
    return float(np.average(effects, weights=sizes))


def diff_in_diff(data: pd.DataFrame, outcome: str, treated: str, post: str) -> float:
    """Difference-in-differences estimate from group-by-period means."""
    require_columns(data, (outcome, treated, post))
    g = data.groupby([data[treated].astype(int), data[post].astype(int)])[
        outcome
    ].mean()
    try:
        return float((g[(1, 1)] - g[(1, 0)]) - (g[(0, 1)] - g[(0, 0)]))
    except KeyError as e:
        raise ValueError("every treated/post combination must have observations") from e


def match_nearest(
    ps: ArrayLike, treated: ArrayLike, caliper: float | None = None
) -> pd.DataFrame:
    """1:1 nearest-neighbour matching on the propensity score, with replacement.

    Returns a DataFrame with positional indices ``treated_idx``, ``control_idx``
    and the absolute score ``distance``. Pairs beyond ``caliper`` are dropped.
    """
    ps = np.asarray(ps, dtype=float)
    t = _binary(treated).astype(bool)
    ti, ci = np.flatnonzero(t), np.flatnonzero(~t)
    d = np.abs(ps[ti][:, None] - ps[ci][None, :])
    j = d.argmin(axis=1)
    out = pd.DataFrame(
        {"treated_idx": ti, "control_idx": ci[j], "distance": d[np.arange(len(ti)), j]}
    )
    if caliper is not None:
        out = out[out["distance"] <= caliper].reset_index(drop=True)
    return out


def _take(a, idx):
    if isinstance(a, (pd.DataFrame, pd.Series)):
        return a.iloc[idx].reset_index(drop=True)
    return np.asarray(a)[idx]


def bootstrap_ci(
    estimator: Callable[..., float],
    *arrays,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval over resampled units."""
    check_int("n_boot", n_boot, 2)
    check_open_unit("level", level)
    if not arrays:
        raise ValueError("at least one data array is required")
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(float(estimator(*[_take(a, idx) for a in arrays])))
        except ValueError:
            continue
    if not vals:
        raise ValueError("estimator failed on every bootstrap resample")
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
