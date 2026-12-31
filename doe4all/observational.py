"""Tools for observational studies: propensity scores, balance, matching."""

from __future__ import annotations

import warnings
from numbers import Real
from typing import Callable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import optimize, special

from doe4all._validate import check_int, check_open_unit, require_columns


def _numeric(values, name: str, n: int | None = None, ndim: int = 1) -> np.ndarray:
    try:
        a = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric values") from exc
    if a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if n is not None and len(a) != n:
        raise ValueError(f"{name} and treated must have the same length")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite values")
    return a


def _binary(treated, name: str = "treated") -> np.ndarray:
    t = _numeric(treated, name)
    if set(np.unique(t)) != {0.0, 1.0}:
        raise ValueError(f"{name} must be binary with both groups present")
    return t


def _nonnegative(name: str, value: float) -> None:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number")
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _scores(ps: ArrayLike, n: int) -> np.ndarray:
    p = _numeric(ps, "ps", n)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("ps must contain probabilities in [0, 1]")
    return p


def _weighting_scores(ps: ArrayLike, t: np.ndarray, clip: float) -> np.ndarray:
    _nonnegative("clip", clip)
    if clip >= 0.5:
        raise ValueError("clip must be in [0, 0.5)")
    p = _scores(ps, len(t))
    if np.any((p == 0) | (p == 1)):
        raise ValueError("ps must be strictly between 0 and 1 for weighting")
    p1, p0 = p[t == 1], p[t == 0]
    if p1.max() < p0.min() or p0.max() < p1.min():
        raise ValueError("treated and control ps ranges do not overlap")
    return np.clip(p, clip, 1 - clip)


def propensity_scores(
    X: pd.DataFrame, treated: ArrayLike, l2: float = 1e-6
) -> np.ndarray:
    """Logistic-regression propensity scores P(treated=1 | X), strictly in (0, 1).

    Raise ValueError if the penalized fit fails to converge or is non-finite.
    """
    t = _binary(treated)
    _nonnegative("l2", l2)
    A = np.column_stack([np.ones(len(t)), _numeric(X, "X", len(t), ndim=2)])

    def nll(w):
        z = A @ w
        return np.sum(np.logaddexp(0, z) - t * z) + l2 * np.sum(w[1:] ** 2)

    def grad(w):
        g = A.T @ (special.expit(A @ w) - t)
        g[1:] += 2 * l2 * w[1:]
        return g

    res = optimize.minimize(
        nll,
        np.zeros(A.shape[1]),
        jac=grad,
        method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not res.success:
        raise ValueError(f"propensity model did not converge: {res.message}")
    if not np.isfinite(res.x).all() or not np.isfinite(res.fun):
        raise ValueError("propensity model returned a non-finite fit")
    return np.clip(special.expit(A @ res.x), 1e-10, 1 - 1e-10)


def _balance_weights(weights, t: np.ndarray) -> np.ndarray | None:
    if weights is None:
        if min(t.sum(), (~t).sum()) < 2:
            raise ValueError("each group needs at least 2 observations")
        return None
    w = _numeric(weights, "weights", len(t))
    if (w < 0).any() or min((w[t] > 0).sum(), (w[~t] > 0).sum()) < 2:
        raise ValueError(
            "weights must be nonnegative with at least 2 positive per group"
        )
    return w


def _group_stats(x: np.ndarray, w: np.ndarray | None):
    if w is not None:
        positive = w > 0
        x, w = x[positive], w[positive]
    # Averaging even identical floats (e.g. 0.1) can create spurious variance.
    if (x == x[0]).all():
        return x[0], 0.0
    if w is None:
        return x.mean(), x.var(ddof=1)
    m = np.average(x, weights=w)
    v = np.average((x - m) ** 2, weights=w)
    return m, v


def _balance_row(x: np.ndarray, t: np.ndarray, w: np.ndarray | None, name):
    m1, v1 = _group_stats(x[t], None if w is None else w[t])
    m0, v0 = _group_stats(x[~t], None if w is None else w[~t])
    pooled = np.sqrt((v1 + v0) / 2)
    if pooled > 0:
        return m1, m0, float((m1 - m0) / pooled)
    if m1 == m0:
        return m1, m0, 0.0
    warnings.warn(
        f"{name}: complete separation, SMD is undefined because each group "
        "has a different constant value",
        stacklevel=3,
    )
    return m1, m0, np.nan


def standardized_mean_difference(
    x: ArrayLike, treated: ArrayLike, weights: ArrayLike | None = None
) -> float:
    """SMD of a covariate between treated and control (pooled SD).

    Equal constants yield zero. Different constants yield NaN and a separation
    warning. Each arm needs at least two observations with positive weight.
    """
    t = _binary(treated).astype(bool)
    values = _numeric(x, "x", len(t))
    return _balance_row(values, t, _balance_weights(weights, t), "x")[2]


def balance_table(
    X: pd.DataFrame, treated: ArrayLike, weights: ArrayLike | None = None
) -> pd.DataFrame:
    """Covariate means by group and SMD (optionally weighted).

    Covariates with complete separation have undefined SMD (NaN) and are
    listed in the result's ``attrs["separated"]``.
    """
    t = _binary(treated).astype(bool)
    values = _numeric(X, "X", len(t), ndim=2)
    w = _balance_weights(weights, t)
    rows = [_balance_row(x, t, w, name) for name, x in zip(X.columns, values.T)]
    table = pd.DataFrame(
        rows, index=X.columns, columns=["mean_treated", "mean_control", "smd"]
    )
    table.attrs["separated"] = table.index[table["smd"].isna()].tolist()
    return table


def ate_ipw(
    y: ArrayLike, treated: ArrayLike, ps: ArrayLike, clip: float = 0.01
) -> float:
    """Average treatment effect via normalized inverse-probability weighting."""
    t = _binary(treated)
    y = _numeric(y, "y", len(t))
    p = _weighting_scores(ps, t, clip)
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
    t = _binary(treated)
    y = _numeric(y, "y", len(t))
    A = np.column_stack([np.ones(len(t)), _numeric(X, "X", len(t), ndim=2)])
    p = _weighting_scores(propensity_scores(X, t) if ps is None else ps, t, clip)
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
    """Average differences in means over propensity strata containing both arms.

    Warn if observations are excluded and weight by retained stratum sizes.
    Raise ValueError if there is no mixed stratum.
    """
    check_int("n_strata", n_strata, 1)
    t = _binary(treated).astype(bool)
    y = _numeric(y, "y", len(t))
    ps = _scores(ps, len(t))
    edges = np.quantile(ps, np.linspace(0, 1, n_strata + 1)[1:-1])
    strata = np.searchsorted(edges, ps, side="right")
    effects, sizes = [], []
    observed = np.unique(strata)
    for s in observed:
        m = strata == s
        if (m & t).any() and (m & ~t).any():
            effects.append(y[m & t].mean() - y[m & ~t].mean())
            sizes.append(m.sum())
    if not effects:
        raise ValueError("no stratum contains both treated and control units")
    if len(effects) < len(observed):
        warnings.warn(
            f"Excluded {len(observed) - len(effects)} single-group strata. "
            f"Retained {sum(sizes)} of {len(t)} observations in strata with both groups.",
            stacklevel=2,
        )
    return float(np.average(effects, weights=sizes))


def diff_in_diff(data: pd.DataFrame, outcome: str, treated: str, post: str) -> float:
    """Difference-in-differences estimate from group-by-period means."""
    require_columns(data, (outcome, treated, post))
    t = _binary(data[treated], treated)
    p = _binary(data[post], post)
    y = _numeric(data[outcome], outcome)
    g = pd.Series(y).groupby([t, p]).mean()
    try:
        return float((g[(1, 1)] - g[(1, 0)]) - (g[(0, 1)] - g[(0, 0)]))
    except KeyError as e:
        raise ValueError("every treated/post combination must have observations") from e


def match_nearest(
    ps: ArrayLike, treated: ArrayLike, caliper: float | None = None
) -> pd.DataFrame:
    """1:1 nearest-neighbour matching on the propensity score, with replacement.

    Returns a DataFrame with positional indices ``treated_idx``, ``control_idx``
    and the absolute score ``distance``. Pairs beyond ``caliper`` are dropped
    with a warning. Raise ValueError if no pair qualifies.
    """
    t = _binary(treated).astype(bool)
    ps = _scores(ps, len(t))
    if caliper is not None:
        _nonnegative("caliper", caliper)
    ti, ci = np.flatnonzero(t), np.flatnonzero(~t)
    d = np.abs(ps[ti][:, None] - ps[ci][None, :])
    j = d.argmin(axis=1)
    out = pd.DataFrame(
        {"treated_idx": ti, "control_idx": ci[j], "distance": d[np.arange(len(ti)), j]}
    )
    if caliper is not None:
        out = out[out["distance"] <= caliper].reset_index(drop=True)
        if out.empty:
            raise ValueError("no pair falls within the caliper")
        if len(out) < len(ti):
            warnings.warn(
                f"Matched {len(out)} of {len(ti)} treated observations within "
                f"the caliper. Excluded {len(ti) - len(out)} unmatched treated units.",
                stacklevel=2,
            )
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
    """Percentile bootstrap confidence interval over jointly resampled rows.

    The estimator is called anew on each draw. Value errors, numerical
    failures and non-finite estimates are counted and reported. At least
    two finite estimates are required.
    """
    check_int("n_boot", n_boot, 2)
    check_open_unit("level", level)
    if not arrays:
        raise ValueError("at least one data array is required")
    n = len(arrays[0])
    if n < 2 or any(len(a) != n for a in arrays):
        raise ValueError("bootstrap arrays must have the same length of at least 2")
    for a in arrays:
        values = np.asarray(a)
        if pd.isna(values).any() or np.isin(values, [np.inf, -np.inf]).any():
            raise ValueError(
                "bootstrap arrays cannot contain missing or infinite values"
            )
    rng = np.random.default_rng(seed)
    vals = []
    nonfinite = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            result = float(estimator(*[_take(a, idx) for a in arrays]))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
        if np.isfinite(result):
            vals.append(result)
        else:
            nonfinite += 1
    if len(vals) < n_boot:
        message = (
            f"{n_boot - len(vals)} of {n_boot} bootstrap resamples failed "
            f"({nonfinite} non-finite estimates)."
        )
        if len(vals) < 2:
            raise ValueError(f"{message} Need at least 2 successful resamples.")
        warnings.warn(
            f"{message} Interval uses {len(vals)} successful resamples.", stacklevel=2
        )
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
