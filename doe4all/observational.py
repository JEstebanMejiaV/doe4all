"""Tools for observational studies: propensity scores, balance, matching."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from numbers import Real
from typing import Callable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import optimize, special, stats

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
    return _predict_score(A, t, A, l2)


def _predict_score(
    A: np.ndarray, t: np.ndarray, new: np.ndarray, l2: float = 1e-6
) -> np.ndarray:
    """Fit only on A, then predict for new, both including the intercept."""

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
        options={"maxiter": 1000, "maxls": 80, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not res.success:
        raise ValueError(f"propensity model did not converge: {res.message}")
    if not np.isfinite(res.x).all() or not np.isfinite(res.fun):
        raise ValueError("propensity model returned a non-finite fit")
    return np.clip(special.expit(new @ res.x), 1e-10, 1 - 1e-10)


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
    X: pd.DataFrame,
    treated: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    fixed_denominator: bool = False,
) -> pd.DataFrame:
    """Covariate means by group and SMD (optionally weighted).

    Covariates with complete separation have undefined SMD (NaN) and are
    listed in the result's ``attrs["separated"]``.
    Set fixed_denominator=True to use the original unweighted pooled SD
    before and after adjustment, including when some observations have zero weight.
    """
    t = _binary(treated).astype(bool)
    values = _numeric(X, "X", len(t), ndim=2)
    w = _balance_weights(weights, t)
    if fixed_denominator and w is not None:
        rows = []
        for name, x in zip(X.columns, values.T):
            m1, _ = _group_stats(x[t], w[t])
            m0, _ = _group_stats(x[~t], w[~t])
            scale = np.sqrt(
                (_group_stats(x[t], None)[1] + _group_stats(x[~t], None)[1]) / 2
            )
            smd = (m1 - m0) / scale if scale else _balance_row(x, t, None, name)[2]
            rows.append((m1, m0, smd))
    else:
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
    # Only the neighbours of the insertion position can minimize distance.
    # Collapse duplicates to the first original row and resolve ties by row,
    # exactly as argmin on the former treated-by-control matrix did.
    values, first = np.unique(ps[ci], return_index=True)
    x = ps[ti]
    pos = np.searchsorted(values, x)
    left = np.maximum(pos - 1, 0)
    right = np.minimum(pos, len(values) - 1)
    dl, dr = np.abs(x - values[left]), np.abs(x - values[right])
    j = np.where(
        (dl < dr) | ((dl == dr) & (first[left] < first[right])),
        first[left],
        first[right],
    )
    distance = np.minimum(dl, dr)
    # Distinct floats can round to the same distance on one side too.
    plateau = (np.abs(x - values[np.maximum(left - 1, 0)]) == distance) & (left > 0)
    plateau |= (
        np.abs(x - values[np.minimum(right + 1, len(values) - 1)]) == distance
    ) & (right + 1 < len(values))
    for k in np.flatnonzero(plateau):
        j[k] = np.abs(ps[ci] - x[k]).argmin()
    out = pd.DataFrame({"treated_idx": ti, "control_idx": ci[j], "distance": distance})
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


@dataclass(frozen=True, eq=False)
class EffectEstimate:
    """A mean difference, normal influence interval and unit-level diagnostics.

    The optional percentile bootstrap is separate. For AIPW, predictions and
    fold IDs are in input order. Supplied propensities are treated as known.
    """

    method: str
    target: str
    estimate: float
    se: float
    ci: tuple[float, float]
    influence: np.ndarray
    scores: np.ndarray
    weights: np.ndarray
    bootstrap: tuple[float, float] | None = None
    folds: np.ndarray | None = None
    mu0: np.ndarray | None = None
    mu1: np.ndarray | None = None


def _interval(
    theta: float, influence: np.ndarray, level: float
) -> tuple[float, tuple[float, float]]:
    check_open_unit("level", level)
    se = float(np.linalg.norm(influence) / len(influence))
    if not np.isfinite([theta, se]).all():
        raise ValueError("non-finite estimate or influence function")
    half = float(stats.norm.isf((1 - level) / 2) * se)
    return se, (theta - half, theta + half)


def _ipw_weights(t: np.ndarray, p: np.ndarray, target: str) -> np.ndarray:
    if target == "ATT":
        return np.where(t == 1, 1.0, p / (1 - p))
    if target != "ATE":
        raise ValueError("target must be ATE or ATT")
    return np.where(t == 1, 1 / p, 1 / (1 - p))


def _difference(y: np.ndarray, t: np.ndarray, w: np.ndarray) -> float:
    return float(
        np.average(y[t == 1], weights=w[t == 1])
        - np.average(y[t == 0], weights=w[t == 0])
    )


def ipw_effect(
    y: ArrayLike,
    X: pd.DataFrame,
    treated: ArrayLike,
    *,
    target: str = "ATE",
    ps: ArrayLike | None = None,
    level: float = 0.95,
    n_boot: int = 0,
    seed: int | None = None,
) -> EffectEstimate:
    """Hájek IPW for ATE or ATT with independent-unit influence inference.

    With estimated logistic propensities the sandwich includes the fitted
    score equations. With known ps the interval conditions on that rule.
    Positive n_boot also resamples rows and refits estimated propensities.
    No additional weight cap or row exclusion is applied. Logistic prediction
    has the same numerical bounds as propensity_scores.
    """
    t = _binary(treated)
    values = _numeric(y, "y", len(t))
    cov = _numeric(X, "X", len(t), ndim=2)
    check_int("n_boot", n_boot, 0)
    if n_boot == 1:
        raise ValueError("n_boot must be zero or at least 2")
    if min(t.sum(), len(t) - t.sum()) < 2:
        raise ValueError("need at least two units per arm")
    p = _weighting_scores(propensity_scores(X, t) if ps is None else ps, t, 0)
    w = _ipw_weights(t, p, target)
    w1, w0 = w * t, w * (1 - t)
    m1, m0 = float(w1 @ values / w1.sum()), float(w0 @ values / w0.sum())
    theta = m1 - m0
    influence = w1 * (values - m1) / w1.mean() - w0 * (values - m0) / w0.mean()
    if ps is None:
        # Differentiate both normalized means through the logistic fit.
        a = np.column_stack([np.ones(len(t)), cov])
        slope = np.where(t == 1, p - 1, p) if target == "ATE" else 1 - t
        gradient = a.T @ (influence * slope)
        info = (a.T * (p * (1 - p))) @ a
        info[1:, 1:] += 2e-6 * np.eye(cov.shape[1])
        correction = np.linalg.solve(info, gradient)
        influence += (t - p) * (a @ correction)
        influence -= influence.mean()
    se, ci = _interval(theta, influence, level)
    boot = None
    if n_boot:

        def refit(outcome, features, arm, scores):
            treatment = _binary(arm)
            prob = propensity_scores(features, treatment) if ps is None else scores
            prob = _weighting_scores(prob, treatment, 0)
            return _difference(
                outcome, treatment, _ipw_weights(treatment, prob, target)
            )

        boot = bootstrap_ci(
            refit, values, X, t, p, n_boot=n_boot, level=level, seed=seed
        )
    return EffectEstimate("IPW", target, theta, se, ci, influence, p, w, bootstrap=boot)


def crossfit_aipw(
    y: ArrayLike,
    X: pd.DataFrame,
    treated: ArrayLike,
    *,
    ps: ArrayLike | None = None,
    n_folds: int = 5,
    level: float = 0.95,
    seed: int | None = None,
) -> EffectEstimate:
    """ATE from the unnormalized DoubleML IRM score with out-of-fold nuisance fits.

    Each stratified training split fits two separate linear outcome models
    and, unless known scores are supplied, a logistic propensity model.
    Independent units, overlap and sufficiently accurate nuisance fits are
    needed for the normal interval. Use the same seed to audit splits.
    """
    t = _binary(treated)
    values = _numeric(y, "y", len(t))
    a = np.column_stack([np.ones(len(t)), _numeric(X, "X", len(t), ndim=2)])
    check_int("n_folds", n_folds, 2)
    if n_folds > min(t.sum(), len(t) - t.sum()):
        raise ValueError("n_folds exceeds the size of the smaller group")
    rng = np.random.default_rng(seed)
    folds = np.empty(len(t), int)
    for arm in (0, 1):
        idx = rng.permutation(np.flatnonzero(t == arm))
        folds[idx] = np.arange(len(idx)) % n_folds
    p = np.empty(len(t)) if ps is None else _scores(ps, len(t))
    mu = np.empty((2, len(t)))
    for k in range(n_folds):
        hold = folds == k
        train = ~hold
        if ps is None:
            p[hold] = _predict_score(a[train], t[train], a[hold])
        for arm in (0, 1):
            use = train & (t == arm)
            coef = np.linalg.lstsq(a[use], values[use], rcond=None)[0]
            mu[arm, hold] = a[hold] @ coef
    p = _weighting_scores(p, t, 0)
    w = _ipw_weights(t, p, "ATE")
    score = mu[1] - mu[0] + w * (t * (values - mu[1]) - (1 - t) * (values - mu[0]))
    theta = float(score.mean())
    influence = score - theta
    se, ci = _interval(theta, influence, level)
    return EffectEstimate(
        "AIPW", "ATE", theta, se, ci, influence, p, w, folds=folds, mu0=mu[0], mu1=mu[1]
    )


def _support_mask(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Empirical intersection of score ranges before any weight modification."""
    a, b = p[t == 1], p[t == 0]
    return (
        (p >= max(a.min(), b.min())) & (p <= min(a.max(), b.max())) & (p > 0) & (p < 1)
    )


def _ess(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w @ w)) if np.any(w) else 0.0


def simulate_adoption(
    n: int = 1000,
    *,
    scenario: str = "overlap",
    seed: int | None = None,
    balanced: bool = True,
) -> pd.DataFrame:
    """Case 07 voluntary adoption with effects 2 and 6 at low and high experience.

    The population is half experienced. Use balanced=False for iid sampling.
    Hidden motivation increases adoption probability by 0.15 relative to its
    stratum average (versus -0.15 without motivation) and output by 4.
    The missing scenario loses outcomes independently at two visits.
    """
    check_int("n", n, 4)
    if scenario not in ("overlap", "no_support", "hidden", "missing"):
        raise ValueError("unknown adoption scenario")
    if balanced and n % 2:
        raise ValueError("balanced simulation needs an even n")
    rng = np.random.default_rng(seed)
    x = rng.permutation(np.arange(n) % 2) if balanced else rng.integers(2, size=n)
    hidden = rng.integers(2, size=n) if scenario == "hidden" else np.zeros(n)
    p = np.where(x == 1, 0.8, 0.2)
    if scenario == "hidden":
        p += 0.3 * (hidden - 0.5)
    d = x.copy() if scenario == "no_support" else (rng.random(n) < p).astype(int)
    baseline = 10 + 3 * x + 4 * hidden
    y = baseline + (2 + 4 * x) * d + rng.normal(size=n)
    mid = baseline + (1 + 2 * x) * d + rng.normal(size=n)
    if scenario == "missing":
        drop = rng.random(n)
        mid[drop < 0.1] = np.nan
        y[drop < 0.2] = np.nan
    return pd.DataFrame({"experience": x, "adopted": d, "week_2": mid, "output": y})


# Staggered-adoption DiD lives in its own module, with aliases here for users
# who already import observational-study methods from this module.
from doe4all.causal import (  # noqa: E402
    DIDResult,
    PanelAudit,
    StaggeredDIDResult,
    analyze_staggered_did,
    did_staggered,
    placebo_test,
    plot_event_study,
    plot_staggered_did,
    staggered_did,
    validate_did_panel,
    validate_panel,
)
