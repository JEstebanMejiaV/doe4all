"""Power transformations of the response: Box-Cox and Yeo-Johnson."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import optimize, special, stats

from doe4all._validate import check_open_unit


@dataclass(frozen=True, eq=False)
class TransformResult:
    """Transformed values, the lambda used and its confidence interval (if any)."""

    values: np.ndarray
    lmbda: float
    ci: tuple[float, float] | None

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.transform_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def _as_1d(y: ArrayLike) -> np.ndarray:
    a = np.asarray(y, dtype=float)
    if a.ndim != 1 or len(a) < 3:
        raise ValueError("y must be a one-dimensional array with at least 3 values")
    if not np.isfinite(a).all():
        raise ValueError("y must not contain NaN or infinite values")
    return a


def box_cox(
    y: ArrayLike, lmbda: float | None = None, alpha: float = 0.05
) -> TransformResult:
    """Box-Cox transformation of strictly positive data.

    When ``lmbda`` is None it is estimated by maximum likelihood and a
    ``1 - alpha`` profile-likelihood confidence interval is returned.
    """
    check_open_unit("alpha", alpha)
    a = _as_1d(y)
    if (a <= 0).any():
        raise ValueError("Box-Cox requires strictly positive data")
    if lmbda is not None:
        return TransformResult(stats.boxcox(a, lmbda=lmbda), float(lmbda), None)
    values, lam, ci = stats.boxcox(a, alpha=alpha)
    return TransformResult(values, float(lam), (float(ci[0]), float(ci[1])))


def inverse_box_cox(values: ArrayLike, lmbda: float) -> np.ndarray:
    """Invert :func:`box_cox` for a given ``lmbda``."""
    v = np.asarray(values, dtype=float)
    if abs(lmbda) < 1e-8:
        return np.exp(v)
    return special.inv_boxcox(v, lmbda)


def yeo_johnson(
    y: ArrayLike, lmbda: float | None = None, alpha: float = 0.05
) -> TransformResult:
    """Yeo-Johnson transformation, valid for any real data.

    When ``lmbda`` is None it is estimated by maximum likelihood and a
    ``1 - alpha`` profile-likelihood interval is computed on [-10, 10]. A bound
    that falls outside that range is reported as NaN.
    """
    check_open_unit("alpha", alpha)
    a = _as_1d(y)
    if lmbda is not None:
        return TransformResult(stats.yeojohnson(a, lmbda=lmbda), float(lmbda), None)
    values, lam = stats.yeojohnson(a)
    cutoff = stats.yeojohnson_llf(lam, a) - 0.5 * stats.chi2.ppf(1 - alpha, 1)

    def g(x):
        return stats.yeojohnson_llf(x, a) - cutoff

    def bound(direction: int) -> float:
        lim = 10.0 * direction
        if g(lim) > 0:
            return float("nan")
        lo, hi = (lam, lim) if direction > 0 else (lim, lam)
        return float(optimize.brentq(g, lo, hi))

    return TransformResult(values, float(lam), (bound(-1), bound(1)))


def inverse_yeo_johnson(values: ArrayLike, lmbda: float) -> np.ndarray:
    """Invert :func:`yeo_johnson` for a given ``lmbda``."""
    v = np.asarray(values, dtype=float)
    out = np.empty_like(v)
    pos = v >= 0
    if abs(lmbda) < 1e-8:
        out[pos] = np.expm1(v[pos])
    else:
        out[pos] = np.power(v[pos] * lmbda + 1.0, 1.0 / lmbda) - 1.0
    neg = ~pos
    if abs(lmbda - 2.0) < 1e-8:
        out[neg] = 1.0 - np.exp(-v[neg])
    else:
        out[neg] = 1.0 - np.power(-(2.0 - lmbda) * v[neg] + 1.0, 1.0 / (2.0 - lmbda))
    return out
