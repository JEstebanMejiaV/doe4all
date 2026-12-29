"""Ordinary least squares core with rank checking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg


@dataclass(frozen=True, eq=False)
class OLSResult:
    coef: np.ndarray
    std_err: np.ndarray
    fitted: np.ndarray
    resid: np.ndarray
    leverage: np.ndarray
    df_resid: int
    sigma2: float
    rank: int


def rank_info(X: np.ndarray) -> tuple[int, list[int]]:
    """Return (rank, indices of columns that are linearly dependent)."""
    if X.shape[1] == 0:
        return 0, []
    _, r, piv = linalg.qr(X, mode="economic", pivoting=True)
    d = np.abs(np.diag(r))
    tol = max(X.shape) * np.finfo(float).eps * (d[0] if len(d) else 0.0)
    rank = int((d > tol).sum())
    dropped = sorted(int(i) for i in piv[rank:])
    return rank, dropped


def ols(X: np.ndarray, y: np.ndarray, names: list[str] | None = None) -> OLSResult:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    if len(y) != n:
        raise ValueError("X and y must have the same number of rows")
    rank, dropped = rank_info(X)
    if rank < p:
        labels = [names[i] for i in dropped] if names else dropped
        raise ValueError(f"model matrix is rank deficient; aliased terms: {labels}")
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    resid = y - fitted
    df = n - p
    sigma2 = float(resid @ resid / df) if df > 0 else float("nan")
    q, _ = np.linalg.qr(X)
    lev = (q**2).sum(axis=1)
    xtx_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(xtx_inv) * sigma2) if df > 0 else np.full(p, np.nan)
    return OLSResult(coef, se, fitted, resid, lev, df, sigma2, rank)


def rss(X: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Residual sum of squares and rank, tolerant of rank deficiency."""
    if X.shape[1] == 0:
        return float(np.sum(y**2)), 0
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    return float(r @ r), int(np.linalg.matrix_rank(X))
