"""Optimal design criteria (D, A, I, G) with a vectorized exchange algorithm.

For a design with model matrix ``X`` (n runs, p parameters) and information
matrix ``M = X'X``, the criteria are:

* D: maximize ``log det M``.
* A: minimize ``trace(M^-1)``.
* I: minimize the average of ``x' M^-1 x`` over the candidate (region) points.
* G: minimize the maximum of ``x' M^-1 x`` over the candidate (region) points.

The scaled prediction variance is ``SPV(x) = n x' M^-1 x``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from doe4all._formula import ModelSpec, build_model_matrix
from doe4all._validate import check_dataframe, check_int

CRITERIA = ("D", "A", "I", "G")
_MAX_G_CANDIDATES = 3000


def _check_criterion(criterion: str) -> str:
    c = str(criterion).upper()
    if c not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}, got {criterion!r}")
    return c


def _matrix(df: pd.DataFrame, formula: str) -> np.ndarray:
    return build_model_matrix(df, formula)[0].to_numpy(float)


def _design_matrices(
    design: pd.DataFrame, formula: str, points: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Encode the design and any subset of its levels in the same basis."""
    spec = ModelSpec.from_data(design, formula)
    X = spec.matrix(design)[0].to_numpy(float)
    Xp = spec.matrix(points)[0].to_numpy(float)
    return X, Xp


def _safe_inverse(Ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Invert a batch of matrices; returns ``(inverses, ok)``.

    ``slogdet`` can call a matrix well conditioned that some LAPACK builds then
    refuse to invert (macOS Accelerate raises ``LinAlgError``). Such matrices are
    reported as not invertible instead of aborting the whole batch.
    """
    try:
        inv = np.linalg.inv(Ms)
        good = np.asarray(np.isfinite(inv).all(axis=(1, 2)))
        return inv, good
    except np.linalg.LinAlgError:
        inv = np.zeros_like(Ms)
        good = np.zeros(len(Ms), dtype=bool)
        for i, m in enumerate(Ms):
            try:
                inv[i] = np.linalg.inv(m)
                good[i] = bool(np.isfinite(inv[i]).all())
            except np.linalg.LinAlgError:
                pass
        return inv, good


def _numerically_full_rank(Ms: np.ndarray) -> np.ndarray:
    """Return a scale-aware full-rank mask for information matrices."""
    try:
        singular = np.linalg.svd(Ms, compute_uv=False)
    except np.linalg.LinAlgError:
        return np.zeros(len(Ms), dtype=bool)
    tolerance = np.finfo(float).eps * Ms.shape[-1] * singular[:, 0]
    return singular[:, -1] > tolerance


def _objective(Ms: np.ndarray, criterion: str, Xc: np.ndarray, sigma: np.ndarray):
    """Value to minimize for a batch of information matrices (inf if singular)."""
    b = Ms.shape[0]
    sign, logdet = np.linalg.slogdet(Ms)
    ok = (sign > 0) & np.isfinite(logdet) & _numerically_full_rank(Ms)
    out = np.full(b, np.inf)
    if not ok.any():
        return out
    if criterion == "D":
        out[ok] = -logdet[ok]
        return out
    where = np.flatnonzero(ok)
    inv, good = _safe_inverse(Ms[where])
    ok[where[~good]] = False
    inv = inv[good]
    if not ok.any():
        return out
    if criterion == "A":
        out[ok] = np.einsum("nii->n", inv)
    elif criterion == "I":
        out[ok] = np.einsum("nij,ji->n", inv, sigma)
    else:
        spv = np.einsum("ci,nij,cj->nc", Xc, inv, Xc, optimize=True)
        out[ok] = spv.max(axis=1)
    return out


def _exchange(
    Xc: np.ndarray,
    idx: np.ndarray,
    criterion: str,
    sigma: np.ndarray,
    m_fixed: np.ndarray | None = None,
    ridge: float = 0.0,
    max_sweeps: int = 100,
):
    """Coordinate exchange: replace one run at a time by the best candidate."""
    p = Xc.shape[1]
    fixed = np.zeros((p, p)) if m_fixed is None else m_fixed
    reg = ridge * np.eye(p)
    outer = np.einsum("ni,nj->nij", Xc, Xc)
    M = fixed + Xc[idx].T @ Xc[idx] + reg
    cur = _objective(M[None], criterion, Xc, sigma)[0]
    for _ in range(max_sweeps):
        improved = False
        for pos in range(len(idx)):
            xo = Xc[idx[pos]]
            base = M - np.outer(xo, xo)
            vals = _objective(base[None] + outer, criterion, Xc, sigma)
            j = int(np.argmin(vals))
            if vals[j] < cur - 1e-10:
                idx[pos] = j
                M = base + outer[j]
                cur = vals[j]
                improved = True
        if not improved:
            break
    return idx, cur


@dataclass(frozen=True, eq=False)
class OptimalDesignResult:
    """Result of :func:`optimal_design`.

    ``d_efficiency`` is ``det(X'X)^(1/p) / n``. ``a_value`` is ``trace((X'X)^-1)``.
    ``i_value`` is the mean scaled prediction variance and ``g_efficiency`` is
    ``p / max SPV``, both over the candidate set.
    """

    design: pd.DataFrame
    criterion: str
    d_efficiency: float
    a_value: float
    i_value: float
    g_efficiency: float
    log_det: float

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.optimal_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def _metrics(X: np.ndarray, Xc: np.ndarray) -> tuple[float, float, float, float, float]:
    n, p = X.shape
    M = X.T @ X
    sign, logdet = np.linalg.slogdet(M)
    if sign <= 0:
        return 0.0, np.inf, np.inf, 0.0, -np.inf
    try:
        inv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return 0.0, np.inf, np.inf, 0.0, -np.inf
    spv = n * np.einsum("ci,ij,cj->c", Xc, inv, Xc)
    return (
        float(np.exp(logdet / p) / n),
        float(np.trace(inv)),
        float(spv.mean()),
        float(p / spv.max()),
        float(logdet),
    )


def optimal_design(
    candidates: pd.DataFrame,
    formula: str,
    n_runs: int,
    criterion: str = "D",
    seed: int | None = None,
    n_starts: int = 10,
) -> OptimalDesignResult:
    """Choose ``n_runs`` rows of ``candidates`` that are optimal for ``criterion``.

    Uses random starts and a vectorized coordinate exchange. Replicated rows are
    allowed. The I and G criteria evaluate prediction variance over the full
    candidate set, which should therefore cover the region of interest.
    """
    check_dataframe("candidates", candidates)
    check_int("n_runs", n_runs, 1)
    check_int("n_starts", n_starts, 1)
    crit = _check_criterion(criterion)
    Xc = _matrix(candidates, formula)
    N, p = Xc.shape
    if n_runs < p:
        raise ValueError(
            f"n_runs ({n_runs}) must be >= number of model parameters ({p})"
        )
    if crit == "G" and N > _MAX_G_CANDIDATES:
        raise ValueError(
            f"G-optimality supports at most {_MAX_G_CANDIDATES} candidates"
        )
    sigma = Xc.T @ Xc / N
    rng = np.random.default_rng(seed)
    best_idx, best_val = None, np.inf
    for _ in range(n_starts):
        idx = None
        for _try in range(200):
            cand = rng.choice(N, size=n_runs, replace=n_runs > N)
            M = Xc[cand].T @ Xc[cand]
            if np.isfinite(_objective(M[None], crit, Xc, sigma)[0]):
                idx = cand
                break
        if idx is None:
            continue
        idx, val = _exchange(Xc, idx, crit, sigma)
        if val < best_val - 1e-12:
            best_idx, best_val = idx.copy(), val
    if best_idx is None:
        raise ValueError("could not find a non-singular design from the candidates")
    d_eff, a_val, i_val, g_eff, logdet = _metrics(Xc[best_idx], Xc)
    design = candidates.iloc[best_idx].reset_index(drop=True)
    return OptimalDesignResult(design, crit, d_eff, a_val, i_val, g_eff, logdet)


def prediction_variance(
    design: pd.DataFrame, formula: str, points: pd.DataFrame
) -> np.ndarray:
    """Scaled prediction variance ``n x' (X'X)^-1 x`` at each row of ``points``.

    Categorical levels in ``points`` must occur in ``design``.
    """
    check_dataframe("design", design)
    check_dataframe("points", points)
    return _scaled_variance(*_design_matrices(design, formula, points))


def _scaled_variance(X: np.ndarray, Xp: np.ndarray) -> np.ndarray:
    M = X.T @ X
    if np.linalg.slogdet(M)[0] <= 0 or np.linalg.matrix_rank(M) < M.shape[0]:
        raise ValueError("the design cannot estimate this model (singular X'X)")
    try:
        inv = np.linalg.inv(M)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "the design cannot estimate this model (singular X'X)"
        ) from exc
    return len(X) * np.einsum("ci,ij,cj->c", Xp, inv, Xp)


def _region_points(
    design: pd.DataFrame, region: pd.DataFrame | None, n_samples: int, seed
) -> pd.DataFrame:
    if region is not None:
        check_dataframe("region", region)
        return region
    num = design.select_dtypes("number")
    lo, hi = num.min().to_numpy(), num.max().to_numpy()
    rng = np.random.default_rng(seed)
    pts = rng.uniform(lo, hi, size=(n_samples, len(lo)))
    if len(lo) <= 8:
        corners = np.array(list(itertools.product(*zip(lo, hi))))
        pts = np.vstack([corners, pts])
    return pd.DataFrame(pts, columns=num.columns)


def fds_curve(
    design: pd.DataFrame,
    formula: str,
    region: pd.DataFrame | None = None,
    n_samples: int = 2000,
    seed: int | None = None,
) -> pd.DataFrame:
    """Fraction of design space (FDS) curve of the scaled prediction variance.

    Returns ``fraction`` (share of the region with SPV at or below ``spv``) and
    ``spv``, sorted ascending. Without ``region``, points are sampled uniformly in
    the bounding box of the design (plus its corners when there are at most 8
    factors). Supply an explicit ``region`` for categorical factors.
    """
    check_int("n_samples", n_samples, 1)
    pts = _region_points(design, region, n_samples, seed)
    spv = np.sort(prediction_variance(design, formula, pts))
    return pd.DataFrame({"fraction": np.arange(1, len(spv) + 1) / len(spv), "spv": spv})


def design_criteria(
    design: pd.DataFrame,
    formula: str,
    region: pd.DataFrame | None = None,
    n_samples: int = 2000,
    seed: int | None = None,
) -> pd.Series:
    """D, A, I and G summaries for a design and model.

    I and G are computed over ``region`` (default: bounding box of the design).
    Supply an explicit ``region`` for categorical factors.
    """
    check_int("n_samples", n_samples, 1)
    pts = _region_points(design, region, n_samples, seed)
    X, Xp = _design_matrices(design, formula, pts)
    spv = _scaled_variance(X, Xp)
    d_eff, a_val, _, _, logdet = _metrics(X, Xp)
    n, p = X.shape
    return pd.Series(
        {
            "n_runs": float(n),
            "n_params": float(p),
            "d_efficiency": d_eff,
            "a_value": a_val,
            "i_value": float(spv.mean()),
            "g_max": float(spv.max()),
            "g_efficiency": float(p / spv.max()),
            "log_det": logdet,
        }
    )
