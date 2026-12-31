"""Power by simulation, for designs and tests without a closed formula."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import special, stats

from doe4all._formula import build_model_matrix, parse_formula
from doe4all._linmodel import rank_info
from doe4all._validate import (
    check_dataframe,
    check_int,
    check_open_unit,
    check_positive,
)


@dataclass(frozen=True)
class PowerResult:
    """Rejection rate and Wilson interval over all ``n_sim`` attempted studies."""

    power: float
    ci: tuple[float, float]
    n_sim: int
    alpha: float
    n_failed: int = 0

    @property
    def n_valid(self) -> int:
        """Number of studies that produced a valid test."""
        return self.n_sim - self.n_failed

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.power_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def _wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    z = float(stats.norm.ppf(1 - (1 - level) / 2))
    p = k / n
    if k == 0:
        return 0.0, float(z**2 / (n + z**2))
    if k == n:
        return float(n / (n + z**2)), 1.0
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(max(centre - half, 0.0)), float(min(centre + half, 1.0))


def _plan_test(
    treatment: np.ndarray, response: np.ndarray, retained: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit unit means on treatment and block intercepts, one study per row.

    Arrays have axes (study, block, assignment unit within block). With one
    block this is the pooled two-sample t test, with pairs the paired t test.
    """
    counts = retained.sum(axis=2, keepdims=True)

    def centered(values: np.ndarray) -> np.ndarray:
        means = (values * retained).sum(axis=2, keepdims=True) / counts.clip(min=1)
        return (values - means) * retained

    x, y = centered(treatment), centered(response)
    df = (counts - (counts > 0)).sum(axis=(1, 2)) - 1
    info = (x * x).sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        estimate = (x * y).sum(axis=(1, 2)) / info
        residual = y - estimate[:, None, None] * x
        se = np.sqrt((residual**2).sum(axis=(1, 2)) / df / info)
        p = 2 * special.stdtr(df, -np.abs(estimate / se))
    p[(df <= 0) | (info <= 0) | (se <= 0) | ~np.isfinite(se)] = np.nan
    return estimate, se, df, p


def _simulate_plan(
    rng: np.random.Generator,
    *,
    units: int,
    block_size: int | None,
    runs_per_unit: int,
    effect: float,
    sigma: float,
    unit_sd: float,
    batch_sd: float,
    loss_rate: float,
    n_sim: int,
    alpha: float,
) -> dict[str, float]:
    """Randomize within complete blocks, lose whole units, then fit survivors."""
    size = block_size or units
    blocks = units // size
    allocation = np.arange(size) % 2
    hits = positive = failed = covered = 0
    error_sum = se_sum = 0.0
    chunk = max(1, 250_000 // units)
    for start in range(0, n_sim, chunk):
        shape = (min(chunk, n_sim - start), blocks, size)
        x = rng.permuted(np.broadcast_to(allocation, shape), axis=2)
        # Draw the exact Gaussian run mean. A shared unit intercept does
        # not average away, even with many runs on the same unit.
        y = effect * x + rng.normal(0, sigma / np.sqrt(runs_per_unit), shape)
        if unit_sd:
            y += rng.normal(0, unit_sd, shape)
        if batch_sd:
            batch_shape = (*shape[:2], 1) if block_size else shape
            y += rng.normal(0, batch_sd, batch_shape)
        retained = rng.random(shape) >= loss_rate
        estimate, se, df, p = _plan_test(x, y, retained)
        valid = np.isfinite(p)
        failed += int((~valid).sum())
        hits += int((p <= alpha).sum())
        positive += int(((p <= alpha) & (estimate > 0)).sum())
        error_sum += float((estimate[valid] - effect).sum())
        se_sum += float(se[valid].sum())
        # Invert the same t test at the true effect for interval coverage.
        t = np.abs((estimate[valid] - effect) / se[valid])
        covered += int((2 * special.stdtr(df[valid], -t) >= alpha).sum())

    valid_count = n_sim - failed
    rate = hits / n_sim if valid_count else np.nan
    low, high = _wilson(hits, n_sim) if valid_count else (np.nan, np.nan)
    return {
        "n_sim": n_sim,
        "n_valid": valid_count,
        "n_failed": failed,
        "rejection_rate": rate,
        "positive_rate": positive / n_sim if valid_count else np.nan,
        "mc_se": float(np.sqrt(rate * (1 - rate) / n_sim)),
        "mc_low": low,
        "mc_high": high,
        "mean_se": se_sum / valid_count if valid_count else np.nan,
        "bias": error_sum / valid_count if valid_count else np.nan,
        "coverage": covered / valid_count if valid_count else np.nan,
    }


def simulate_power(
    simulate: Callable[[np.random.Generator], float],
    n_sim: int = 1000,
    alpha: float = 0.05,
    seed: int | None = None,
) -> PowerResult:
    """Estimate power as the share of simulated studies with p-value <= ``alpha``.

    ``simulate`` receives a ``numpy`` random generator, generates one data set,
    analyzes it, and returns a finite p-value in [0, 1]. An invalid value
    stops the simulation.
    """
    check_int("n_sim", n_sim, 1)
    check_open_unit("alpha", alpha)
    rng = np.random.default_rng(seed)
    hits = 0
    for i in range(n_sim):
        p = float(simulate(rng))
        if not 0 <= p <= 1:
            raise ValueError(
                f"simulate must return a finite p-value in [0, 1], got {p} "
                f"on simulation {i + 1}"
            )
        hits += p <= alpha
    return PowerResult(hits / n_sim, _wilson(hits, n_sim), n_sim, alpha)


def _columns_of(owner: list[str], terms: Sequence[str]) -> np.ndarray:
    mask = np.zeros(len(owner), bool)
    for t in terms:
        hit = [o == t for o in owner]
        if not any(hit):
            raise ValueError(f"term {t!r} is not in the model")
        mask |= np.array(hit)
    return mask


def power_design(
    design: pd.DataFrame,
    formula: str,
    coefficients: Mapping[str, float],
    test: str | Sequence[str],
    family: str = "gaussian",
    sigma: float = 1.0,
    n_sim: int = 1000,
    alpha: float = 0.05,
    seed: int | None = None,
) -> PowerResult:
    """Power to detect the effect of the term(s) ``test`` in a given design.

    Data are simulated from the model ``formula`` with the true ``coefficients``
    (a mapping from model-matrix column names, such as ``"Intercept"`` or
    ``"A:B"``, to values). ``family`` is ``"gaussian"`` (partial F test, noise
    standard deviation ``sigma``), ``"poisson"`` (log link) or ``"binomial"``
    (logit link), the last two tested by a likelihood-ratio test. The design
    must have full column rank and positive residual degrees of freedom.
    Failed GLM comparisons (including either fit failing to converge) count
    as non-rejections and are reported in ``n_failed``. If all fail, raise
    ``ValueError`` instead of returning a power estimate.
    """
    check_dataframe("design", design)
    check_int("n_sim", n_sim, 1)
    check_open_unit("alpha", alpha)
    check_positive("sigma", sigma)
    if family not in ("gaussian", "poisson", "binomial"):
        raise ValueError("family must be 'gaussian', 'poisson' or 'binomial'")
    tests = [test] if isinstance(test, str) else list(test)
    if not tests:
        raise ValueError("test must specify at least one term")
    X_df, owner = build_model_matrix(design, formula)
    missing = [c for c in X_df.columns if c not in coefficients]
    if missing:
        raise ValueError(f"missing coefficients for: {missing}")
    beta = np.array([coefficients[c] for c in X_df.columns], float)
    drop = _columns_of(owner, tests)
    X = X_df.to_numpy(float)
    n, p = X.shape
    if (
        not np.isfinite(X).all()
        or not np.isfinite(beta).all()
        or not np.isfinite(sigma)
    ):
        raise ValueError("model matrix, coefficients and sigma must be finite")
    rank, aliased = rank_info(X)
    if rank < p:
        names = [X_df.columns[i] for i in aliased]
        raise ValueError(
            f"model matrix is rank deficient; aliased effects are not estimable: {names}"
        )
    if n <= p:
        raise ValueError("design has no residual degrees of freedom for this model")
    # Full column rank guarantees that removing q columns costs exactly q df.
    df1, df2 = int(drop.sum()), n - p
    eta = X @ beta
    if not np.isfinite(eta).all():
        raise ValueError("linear predictor must be finite")
    rng = np.random.default_rng(seed)

    if family == "gaussian":

        def residual_ss(M, Y):
            Q, _ = np.linalg.qr(M)
            residuals = Y - Q @ (Q.T @ Y)
            return (residuals**2).sum(axis=0)

        Y = eta[:, None] + sigma * rng.standard_normal((n, n_sim))
        sse_full = residual_ss(X, Y)
        sse_red = residual_ss(X[:, ~drop], Y)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = ((sse_red - sse_full) / df1) / (sse_full / df2)
        pv = stats.f.sf(f, df1, df2)
        if not np.isfinite(pv).all():
            raise ValueError("partial F test produced a non-finite p-value")
        hits = int(np.sum(pv <= alpha))
        return PowerResult(hits / n_sim, _wilson(hits, n_sim), n_sim, alpha)

    from doe4all.glm import compare_glm, glm

    terms, intercept = parse_formula(formula)
    dropped_names = set(tests)
    kept = [":".join(t) for t in terms if ":".join(t) not in dropped_names]
    reduced = " + ".join(kept) if kept else "1"
    if not intercept or "Intercept" in dropped_names:
        reduced += " - 1"
    mean = np.exp(eta) if family == "poisson" else special.expit(eta)
    data = design.copy()
    response = "__y"
    while response in design:
        response += "_"
    hits = failed = 0
    for _ in range(n_sim):
        data[response] = (
            rng.poisson(mean) if family == "poisson" else rng.binomial(1, mean)
        )
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", "GLM did not converge", RuntimeWarning
                )
                full_fit = glm(data, response, formula, family=family)
                red_fit = glm(data, response, reduced, family=family)
            if not (full_fit.converged and red_fit.converged):
                failed += 1
                continue
            pval = float(compare_glm(red_fit, full_fit).loc["full", "p_value"])
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            failed += 1
            continue
        if not 0 <= pval <= 1:
            failed += 1
            continue
        hits += pval <= alpha
    if failed == n_sim:
        raise ValueError(f"all {n_sim} GLM comparisons failed; power is undefined")
    if failed:
        warnings.warn(
            f"{failed} of {n_sim} GLM comparisons failed and count as non-rejections",
            stacklevel=2,
        )
    return PowerResult(hits / n_sim, _wilson(hits, n_sim), n_sim, alpha, failed)
