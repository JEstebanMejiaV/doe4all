"""Power by simulation, for designs and tests without a closed formula."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from doe4all._formula import build_model_matrix, parse_formula
from doe4all._validate import (
    check_dataframe,
    check_int,
    check_open_unit,
    check_positive,
)


@dataclass(frozen=True)
class PowerResult:
    """Simulated power with a Wilson confidence interval for the rejection rate."""

    power: float
    ci: tuple[float, float]
    n_sim: int
    alpha: float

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


def simulate_power(
    simulate: Callable[[np.random.Generator], float],
    n_sim: int = 1000,
    alpha: float = 0.05,
    seed: int | None = None,
) -> PowerResult:
    """Estimate power as the share of simulated studies with p-value <= ``alpha``.

    ``simulate`` receives a ``numpy`` random generator, generates one data set,
    analyzes it, and returns the p-value of the test of interest.
    """
    check_int("n_sim", n_sim, 1)
    check_open_unit("alpha", alpha)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_sim):
        p = float(simulate(rng))
        if np.isnan(p):
            raise ValueError("simulate returned NaN")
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
    (logit link), the last two tested by a likelihood-ratio test. A GLM fit
    that fails to converge counts as a non-rejection.
    """
    check_dataframe("design", design)
    check_int("n_sim", n_sim, 1)
    check_open_unit("alpha", alpha)
    check_positive("sigma", sigma)
    if family not in ("gaussian", "poisson", "binomial"):
        raise ValueError("family must be 'gaussian', 'poisson' or 'binomial'")
    tests = [test] if isinstance(test, str) else list(test)
    X_df, owner = build_model_matrix(design, formula)
    missing = [c for c in X_df.columns if c not in coefficients]
    if missing:
        raise ValueError(f"missing coefficients for: {missing}")
    beta = np.array([coefficients[c] for c in X_df.columns], float)
    drop = _columns_of(owner, tests)
    X = X_df.to_numpy(float)
    n, p = X.shape
    q = int(drop.sum())
    eta = X @ beta
    rng = np.random.default_rng(seed)

    if family == "gaussian":
        if n - p <= 0:
            raise ValueError("design has no residual degrees of freedom for this model")

        def hat(M):
            Q, _ = np.linalg.qr(M)
            return Q @ Q.T

        Y = eta[:, None] + sigma * rng.standard_normal((n, n_sim))
        r_full = Y - hat(X) @ Y
        r_red = Y - hat(X[:, ~drop]) @ Y if (~drop).any() else Y
        rank_full = int(np.linalg.matrix_rank(X))
        rank_red = int(np.linalg.matrix_rank(X[:, ~drop])) if (~drop).any() else 0
        df1, df2 = rank_full - rank_red, n - rank_full
        sse_full, sse_red = (r_full**2).sum(axis=0), (r_red**2).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = ((sse_red - sse_full) / df1) / (sse_full / df2)
        pv = stats.f.sf(f, df1, df2)
        hits = int(np.sum(pv <= alpha))
        return PowerResult(hits / n_sim, _wilson(hits, n_sim), n_sim, alpha)

    from doe4all.glm import compare_glm, glm

    terms, intercept = parse_formula(formula)
    dropped_names = set(tests)
    kept = [":".join(t) for t in terms if ":".join(t) not in dropped_names]
    reduced = " + ".join(kept) if kept else "1"
    if not intercept:
        reduced += " - 1"
    mean = np.exp(eta) if family == "poisson" else 1.0 / (1.0 + np.exp(-eta))
    data = design.copy()
    hits = 0
    for _ in range(n_sim):
        data["__y"] = (
            rng.poisson(mean) if family == "poisson" else rng.binomial(1, mean)
        )
        data["__y"] = data["__y"].astype(float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                full_fit = glm(data, "__y", formula, family=family)
                red_fit = glm(data, "__y", reduced, family=family)
            pval = float(compare_glm(red_fit, full_fit).loc["full", "p_value"])
        except (ValueError, np.linalg.LinAlgError):
            pval = 1.0
        hits += pval <= alpha
    return PowerResult(hits / n_sim, _wilson(hits, n_sim), n_sim, alpha)
