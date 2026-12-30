"""Linear mixed models with random intercepts, fitted by REML.

Intended for designs such as split-plots, repeated measures and random blocks.
The covariance matrix is dense, so the implementation suits up to a few
thousand rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

from doe4all import _linmodel
from doe4all._formula import build_model_matrix
from doe4all._validate import check_dataframe, require_columns


@dataclass(frozen=True, eq=False)
class MixedResult:
    """Fitted random-intercept model.

    ``fixed_effects`` has estimate, std_error, z and p_value (normal approximation).
    ``variance_components`` holds one variance per random factor plus ``Residual``.
    ``reml_deviance`` is -2 times the restricted log-likelihood, up to a constant.
    """

    fixed_effects: pd.DataFrame
    variance_components: pd.Series
    reml_deviance: float
    n_obs: int
    n_groups: dict[str, int]

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.mixed_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def mixed_model(
    data: pd.DataFrame, response: str, fixed: str, random: Sequence[str]
) -> MixedResult:
    """Fit ``response ~ fixed`` with an independent random intercept per column in ``random``."""
    check_dataframe("data", data)
    random = [random] if isinstance(random, str) else list(random)
    if not random:
        raise ValueError("random must name at least one grouping column")
    require_columns(data, [response, *random])
    df = data.dropna(subset=[response, *random]).reset_index(drop=True)
    X_df, _ = build_model_matrix(df, fixed)
    X = X_df.to_numpy(float)
    y = df[response].to_numpy(float)
    n, p = X.shape
    if n <= p:
        raise ValueError("not enough observations for the fixed effects")
    rank, dropped = _linmodel.rank_info(X)
    if rank < p:
        raise ValueError(
            f"fixed-effects matrix is rank deficient; aliased terms: "
            f"{[X_df.columns[i] for i in dropped]}"
        )
    zz = []
    n_groups = {}
    for g in random:
        codes, uniq = pd.factorize(df[g])
        n_groups[g] = len(uniq)
        if len(uniq) < 2:
            raise ValueError(f"random factor {g!r} needs at least 2 levels")
        Z = np.zeros((n, len(uniq)))
        Z[np.arange(n), codes] = 1.0
        zz.append(Z @ Z.T)

    def pieces(log_theta: np.ndarray):
        V = np.eye(n)
        for t, m in zip(np.exp(log_theta), zz):
            V = V + t * m
        L = linalg.cho_factor(V, lower=True)
        logdet_v = 2.0 * np.log(np.diag(L[0])).sum()
        vix = linalg.cho_solve(L, X)
        xtvix = X.T @ vix
        vy = linalg.cho_solve(L, y)
        beta = np.linalg.solve(xtvix, X.T @ vy)
        r = y - X @ beta
        q = float(r @ linalg.cho_solve(L, r))
        return logdet_v, xtvix, beta, q

    def crit(log_theta: np.ndarray) -> float:
        logdet_v, xtvix, _, q = pieces(log_theta)
        s2 = max(q / (n - p), 1e-300)
        return (n - p) * np.log(s2) + logdet_v + np.linalg.slogdet(xtvix)[1]

    bounds = [(-12.0, 8.0)] * len(zz)
    best = None
    for start in (0.0, -3.0):
        res = optimize.minimize(
            crit,
            np.full(len(zz), start),
            bounds=bounds,
            method="L-BFGS-B",
            options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 500},
        )
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None  # the loop above runs at least once
    log_theta = best.x.copy()
    best_fun = float(best.fun)
    # The likelihood is often flat near a zero variance, so the optimizer can stop
    # just short of the boundary. Move a component to the boundary when that does
    # not make the criterion worse.
    for i in range(len(zz)):
        if log_theta[i] > bounds[i][0] and np.exp(log_theta[i]) < 1e-2:
            trial = log_theta.copy()
            trial[i] = bounds[i][0]
            val = crit(trial)
            if val <= best_fun + 1e-6:
                log_theta, best_fun = trial, min(val, best_fun)
    logdet_v, xtvix, beta, q = pieces(log_theta)
    sigma2 = q / (n - p)
    cov = sigma2 * np.linalg.inv(xtvix)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    fixed_tab = pd.DataFrame(
        {
            "estimate": beta,
            "std_error": se,
            "z": z,
            "p_value": 2 * stats.norm.sf(np.abs(z)),
        },
        index=X_df.columns,
    )
    theta = np.exp(log_theta)
    theta[log_theta <= bounds[0][0] + 1e-6] = 0.0
    comps = pd.Series(
        [*(theta * sigma2), sigma2], index=[*random, "Residual"], dtype=float
    )
    return MixedResult(fixed_tab, comps, best_fun, n, n_groups)
