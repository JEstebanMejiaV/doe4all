"""Power for designed experiments."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import linalg, stats

from doe4all._formula import build_model_matrix
from doe4all._validate import check_int, check_open_unit, check_positive
from doe4all.power import _ncf_sf, power_anova
from doe4all.simulation import _columns_of, _wilson, power_design


def design_power(
    design: pd.DataFrame,
    formula: str,
    coefficients: Mapping[str, float],
    test: str | Sequence[str],
    *,
    sigma: float = 1,
    alpha: float = 0.05,
    random_sd: Mapping[str, float] | None = None,
    family: str = "gaussian",
    n_sim: int = 0,
    seed: int | None = None,
) -> pd.Series:
    """Power for partial tests on a fixed schedule, conditional on its allocation.

    Gaussian designs use the noncentral partial F and optional simulated GLS F
    with known ratios of random-intercept SDs to residual SD. Use unique grouping
    IDs for whole plots. Binary and count designs use the existing GLM simulator.
    Supply coefficients on the model matrix scale, including the intercept.
    """
    check_open_unit("alpha", alpha)
    check_positive("sigma", sigma)
    check_int("n_sim", n_sim, 0)
    if family != "gaussian":
        if random_sd or not n_sim:
            raise ValueError("GLM designs require n_sim and independent observations")
        sim = power_design(
            design,
            formula,
            coefficients,
            test,
            family=family,
            n_sim=n_sim,
            alpha=alpha,
            seed=seed,
        )
        return pd.Series(
            dict(
                analytical_power=np.nan,
                simulated_power=sim.power,
                n_sim=n_sim,
                n_failed=sim.n_failed,
                mc_low=sim.ci[0],
                mc_high=sim.ci[1],
            )
        )
    frame, owners = build_model_matrix(design, formula)
    if set(coefficients) != set(frame.columns):
        raise ValueError(f"coefficients must match {list(frame.columns)}")
    beta = np.array([coefficients[c] for c in frame.columns], float)
    x = frame.to_numpy(float)
    n, p = x.shape
    if not np.isfinite(x).all() or not np.isfinite(beta).all():
        raise ValueError("design and coefficients must be finite")
    if n <= p or np.linalg.matrix_rank(x) != p:
        raise ValueError("aliased design or no residual degrees of freedom")
    drop = _columns_of(owners, [test] if isinstance(test, str) else test)
    if not drop.any():
        raise ValueError("specify a test term")
    if random_sd:
        v = np.eye(n)
        for name, sd in random_sd.items():
            check_positive(name, sd)
            ids, labels = pd.factorize(design[name])
            if min(ids) < 0 or len(labels) < 2:
                raise ValueError("group IDs need at least two complete levels")
            v += (sd / sigma) ** 2 * np.equal.outer(ids, ids)
        x = linalg.solve_triangular(np.linalg.cholesky(v), x, lower=True)
    # QR with nuisance columns first isolates the tested subspace.
    q = int(drop.sum())
    df = n - p
    basis = np.linalg.qr(np.column_stack((x[:, ~drop], x[:, drop])))[0]
    signal = basis[:, -q:].T @ (x[:, drop] @ beta[drop]) / sigma
    nc = float(signal @ signal)
    critical = stats.f.isf(alpha, q, df)
    power = _ncf_sf(critical, q, df, nc) if nc else alpha
    row = dict(
        df_test=q,
        df_resid=df,
        noncentrality=nc,
        analytical_power=power,
        n_sim=n_sim,
        n_failed=0,
    )
    if n_sim:
        rng = np.random.default_rng(seed)
        hits = 0
        chunk = max(1, 200000 // n)
        for start in range(0, n_sim, chunk):
            # Standard Gaussian noise after whitening the unit covariance.
            y = (x @ beta / sigma)[:, None] + rng.standard_normal(
                (n, min(chunk, n_sim - start))
            )
            proj = basis.T @ y
            residual = y - basis @ proj
            statistic = (
                (proj[-q:] ** 2).sum(axis=0) / q / ((residual**2).sum(axis=0) / df)
            )
            if not np.isfinite(statistic).all():
                raise ValueError("nonfinite GLS test statistic")
            hits += int((statistic >= critical).sum())
        low, high = _wilson(hits, n_sim)
        row.update(simulated_power=hits / n_sim, mc_low=low, mc_high=high)
    return pd.Series(row)


def anova_power(
    means: Sequence[float],
    n: int,
    *,
    sigma: float = 1,
    alpha: float = 0.05,
    n_sim: int = 0,
    seed: int | None = None,
) -> pd.Series:
    """Balanced one-way global F power from group means and replicates per group."""
    check_int("n", n, 2)
    check_positive("sigma", sigma)
    mu = np.asarray(means, float)
    if mu.ndim != 1 or len(mu) < 2 or not np.isfinite(mu).all():
        raise ValueError("supply at least two finite means")
    k = len(mu)
    # Cell means coding avoids dependence on string sorting of factor names.
    names = [f"g{i}" for i in range(k)]
    design = pd.DataFrame(np.repeat(np.eye(k), n, axis=0), columns=names)
    design = design.drop(columns="g0")
    coefs = {"Intercept": mu[0], **dict(zip(names[1:], mu[1:] - mu[0]))}
    row = design_power(
        design,
        " + ".join(names[1:]),
        coefs,
        names[1:],
        sigma=sigma,
        alpha=alpha,
        n_sim=n_sim,
        seed=seed,
    )
    if np.std(mu) > 0:
        row["analytical_power"] = power_anova(float(np.std(mu) / sigma), k, n, alpha)
    return row
