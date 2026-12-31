"""Predictive assurance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from doe4all._validate import check_int, check_open_unit, check_positive
from doe4all.simulation import _wilson


@dataclass(frozen=True)
class AssuranceResult:
    """Predictive success, Monte Carlo error and variation in conditional power."""

    assurance: float
    mc_se: float
    ci: tuple[float, float]
    mean_power: float
    probability_meeting_target: float
    power_quantiles: tuple[float, float, float]
    n_sim: int
    target_power: float
    alpha: float
    runs: int
    seed: int | None


def _draw(
    spec: float | tuple[str, float, float],
    rng: np.random.Generator,
    n: int,
    positive: bool,
) -> np.ndarray:
    if isinstance(spec, tuple):
        name, a, b = spec
        if not np.isfinite([a, b]).all():
            raise ValueError("distribution parameters must be finite")
        if name == "uniform" and a < b and (not positive or a > 0):
            values = rng.uniform(a, b, n)
        elif name == "normal" and not positive:
            values = rng.normal(a, check_positive("sd", b), n)
        elif name == "lognormal":
            values = rng.lognormal(a, check_positive("log sd", b), n)
        else:
            raise ValueError(
                "use normal for effects or positive uniform/lognormal for SD"
            )
    else:
        values = np.full(n, spec, dtype=float)
    if not np.isfinite(values).all() or (positive and np.any(values <= 0)):
        raise ValueError("draws must be finite and sigma must be positive")
    return values


def assurance(
    *,
    runs: int,
    effect_distribution: float | tuple[str, float, float],
    sigma_distribution: float | tuple[str, float, float],
    target_power: float = 0.8,
    alpha: float = 0.05,
    n_sim: int = 10000,
    seed: int | None = None,
) -> AssuranceResult:
    """Estimate predictive probability of a significant positive difference.

    Draw independent true effects and SDs. For each, simulate a noncentral t
    statistic for two equal groups and compute conditional two-sided power.
    Normal parameters are mean and SD, uniform bounds are low and high,
    lognormal parameters are the mean and SD on the natural log scale.
    """
    if check_int("runs", runs, 4) % 2:
        raise ValueError("runs must be even")
    check_int("n_sim", n_sim, 1)
    check_open_unit("alpha", alpha)
    check_open_unit("target_power", target_power)
    rng = np.random.default_rng(seed)
    delta = _draw(effect_distribution, rng, n_sim, False)
    sigma = _draw(sigma_distribution, rng, n_sim, True)
    df = runs - 2
    critical = stats.t.isf(alpha / 2, df)
    nc = delta / sigma * np.sqrt(runs) / 2
    if not np.isfinite(nc).all():
        raise ValueError("nonfinite standardized effect")
    upper = stats.nct.sf(critical, df, nc)
    power = upper + stats.nct.cdf(-critical, df, nc)
    if not np.isfinite(power).all():
        raise ValueError("nonfinite conditional power")
    statistic = (nc + rng.standard_normal(n_sim)) / np.sqrt(
        rng.chisquare(df, n_sim) / df
    )
    hits = int(np.sum(statistic > critical))
    rate = hits / n_sim
    low, mid, high = np.quantile(power, [0.05, 0.5, 0.95])
    return AssuranceResult(
        rate,
        float(np.sqrt(rate * (1 - rate) / n_sim)),
        _wilson(hits, n_sim),
        float(power.mean()),
        float(np.mean(power >= target_power)),
        (float(low), float(mid), float(high)),
        n_sim,
        target_power,
        alpha,
        runs,
        seed,
    )
