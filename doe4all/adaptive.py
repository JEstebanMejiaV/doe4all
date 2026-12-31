"""Adaptive power simulation."""

from __future__ import annotations

import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats
from scipy.special import expit, logit

from doe4all._validate import check_int, check_open_unit, check_positive
from doe4all.economics import _nonnegative
from doe4all.simulation import _wilson


@dataclass(frozen=True)
class StudyOutcome:
    """A closeout test, its estimate and interval, and the generating effect."""

    p_value: float
    estimate: float
    interval: tuple[float, float]
    truth: float


@dataclass(frozen=True)
class SimulationCheck:
    """Rejection over all attempts and bias and coverage among successful fits."""

    rejection_rate: float
    ci: tuple[float, float]
    wilson: tuple[float, float]
    mc_se: float
    n_sim: int
    n_failed: int
    failures: dict[str, int]
    bias: float
    coverage: float
    precision_met: bool


def simulate_studies(
    simulate: Callable[[np.random.Generator], StudyOutcome],
    *,
    alpha: float = 0.05,
    half_width: float = 0.02,
    batch_size: int = 500,
    max_sim: int = 10000,
    workers: int = 1,
    seed: int | None = None,
) -> SimulationCheck:
    """Stop on simultaneous 95% Clopper-Pearson half-width over planned looks.

    The ordinary Wilson interval is descriptive at adaptive stopping. Independent
    streams per trial preserve order across worker counts. Report numerical
    and validation failures as non-rejections. Unexpected exceptions propagate.
    """
    check_open_unit("alpha", alpha)
    check_open_unit("half_width", half_width)
    for name, v in (
        ("batch_size", batch_size),
        ("max_sim", max_sim),
        ("workers", workers),
    ):
        check_int(name, v, 1)
    level = 1 - 0.05 / math.ceil(max_sim / batch_size)
    root = np.random.SeedSequence(seed)
    failures: Counter[str] = Counter()
    n = hits = covered = 0
    bias = 0.0

    def run(child):
        try:
            r = simulate(np.random.default_rng(child))
            lo, hi = r.interval
            if not (
                0 <= r.p_value <= 1
                and lo <= hi
                and np.isfinite([r.truth, r.estimate, lo, hi]).all()
            ):
                return "invalid closeout result"
            return r
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            return f"{type(exc).__name__} {exc}"

    met = False
    interval = (math.nan, math.nan)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while n < max_sim:
            children = root.spawn(min(batch_size, max_sim - n))
            outcomes = map(run, children) if workers == 1 else pool.map(run, children)
            for result in outcomes:
                n += 1
                if isinstance(result, str):
                    failures[result] += 1
                    continue
                hits += int(result.p_value <= alpha)
                covered += int(result.interval[0] <= result.truth <= result.interval[1])
                bias += result.estimate - result.truth
            valid = n - sum(failures.values())
            if valid:
                bounds = stats.binomtest(hits, n).proportion_ci(confidence_level=level)
                interval = (float(bounds.low), float(bounds.high))
                if (interval[1] - interval[0]) / 2 <= half_width:
                    met = True
                    break
    failed = sum(failures.values())
    rate = hits / n if n > failed else math.nan
    return SimulationCheck(
        rate,
        interval,
        _wilson(hits, n) if n > failed else interval,
        math.sqrt(rate * (1 - rate) / n),
        n,
        failed,
        dict(failures),
        bias / (n - failed) if n > failed else math.nan,
        covered / (n - failed) if n > failed else math.nan,
        met,
    )


def simulate_trial(
    rng: np.random.Generator,
    *,
    runs: int,
    effect: float,
    sigma: float = 1,
    treated_sd_ratio: float = 1,
    distribution: str = "normal",
    readings: int = 1,
    unit_sd: float = 0,
    drift: float = 0,
    outlier_rate: float = 0,
    loss_rates: tuple[float, float] = (0, 0),
    loss_slope: float = 0,
    alpha: float = 0.05,
) -> StudyOutcome:
    """One randomized two-arm trial with Welch closeout on independent unit means.

    Drift is the total time trend. A shared Gaussian unit intercept induces
    correlation. Standardized t(5) or centered exponential errors are optional.
    Outliers add a signed ten-SD shift. Loss log odds increase by loss_slope
    per sigma of observed response, starting at the arm rate at response zero.
    """
    if check_int("runs", runs, 4) % 2:
        raise ValueError("runs must be even")
    check_positive("sigma", sigma)
    check_positive("treated_sd_ratio", treated_sd_ratio)
    check_int("readings", readings, 1)
    check_open_unit("alpha", alpha)
    _nonnegative("unit_sd", unit_sd)
    if len(loss_rates) != 2 or not all(
        0 <= v <= 1 for v in (*loss_rates, outlier_rate)
    ):
        raise ValueError("rates must lie in [0,1]")
    arm = rng.permutation(np.arange(runs) % 2)
    shape = (runs, readings)
    if distribution == "normal":
        errors = rng.normal(size=shape)
    elif distribution == "t":
        errors = rng.standard_t(5, shape) * math.sqrt(3 / 5)
    elif distribution == "exponential":
        errors = rng.exponential(size=shape) - 1
    else:
        raise ValueError("unknown error distribution")
    errors += (rng.random(shape) < outlier_rate) * rng.choice([-10, 10], shape)
    y = arm * effect + rng.normal(0, unit_sd, runs) + np.linspace(0, drift, runs)
    y += errors.mean(axis=1) * sigma * np.where(arm, treated_sd_ratio, 1.0)
    prob = expit(logit(np.asarray(loss_rates)[arm]) + loss_slope * y / sigma)
    keep = rng.random(runs) >= prob
    a, b = (y[(arm == i) & keep] for i in (1, 0))
    if min(len(a), len(b)) < 2:
        raise ValueError("too few retained units")
    test = stats.ttest_ind(a, b, equal_var=False)
    ci = test.confidence_interval(confidence_level=1 - alpha)
    return StudyOutcome(
        float(test.pvalue),
        float(a.mean() - b.mean()),
        (float(ci.low), float(ci.high)),
        effect,
    )
