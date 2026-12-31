"""Planning validation and benchmarks."""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np
import pandas as pd

from doe4all._validate import check_int, check_open_unit
from doe4all.economics import PlanComparison, PlanCosts, compare_plans
from doe4all.simulation import _simulate_plan, _wilson


def validate_plans(
    comparison: PlanComparison,
    *,
    seed: int,
    n_sim: int = 10000,
    tolerance: float = 0.01,
    max_failure_rate: float = 0.01,
) -> pd.DataFrame:
    """Independently check affordable schedules against predeclared limits.

    Wilson bounds are per scenario. Null upper limit <= alpha + tolerance,
    non-null estimate >= target with lower limit >= target - tolerance,
    coverage lower limit >= 1 - alpha - tolerance. Complete baseline studies
    must also agree with exact power to within four Monte Carlo SEs.
    """
    check_int("seed", seed, 0)
    check_int("n_sim", n_sim, 1)
    check_open_unit("tolerance", tolerance)
    if not 0 <= max_failure_rate < 1:
        raise ValueError("max_failure_rate must be in [0,1)")
    a = comparison.assumptions
    if seed == a["seed"]:
        raise ValueError("use an independent validation seed")
    if comparison.feasible.empty:
        raise ValueError("no affordable plans to validate")
    alpha = a["alpha"]
    target = a["target_power"]
    effect = a["minimum_effect"]
    sigma = a["sigma"]
    rows = []
    scenarios = [
        ("null", 0.0, sigma, 0.0, 0.0),
        ("minimum_benefit", effect, sigma, 0.0, 0.0),
        ("greater_noise", effect, sigma * a["noise_multiplier"], 0.0, 0.0),
        ("losses", effect, sigma, a["loss_rate"], 0.0),
        ("between_batch", effect, sigma, 0.0, a["batch_sd"]),
    ]
    for plan in comparison.feasible.itertuples():
        for i, (name, delta, noise, loss, batch) in enumerate(scenarios):
            result = _simulate_plan(
                np.random.default_rng([seed, plan.runs, i]),
                units=plan.units,
                block_size=a["block_size"],
                runs_per_unit=a["runs_per_unit"],
                effect=delta,
                sigma=noise,
                unit_sd=a["unit_sd"],
                batch_sd=batch,
                loss_rate=loss,
                n_sim=n_sim,
                alpha=alpha,
            )
            valid = int(result["n_valid"])
            covered = result["coverage"]
            low, high = (
                _wilson(round(covered * valid), valid) if valid else (np.nan, np.nan)
            )
            rate = result["rejection_rate"]
            expected = (
                alpha if i == 0 else (plan.analytical_power if i == 1 else np.nan)
            )
            checks = {
                "failure_rate": result["n_failed"] / n_sim <= max_failure_rate
                and valid > 0,
                "coverage": low >= 1 - alpha - tolerance,
            }
            if i == 0:
                checks["type_I"] = result["mc_high"] <= alpha + tolerance
            else:
                checks["target"] = (
                    rate >= target and result["mc_low"] >= target - tolerance
                )
            if i <= 1:
                se = math.sqrt(max(0.0, expected * (1 - expected)) / n_sim)
                checks["analytical_agreement"] = abs(rate - expected) <= max(
                    4 * se, 1 / n_sim
                )
            rows.append(
                dict(
                    runs=plan.runs,
                    scenario=name,
                    seed=seed,
                    reference_rate=expected,
                    **result,
                    coverage_low=low,
                    coverage_high=high,
                    passed=all(checks.values()),
                    issues=", ".join(k for k, v in checks.items() if not v),
                )
            )
    return pd.DataFrame(rows)


def benchmark_planning(
    *, n_sim: int = 10000, repeats: int = 3, seed: int = 123
) -> pd.DataFrame:
    """Median runtime and throughput on three fixed, reproducible workloads."""
    check_int("repeats", repeats, 1)
    check_int("n_sim", n_sim, 1)
    rows = []
    for name, n, r, b in (
        ("parts", 34, 1, None),
        ("paired", 40, 1, 2),
        ("trays", 96, 3, 4),
    ):
        times = []
        for _ in range(repeats):
            start = perf_counter()
            comparison = compare_plans(
                [n],
                minimum_effect=1,
                sigma=1,
                budget=n,
                costs=PlanCosts(per_run=1),
                assignment_unit=name,
                runs_per_unit=r,
                block_size=b,
                unit_sd=0.5 if r > 1 else 0,
                seed=seed,
                n_sim=n_sim,
            )
            times.append(perf_counter() - start)
        seconds = float(np.median(times))
        sims = comparison.simulations
        rows.append(
            dict(
                case=name,
                runs=n,
                attempts=int(sims.n_sim.sum()),
                seconds=seconds,
                attempts_per_second=sims.n_sim.sum() / seconds,
                n_failed=sims.n_failed.sum(),
            )
        )
    return pd.DataFrame(rows)
