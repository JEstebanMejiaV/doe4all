"""Budget optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import pandas as pd
from scipy.optimize import brentq

from doe4all._validate import check_int, check_open_unit, check_positive
from doe4all.economics import PlanCosts, _nonnegative, _within_budget
from doe4all.power import _t_power, power_ttest, sample_size_ttest


def minimum_detectable_effect(
    runs: int, sigma: float, target_power: float = 0.8, alpha: float = 0.05
) -> float:
    """Smallest positive difference at the target power for two equal normal groups."""
    n = check_int("runs", runs, 4)
    if n % 2:
        raise ValueError("runs must be even")
    sigma = check_positive("sigma", sigma)
    check_open_unit("target_power", target_power)
    check_open_unit("alpha", alpha)
    if target_power <= alpha:
        raise ValueError("target_power must exceed alpha")

    def gap(nc: float) -> float:
        return _t_power(nc, n - 2, alpha) - target_power

    upper = 4.0
    while gap(upper) < 0:
        upper *= 2
    return float(2 * sigma * brentq(gap, 0, upper) / math.sqrt(n))


@dataclass(frozen=True, eq=False)
class BudgetOptimization:
    """Best affordable and cheapest target options, one row per reading count.

    A missing best_affordable means that even four independent parts exceed
    the cap. cheapest_target is returned even if more funding is required.
    """

    options: pd.DataFrame
    best_affordable: pd.Series | None
    cheapest_target: pd.Series
    additional_budget: float


def optimize_budget(
    *,
    budget: float,
    minimum_effect: float,
    sigma: float,
    costs: PlanCosts,
    target_power: float = 0.8,
    alpha: float = 0.05,
    reading_sd: float = 0,
    readings: Sequence[int] = (1,),
    max_runs: int | None = None,
) -> BudgetOptimization:
    """Optimize independent parts and readings per part for two equal groups.

    sigma is between-part SD. Independent reading error adds reading_sd²/r.
    Each part is a process replicate. max_runs caps production in the affordable
    search only and is required if marginal costs vanish.
    """
    budget = _nonnegative("budget", budget)
    sigma = check_positive("sigma", sigma)
    minimum_effect = check_positive("minimum_effect", minimum_effect)
    reading_sd = _nonnegative("reading_sd", reading_sd)
    check_open_unit("alpha", alpha)
    check_open_unit("target_power", target_power)
    if target_power <= alpha:
        raise ValueError("target_power must exceed alpha")
    if max_runs is not None:
        max_runs = check_int("max_runs", max_runs, 4)
    rows = []
    for r in dict.fromkeys(check_int("readings", x, 1) for x in readings):
        sd = math.hypot(sigma, reading_sd / math.sqrt(r))
        d = minimum_effect / sd
        required = 2 * sample_size_ttest(d, alpha, target_power)
        marginal = (
            costs.per_run
            + r * costs.per_reading
            + costs.per_change
            + costs.per_hour * costs.hours_per_run
        )
        if marginal == 0:
            if max_runs is None:
                raise ValueError("set max_runs for zero marginal cost")
            n = max_runs
        else:
            fixed = costs.preparation + costs.confirmation - costs.per_change
            n = max(0, math.floor((budget - fixed) / marginal))
            if _within_budget(costs._breakdown(n + 1, n + 1, r)["total_cost"], budget):
                n += 1
            if max_runs is not None:
                n = min(n, max_runs)
        n -= n % 2
        cost = costs._breakdown(n, n, r)["total_cost"] if n >= 4 else math.inf
        row = {
            "readings": r,
            "sigma": sd,
            "required_runs": required,
            "required_cost": costs._breakdown(required, required, r)["total_cost"],
            "runs": 0,
            "total_cost": math.nan,
            "power": math.nan,
            "mde": math.nan,
            "max_sigma": math.nan,
            "sd_reduction": math.nan,
        }
        if n >= 4 and _within_budget(cost, budget):
            mde = minimum_detectable_effect(n, sd, target_power, alpha)
            limit = sd * minimum_effect / mde
            row.update(
                runs=n,
                total_cost=cost,
                power=power_ttest(d, n // 2, alpha),
                mde=mde,
                max_sigma=limit,
                sd_reduction=max(0.0, sd - limit),
            )
        rows.append(row)
    if not rows:
        raise ValueError("readings must contain at least one count")
    table = pd.DataFrame(rows)
    affordable = table[table.runs > 0].sort_values(
        ["power", "total_cost"], ascending=[False, True]
    )
    cheapest = table.sort_values(["required_cost", "required_runs"]).iloc[0]
    extra = (
        0.0
        if _within_budget(cheapest.required_cost, budget)
        else cheapest.required_cost - budget
    )
    return BudgetOptimization(
        table, None if affordable.empty else affordable.iloc[0], cheapest, float(extra)
    )
