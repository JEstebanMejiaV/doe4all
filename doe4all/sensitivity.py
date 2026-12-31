"""Joint power sensitivity."""

from __future__ import annotations

from itertools import product
from typing import Sequence

import numpy as np
import pandas as pd

from doe4all._validate import check_int, check_open_unit, check_positive
from doe4all.economics import PlanCosts, _nonnegative, _within_budget
from doe4all.simulation import _simulate_plan


def power_sensitivity(
    *,
    runs: Sequence[int],
    effects: Sequence[float],
    sigma: Sequence[float],
    loss_rates: Sequence[float] = (0,),
    batch_sd: Sequence[float] = (0,),
    unit_sd: float = 0,
    block_size: int | None = None,
    runs_per_unit: int = 1,
    alpha: float = 0.05,
    target_power: float = 0.8,
    costs: PlanCosts = PlanCosts(per_run=1),
    budget: float | None = None,
    n_sim: int = 1000,
    seed: int | None = None,
) -> pd.DataFrame:
    """Cross effect, independent SD, loss and batch SD with each balanced size.

    The null checks false positives and is excluded from robustness decisions.
    robust means the lower Wilson bound reaches target in every non-null cell.
    Each unit is a batch unless treatment is randomized within batch blocks.
    Costs assume one reading per run. The grid includes over-budget sizes.
    """
    check_int("n_sim", n_sim, 1)
    check_int("runs_per_unit", runs_per_unit, 1)
    check_open_unit("alpha", alpha)
    check_open_unit("target_power", target_power)
    _nonnegative("unit_sd", unit_sd)
    if budget is not None:
        _nonnegative("budget", budget)
    if block_size is not None and check_int("block_size", block_size, 2) % 2:
        raise ValueError("block_size must be even")
    axes = [
        list(dict.fromkeys(a)) for a in (runs, effects, sigma, loss_rates, batch_sd)
    ]
    if not all(axes):
        raise ValueError("all grid axes must be nonempty")
    rng = np.random.default_rng(seed)
    rows = []
    for size, e, s, l, b in product(*axes):
        n = check_int("runs", size, 4 * runs_per_unit)
        if n % ((block_size or 2) * runs_per_unit):
            raise ValueError("runs must allow complete balanced assignment")
        _nonnegative("effect", e)
        check_positive("sigma", s)
        if _nonnegative("loss_rate", l) >= 1:
            raise ValueError("loss_rate must be below 1")
        _nonnegative("batch_sd", b)
        units = n // runs_per_unit
        cost = costs._breakdown(n, units, 1)["total_cost"]
        sim = _simulate_plan(
            rng,
            units=units,
            block_size=block_size,
            runs_per_unit=runs_per_unit,
            effect=e,
            sigma=s,
            unit_sd=unit_sd,
            batch_sd=b,
            loss_rate=l,
            n_sim=n_sim,
            alpha=alpha,
        )
        rows.append(
            dict(
                runs=n,
                effect=e,
                sigma=s,
                loss_rate=l,
                batch_sd=b,
                total_cost=cost,
                within_budget=budget is None or _within_budget(cost, budget),
                **sim,
            )
        )
    frame = pd.DataFrame(rows)
    positive = frame[frame.effect > 0]
    grouped = positive.groupby("runs").rejection_rate
    for stat in ("min", "mean", "max"):
        frame[stat + "_power"] = frame.runs.map(grouped.agg(stat))
    robust = positive.mc_low.ge(target_power).groupby(positive.runs).all()
    frame["robust"] = frame.runs.isin(robust.index[robust])
    return frame


def sensitivity_drivers(grid: pd.DataFrame) -> pd.Series:
    """Range of equally weighted marginal mean powers in a complete non-null grid."""
    data = grid[grid.effect > 0]
    if data.empty or data.rejection_rate.isna().any():
        raise ValueError("need valid non-null simulations")
    ranges = {}
    for axis in ("runs", "effect", "sigma", "batch_sd", "loss_rate"):
        values = data.groupby(axis).rejection_rate.mean()
        ranges[axis] = values.max() - values.min()
    return pd.Series(ranges, name="power_range").sort_values(ascending=False)
