"""Measurement system optimization."""

from __future__ import annotations

import math
from itertools import product
from typing import Sequence

import pandas as pd
from scipy.optimize import brentq

from doe4all._validate import check_int, check_open_unit, check_positive
from doe4all.economics import PlanCosts, _nonnegative, _within_budget
from doe4all.msa import GaugeRRResult
from doe4all.power import power_ttest


def optimize_measurement(
    gauge: GaugeRRResult,
    *,
    runs: Sequence[int],
    readings: Sequence[int],
    operators: Sequence[int],
    minimum_effect: float,
    costs: PlanCosts,
    budget: float,
    operator_cost: float = 0,
    shared_operators: bool = True,
    instrument_cost: float = 0,
    instrument_sd_factor: float = 0.5,
    target_power: float = 0.8,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Enumerate parts, operators, repeats and instrument upgrades.

    Each operator reads a part r times. In a fully crossed schedule the same
    operators measure every part so their additive effects cancel in the
    contrast. Otherwise each part gets its own independent operator panel.
    operator_cost is charged per distinct operator. The price ceiling compares
    the option with the cheapest target-achieving current-gauge alternative.
    """
    check_positive("minimum_effect", minimum_effect)
    check_open_unit("target_power", target_power)
    check_open_unit("alpha", alpha)
    for name, v in (
        ("budget", budget),
        ("operator_cost", operator_cost),
        ("instrument_cost", instrument_cost),
    ):
        _nonnegative(name, v)
    if _nonnegative("instrument_sd_factor", instrument_sd_factor) >= 1:
        raise ValueError("instrument_sd_factor must be below one")
    var = gauge.components.variance
    part = _nonnegative("part", var["Part-to-Part"])
    rep = _nonnegative("repeatability", var["Repeatability"])
    op_name = gauge.anova.index[1]
    op = _nonnegative("operator", var[op_name])
    interaction = _nonnegative("interaction", max(0.0, var["Reproducibility"] - op))
    rows = []
    for n, r, m in product(runs, readings, operators):
        if check_int("runs", n, 4) % 2:
            raise ValueError("runs must be even")
        check_int("readings", r, 1)
        check_int("operators", m, 1)
        operator_var = 0.0 if shared_operators else op / m
        base = part + interaction / m + operator_var
        cost = costs._breakdown(n, n, m * r)["total_cost"] + operator_cost * m * (
            1 if shared_operators else n
        )

        def power(scale: float, repeats: int) -> float:
            v = base + rep * scale**2 / (m * repeats)
            return (
                power_ttest(minimum_effect / math.sqrt(v), n // 2, alpha) if v else 1.0
            )

        reduction = math.nan
        if power(1, r) >= target_power:
            reduction = 0.0
        elif power(0, r) >= target_power:
            reduction = 1 - brentq(lambda s: power(s, r) - target_power, 0, 1)
        for upgrade, factor in ((False, 1.0), (True, instrument_sd_factor)):
            repeat_var = rep * factor**2 / (m * r)
            if base + repeat_var <= 0:
                raise ValueError("zero total variation prevents a t test")
            total = cost + instrument_cost * upgrade
            p = power(factor, r)
            rows.append(
                dict(
                    runs=n,
                    operators=m,
                    shared_operators=shared_operators,
                    readings_per_operator=r,
                    upgrade=upgrade,
                    part_variance=part,
                    operator_variance=operator_var,
                    interaction_variance=interaction / m,
                    repeatability_variance=repeat_var,
                    standard_error=2 * math.sqrt((base + repeat_var) / n),
                    analytical_power=p,
                    next_reading_gain=power(factor, r + 1) - p,
                    next_reading_cost=n * m * costs.per_reading,
                    required_sd_reduction=reduction,
                    total_cost=total,
                    within_budget=_within_budget(total, budget),
                    meets_target=p >= target_power,
                )
            )
    if not rows:
        raise ValueError("supply at least one choice per axis")
    table = pd.DataFrame(rows)
    current = table.loc[(~table.upgrade) & table.meets_target, "total_cost"].min()
    eligible = table.upgrade & table.meets_target
    table["max_upgrade_price"] = (current - table.total_cost + instrument_cost).where(
        eligible
    )
    table["recommended"] = False
    choices = table[table.within_budget & table.meets_target]
    if not choices.empty:
        best = choices.sort_values(
            ["total_cost", "analytical_power"], ascending=[True, False]
        ).index[0]
        table.loc[best, "recommended"] = True
    return table
