"""Budget, precision and sensitivity for balanced two-arm experiments."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Any, Sequence

import numpy as np
import pandas as pd

from doe4all._format import format_table, section
from doe4all._validate import check_int, check_open_unit, check_positive
from doe4all.msa import GaugeRRResult
from doe4all.power import (
    _min_n,
    _SampleSizeLimit,
    _t_power,
    power_ttest,
    sample_size_ttest,
)
from doe4all.simulation import _simulate_plan


def _nonnegative(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


def _within_budget(total: float, budget: float) -> bool:
    return total <= budget or math.isclose(total, budget, rel_tol=1e-14)


@dataclass(frozen=True)
class PlanCosts:
    """Cost rates in one currency, with a fixed confirmation reserve.

    Runs within one assignment unit are contiguous. Reserve one configuration
    change at each boundary between units, covering any randomized order.
    Equipment time is charged for each planned run, including subsequent losses.
    """

    preparation: float = 0
    per_run: float = 0
    per_change: float = 0
    per_reading: float = 0
    confirmation: float = 0
    hours_per_run: float = 0
    per_hour: float = 0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            _nonnegative(name, value)

    def _breakdown(self, runs: int, units: int, readings: int) -> dict[str, float]:
        hours = runs * self.hours_per_run
        costs = {
            "preparation_cost": self.preparation,
            "run_cost": runs * self.per_run,
            "change_cost": (units - 1) * self.per_change,
            "measurement_cost": runs * readings * self.per_reading,
            "confirmation_cost": self.confirmation,
            "equipment_cost": hours * self.per_hour,
        }
        return {
            **costs,
            "equipment_hours": hours,
            "total_cost": math.fsum(costs.values()),
        }


@dataclass(frozen=True)
class UnitBenefit:
    """Incremental margin per sold unit at the minimum benefit, volume per period and periods."""

    margin_per_unit: float
    volume: float
    horizon: float

    def __post_init__(self) -> None:
        _nonnegative("margin_per_unit", self.margin_per_unit)
        check_positive("volume", self.volume)
        check_positive("horizon", self.horizon)

    def _returns(
        self, cost: float, effect: float, positive_rate: float
    ) -> dict[str, float]:
        margin = self.margin_per_unit if effect else 0.0
        gross = margin * self.volume * self.horizon
        return {
            "margin_per_unit": margin,
            "gross_benefit": gross,
            "net_benefit": gross - cost,
            "break_even_units": (
                cost / margin if margin else (math.inf if cost else 0.0)
            ),
            "expected_net_benefit": positive_rate * gross - cost,
        }


@dataclass(frozen=True, eq=False)
class PlanComparison:
    """Analytical plans, simulations for affordable plans and full planning assumptions.

    Required resources refer to the minimum effect with no losses or added
    noise. Extra runs are relative to the largest affordable candidate.
    Extra currency is relative to the supplied budget.
    """

    plans: pd.DataFrame
    simulations: pd.DataFrame
    assumptions: dict[str, Any]
    required_runs: int | None
    required_cost: float | None

    @property
    def feasible(self) -> pd.DataFrame:
        """Return only the alternatives within budget, including underpowered ones."""
        return self.plans.loc[self.plans["within_budget"]].copy()

    @property
    def additional_runs(self) -> int | None:
        """Additional runs needed from the largest affordable candidate."""
        if self.required_runs is None:
            return None
        best = 0 if self.feasible.empty else int(self.feasible["runs"].max())
        return max(0, self.required_runs - best)

    @property
    def additional_budget(self) -> float | None:
        """Increase in the budget limit needed for the analytical target."""
        if self.required_cost is None:
            return None
        budget = self.assumptions["budget"]
        return (
            0.0
            if _within_budget(self.required_cost, budget)
            else self.required_cost - budget
        )

    def summary(self, digits: int = 4) -> str:
        """Show the analytical decision and the separate simulation checks."""
        a = self.assumptions
        feasible = self.feasible
        target = a["target_power"]
        if feasible.empty:
            decision = "No candidate fits the budget."
        elif not feasible["meets_target"].any():
            best = feasible["analytical_power"].max()
            decision = (
                f"Best affordable power is {best:.2%}, below the {target:.2%} target."
            )
        else:
            runs = feasible.loc[feasible["meets_target"], "runs"].min()
            decision = f"The smallest affordable candidate reaching {target:.2%} has {runs} runs."
        if self.required_runs is None:
            decision += " Required size exceeds the analytical search limit."
        elif self.required_cost is not None:
            decision += (
                f" Without losses, the target needs {self.required_runs} runs"
                f" costing {self.required_cost:g} (extra runs {self.additional_runs},"
                f" extra budget {self.additional_budget:g})."
            )
        cols = [
            "runs",
            "units",
            "total_cost",
            "within_budget",
            "standard_error",
            "analytical_power",
        ]
        checks = ""
        if not self.simulations.empty:
            sim_cols = [
                "runs",
                "scenario",
                "rejection_rate",
                "mc_low",
                "mc_high",
                "n_failed",
                "n_sim",
            ]
            if "net_benefit" in self.simulations:
                sim_cols += ["net_benefit", "break_even_units", "expected_net_benefit"]
            checks = section(
                "Simulation (95% Wilson limits)",
                format_table(self.simulations[sim_cols], digits, False),
            )
        return section(
            "Analytical planning",
            f"Assignment unit {a['assignment_unit']}, effect {a['minimum_effect']:g}, "
            f"sigma {a['sigma']:g}, alpha {a['alpha']:g}, budget {a['budget']:g}\n"
            f"{a['test']}, runs per unit {a['runs_per_unit']}, unit SD {a['unit_sd']:g}, "
            f"block size {a['block_size'] or 'unblocked'}",
            format_table(self.plans[cols], digits, False),
            decision,
            checks,
        )

    def __str__(self) -> str:
        return self.summary()


def compare_plans(
    runs: Sequence[int],
    *,
    minimum_effect: float,
    sigma: float,
    assignment_unit: str,
    costs: PlanCosts,
    budget: float,
    alpha: float = 0.05,
    target_power: float = 0.8,
    runs_per_unit: int = 1,
    unit_sd: float = 0.0,
    block_size: int | None = None,
    readings_per_run: int = 1,
    benefit: UnitBenefit | None = None,
    noise_multiplier: float = 1.5,
    loss_rate: float = 0.1,
    batch_sd: float | None = None,
    n_sim: int = 1000,
    seed: int | None = None,
) -> PlanComparison:
    """Compare total run counts for a two-sided treatment vs control test.

    Specify a positive difference in response units and the independent SD of
    one run result (after averaging readings). The SD of a random intercept
    shared by runs of one assignment unit is unit_sd. Repeated readings affect
    cost only here. Use compare_measurement_options to derive SDs from R&R.

    Randomize equal groups globally or within each complete block of block_size
    assignment units. Analyze unit means by OLS with a treatment indicator and
    a separate intercept per block. The baseline sizing uses a noncentral t.
    Simulate affordable candidates under the null, the minimum improvement,
    increased independent SD, independent unit losses and added batch variation.
    A batch is one block when blocked, otherwise one assignment unit. Its
    sensitivity SD defaults to sigma. Set n_sim=0 for analytics only.

    Failed tests count as non-rejections. An entirely failed scenario has
    undefined rates. Mean SE, bias and coverage use valid fits. Expected net
    benefit assumes rollout only after a significant positive difference.
    """
    sizes = [check_int("runs", n, 4) for n in runs]
    if not sizes or len(set(sizes)) != len(sizes):
        raise ValueError("runs must contain distinct candidate sizes")
    if not isinstance(assignment_unit, str) or not assignment_unit.strip():
        raise ValueError("assignment_unit must be non-empty")
    minimum_effect = check_positive("minimum_effect", minimum_effect)
    sigma = check_positive("sigma", sigma)
    alpha = check_open_unit("alpha", alpha)
    target_power = check_open_unit("target_power", target_power)
    budget = _nonnegative("budget", budget)
    unit_sd = _nonnegative("unit_sd", unit_sd)
    runs_per_unit = check_int("runs_per_unit", runs_per_unit, 1)
    readings_per_run = check_int("readings_per_run", readings_per_run, 1)
    n_sim = check_int("n_sim", n_sim, 0)
    if seed is not None:
        seed = check_int("seed", seed, 0)
    if block_size is not None:
        block_size = check_int("block_size", block_size, 2)
        if block_size % 2:
            raise ValueError("block_size must be even for balanced assignment")
    step = (block_size or 2) * runs_per_unit
    if any(n % step or n < 4 * runs_per_unit for n in sizes):
        raise ValueError(
            f"runs must be multiples of {step} with at least 4 assignment units"
        )
    if check_positive("noise_multiplier", noise_multiplier) <= 1:
        raise ValueError("noise_multiplier must exceed 1")
    loss_rate = check_open_unit("loss_rate", loss_rate)
    batch_sd = sigma if batch_sd is None else check_positive("batch_sd", batch_sd)
    sd = math.hypot(sigma / math.sqrt(runs_per_unit), unit_sd)
    d = minimum_effect / sd

    def residual_df(units: int) -> int:
        return units - (units // block_size if block_size else 1) - 1

    def power(units: int) -> float:
        if block_size is None:
            return power_ttest(d, units // 2, alpha)
        return _t_power(d * math.sqrt(units) / 2, residual_df(units), alpha)

    try:
        if block_size is None:
            required = 2 * sample_size_ttest(d, alpha, target_power) * runs_per_unit
        else:
            size = block_size
            required = step * _min_n(
                lambda b: power(b * size), target_power, 2 if size == 2 else 1
            )
    except _SampleSizeLimit:
        required = None
    required_cost = None
    if required is not None:
        required_cost = costs._breakdown(
            required, required // runs_per_unit, readings_per_run
        )["total_cost"]

    scenarios = [
        ("null", 0.0, sigma, 0.0, 0.0),
        ("minimum_benefit", minimum_effect, sigma, 0.0, 0.0),
        ("greater_noise", minimum_effect, sigma * noise_multiplier, 0.0, 0.0),
        ("losses", minimum_effect, sigma, loss_rate, 0.0),
        ("between_batch", minimum_effect, sigma, 0.0, batch_sd),
    ]
    assumptions = {
        "minimum_effect": minimum_effect,
        "sigma": sigma,
        "assignment_unit": assignment_unit,
        "unit_sd": unit_sd,
        "runs_per_unit": runs_per_unit,
        "block_size": block_size,
        "readings_per_run": readings_per_run,
        "alpha": alpha,
        "target_power": target_power,
        "budget": budget,
        "costs": asdict(costs),
        "benefit": asdict(benefit) if benefit else None,
        "noise_multiplier": noise_multiplier,
        "loss_rate": loss_rate,
        "batch_sd": batch_sd,
        "seed": seed,
        "n_sim": n_sim,
        "test": "two-sided block-adjusted t" if block_size else "two-sided pooled t",
    }
    plans = []
    simulations = []
    for n in sizes:
        units = n // runs_per_unit
        breakdown = costs._breakdown(n, units, readings_per_run)
        total = breakdown["total_cost"]
        affordable = _within_budget(total, budget)
        analytical = power(units)
        df = residual_df(units)
        se = 2 * sd / math.sqrt(units)
        baseline_returns = {}
        if benefit:
            # The upper tail alone triggers rollout after a two-sided test.
            positive = _t_power(minimum_effect / se, df, alpha / 2, "greater")
            baseline_returns = benefit._returns(total, minimum_effect, positive)
        plans.append(
            {
                "runs": n,
                "units": units,
                **breakdown,
                "within_budget": affordable,
                "residual_df": df,
                "standard_error": se,
                "analytical_power": analytical,
                "meets_target": analytical >= target_power,
                **baseline_returns,
            }
        )
        if not affordable or not n_sim:
            continue
        for i, (name, effect, noise, loss, batch) in enumerate(scenarios):
            rng = np.random.default_rng(None if seed is None else [seed, n, i])
            result = _simulate_plan(
                rng,
                units=units,
                block_size=block_size,
                runs_per_unit=runs_per_unit,
                effect=effect,
                sigma=noise,
                unit_sd=unit_sd,
                batch_sd=batch,
                loss_rate=loss,
                n_sim=n_sim,
                alpha=alpha,
            )
            returns = (
                benefit._returns(total, effect, result["positive_rate"])
                if benefit
                else {}
            )
            simulations.append(
                {
                    "runs": n,
                    "scenario": name,
                    "effect": effect,
                    "sigma": noise,
                    "loss_rate": loss,
                    "batch_sd": batch,
                    "total_cost": total,
                    **result,
                    **returns,
                }
            )
    return PlanComparison(
        pd.DataFrame(plans),
        pd.DataFrame(simulations),
        assumptions,
        required,
        required_cost,
    )


def compare_measurement_options(
    gauge: GaugeRRResult,
    *,
    runs: int,
    minimum_effect: float,
    costs: PlanCosts,
    budget: float,
    instrument_cost: float,
    instrument_sd_factor: float,
    readings_per_run: int = 1,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Price independent-part plans using crossed gauge R&R.

    One part is one assignment unit. Each part has an independent operator
    effect shared across its readings. A repeat averages repeatability only.
    The upgrade multiplies the repeatability SD by instrument_sd_factor.
    Compare one more part and one more per arm. Component columns give the
    contribution to the variance of the treatment minus control contrast.
    """
    runs = check_int("runs", runs, 4)
    if runs % 2:
        raise ValueError("runs must be even for equal groups")
    readings = check_int("readings_per_run", readings_per_run, 1)
    minimum_effect = check_positive("minimum_effect", minimum_effect)
    alpha = check_open_unit("alpha", alpha)
    budget = _nonnegative("budget", budget)
    upgrade = _nonnegative("instrument_cost", instrument_cost)
    factor = _nonnegative("instrument_sd_factor", instrument_sd_factor)
    if factor >= 1:
        raise ValueError("instrument_sd_factor must be less than 1")
    variance = gauge.components["variance"]
    part = _nonnegative("Part-to-Part", variance["Part-to-Part"])
    operator = _nonnegative("Reproducibility", variance["Reproducibility"])
    repeat = _nonnegative("Repeatability", variance["Repeatability"])
    options = [
        ("baseline", runs, readings, 1.0, 0.0, "reference"),
        ("repeat_reading", runs, readings + 1, 1.0, 0.0, "repeatability"),
        ("additional_part", runs + 1, readings, 1.0, 0.0, "all independent sources"),
        ("additional_parts", runs + 2, readings, 1.0, 0.0, "all independent sources"),
        ("improve_instrument", runs, readings, factor, upgrade, "repeatability"),
    ]
    rows = []
    for name, n, r, scale, extra, source in options:
        reading_var = repeat * scale**2 / r
        sigma = math.sqrt(part + operator + reading_var)
        if not sigma:
            raise ValueError(f"{name} has zero total variation, t test is undefined")
        total = costs._breakdown(n, n, r)["total_cost"] + extra
        weight = 1 / (n // 2) + 1 / (n - n // 2)
        se = sigma * math.sqrt(weight)
        rows.append(
            {
                "option": name,
                "source_addressed": source,
                "runs": n,
                "readings_per_run": r,
                "instrument_sd_factor": scale,
                "part_variance": weight * part,
                "reproducibility_variance": weight * operator,
                "repeatability_variance": weight * reading_var,
                "sigma": sigma,
                "standard_error": se,
                "analytical_power": _t_power(minimum_effect / se, n - 2, alpha),
                "total_cost": total,
                "within_budget": _within_budget(total, budget),
            }
        )
    table = pd.DataFrame(rows)
    table["extra_cost"] = table["total_cost"] - table.loc[0, "total_cost"]
    table["power_gain"] = table["analytical_power"] - table.loc[0, "analytical_power"]
    return table
