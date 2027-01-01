"""Fixed-horizon A/B testing with separate plan, assignment, audit and analysis steps.

The module works on local pandas tables. It does not require a traffic-distribution
service, and it keeps assignment, exposure and outcome columns separate so reordering
rows or adding late outcomes cannot change the original assignment.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from datetime import datetime
from numbers import Real
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from doe4all._validate import check_open_unit, check_positive


def _names(values: Sequence[str], label: str) -> tuple[str, ...]:
    result = tuple(str(value) for value in values)
    if (
        len(result) < 2
        or len(set(result)) != len(result)
        or any(not value for value in result)
    ):
        raise ValueError(f"{label} must contain at least two distinct non-empty names")
    return result


def _allocation(
    variants: Sequence[str], allocation: Mapping[str, float] | None
) -> dict[str, float]:
    names = tuple(variants)
    if allocation is None:
        return {name: 1.0 / len(names) for name in names}
    unknown = set(allocation) - set(names)
    if unknown:
        raise KeyError(sorted(unknown)[0])
    values = {name: float(allocation.get(name, 0.0)) for name in names}
    if any(not np.isfinite(value) or value <= 0 for value in values.values()):
        raise ValueError("allocation values must be finite and positive")
    total = sum(values.values())
    return {name: value / total for name, value in values.items()}


def _check_kind(kind: str) -> str:
    if kind not in {"conversion", "mean"}:
        raise ValueError("metric kind must be 'conversion' or 'mean'")
    return kind


def _check_direction(direction: str) -> str:
    if direction not in {"higher", "lower"}:
        raise ValueError("direction must be 'higher' or 'lower'")
    return direction


def _nonnegative(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not np.isfinite(float(value)) or float(value) < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


@dataclass(frozen=True)
class MetricSpec:
    """Definition of a primary, guardrail or exploratory metric.

    For a conversion metric, use ``numerator`` and ``denominator`` column names,
    or put a binary ``response`` column in the assignment table. ``minimum_benefit``
    is the adoption threshold and is deliberately separate from the planning MDE.
    """

    name: str
    kind: str = "conversion"
    response: str = "outcome"
    numerator: str | None = None
    denominator: str | None = None
    aggregation: str = "unit"
    direction: str = "higher"
    window_days: float = 7.0
    missing: str = "exclude"
    role: str = "primary"
    minimum_benefit: float = 0.0
    harm_margin: float | None = None
    exploratory: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("metric name must be non-empty")
        _check_kind(self.kind)
        _check_direction(self.direction)
        if self.aggregation not in {"row", "unit", "sum", "mean"}:
            raise ValueError("aggregation must be 'row', 'unit', 'sum' or 'mean'")
        if self.missing not in {"exclude", "failure"}:
            raise ValueError("missing must be 'exclude' or 'failure'")
        if self.role not in {"primary", "guardrail", "exploratory"}:
            raise ValueError("metric role must be primary, guardrail or exploratory")
        check_positive("window_days", self.window_days)
        _nonnegative("minimum_benefit", self.minimum_benefit)
        if self.harm_margin is not None:
            _nonnegative("harm_margin", self.harm_margin)
        if (
            self.kind == "conversion"
            and self.numerator is not None
            and self.denominator is None
        ):
            raise ValueError("a numerator requires a denominator")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "response": self.response,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "aggregation": self.aggregation,
            "direction": self.direction,
            "window_days": self.window_days,
            "missing": self.missing,
            "role": self.role,
            "minimum_benefit": self.minimum_benefit,
            "harm_margin": self.harm_margin,
            "exploratory": self.exploratory,
        }


@dataclass(frozen=True)
class GuardrailMetric(MetricSpec):
    """A predeclared metric whose harm margin can block adoption."""

    role: str = "guardrail"

    def __post_init__(self) -> None:
        if self.role != "guardrail":
            raise ValueError("GuardrailMetric role must be 'guardrail'")
        super().__post_init__()


@dataclass(frozen=True)
class ABTestSpec:
    """Predeclared protocol for a fixed-horizon A/B test."""

    variants: Sequence[str]
    control: str
    allocation: Mapping[str, float] | None = None
    assignment_unit: str = "unit_id"
    analysis_unit: str | None = None
    eligibility: str | None = None
    baseline_rate: float | None = None
    baseline_sd: float | None = None
    minimum_detectable_effect: float | None = None
    power: float = 0.8
    alpha: float = 0.05
    contrast_family: str = "control"
    eligible_traffic_per_day: float | None = None
    observation_window_days: float = 7.0
    additional_observation_window_days: float = 0.0
    metrics: Sequence[MetricSpec] = ()
    experiment_id: str = "experiment"
    prespecified_contrasts: Sequence[tuple[str, str]] = ()

    def __post_init__(self) -> None:
        names = _names(self.variants, "variants")
        if self.control not in names:
            raise ValueError("control must be one of variants")
        object.__setattr__(self, "variants", names)
        object.__setattr__(self, "allocation", _allocation(names, self.allocation))
        if self.analysis_unit is None:
            object.__setattr__(self, "analysis_unit", self.assignment_unit)
        if self.contrast_family not in {"control", "all"}:
            raise ValueError("contrast_family must be 'control' or 'all'")
        check_open_unit("power", self.power)
        check_open_unit("alpha", self.alpha)
        check_positive("observation_window_days", self.observation_window_days)
        _nonnegative(
            "additional_observation_window_days",
            self.additional_observation_window_days,
        )
        if self.eligible_traffic_per_day is not None:
            check_positive("eligible_traffic_per_day", self.eligible_traffic_per_day)
        if self.baseline_rate is not None and not 0 < self.baseline_rate < 1:
            raise ValueError("baseline_rate must be between 0 and 1")
        if self.baseline_sd is not None:
            check_positive("baseline_sd", self.baseline_sd)
        if self.minimum_detectable_effect is not None:
            check_positive("minimum_detectable_effect", self.minimum_detectable_effect)
        pairs = tuple(tuple(pair) for pair in self.prespecified_contrasts)
        for left, right in pairs:
            if left not in names or right not in names or left == right:
                raise ValueError(
                    "prespecified contrasts must name two different variants"
                )
        object.__setattr__(self, "prespecified_contrasts", pairs)
        metric_tuple = tuple(self.metrics)
        if any(not isinstance(metric, MetricSpec) for metric in metric_tuple):
            raise TypeError("metrics must contain MetricSpec objects")
        object.__setattr__(self, "metrics", metric_tuple)

    @property
    def allocation_map(self) -> Mapping[str, float]:
        return (
            self.allocation
            if self.allocation is not None
            else _allocation(self.variants, None)
        )

    @property
    def primary_metric(self) -> MetricSpec:
        for metric in self.metrics:
            if metric.role == "primary" and not metric.exploratory:
                return metric
        return MetricSpec(
            "primary", kind="conversion" if self.baseline_rate is not None else "mean"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "variants": list(self.variants),
            "control": self.control,
            "allocation": dict(self.allocation_map),
            "assignment_unit": self.assignment_unit,
            "analysis_unit": self.analysis_unit,
            "eligibility": self.eligibility,
            "baseline_rate": self.baseline_rate,
            "baseline_sd": self.baseline_sd,
            "minimum_detectable_effect": self.minimum_detectable_effect,
            "power": self.power,
            "alpha": self.alpha,
            "contrast_family": self.contrast_family,
            "eligible_traffic_per_day": self.eligible_traffic_per_day,
            "observation_window_days": self.observation_window_days,
            "additional_observation_window_days": self.additional_observation_window_days,
            "metrics": [metric.to_dict() for metric in self.metrics],
            "experiment_id": self.experiment_id,
            "prespecified_contrasts": [
                list(pair) for pair in self.prespecified_contrasts
            ],
        }


ABSpec = ABTestSpec


def _comparison_count(variants: Sequence[str], control: str, family: str) -> int:
    if family == "all":
        return len(list(itertools.combinations(variants, 2)))
    return len(variants) - 1


def _proportion_sample_size(
    baseline: float, difference: float, alpha: float, power: float, comparisons: int
) -> int:
    adjusted_alpha = alpha / max(comparisons, 1)
    p1 = baseline + difference
    if not 0 < p1 < 1:
        raise ValueError(
            "baseline_rate plus the detectable effect must be between 0 and 1"
        )
    z_alpha = stats.norm.ppf(1 - adjusted_alpha / 2)
    z_power = stats.norm.ppf(power)
    pooled = (baseline + p1) / 2
    numerator = z_alpha * math.sqrt(2 * pooled * (1 - pooled)) + z_power * math.sqrt(
        baseline * (1 - baseline) + p1 * (1 - p1)
    )
    return max(2, int(math.ceil(numerator**2 / difference**2)))


def _mean_sample_size(
    sd: float, difference: float, alpha: float, power: float, comparisons: int
) -> int:
    from doe4all.power import sample_size_ttest

    return int(
        sample_size_ttest(
            difference / sd, alpha=alpha / max(comparisons, 1), power=power
        )
    )


@dataclass(frozen=True)
class ABPlan:
    """Sizing result and timing assumptions for an A/B test."""

    spec: ABTestSpec
    sample_size_per_variant: int
    total_sample_size: int
    assignment_window_days: float | None
    observation_end_days: float | None
    sensitivity: pd.DataFrame = field(default_factory=pd.DataFrame)
    assumptions: Mapping[str, Any] = field(default_factory=dict)

    @property
    def duration_days(self) -> float | None:
        return self.observation_end_days

    @property
    def allocation(self) -> Mapping[str, float]:
        return self.spec.allocation_map

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "variant": list(self.spec.variants),
                "allocation": [
                    self.spec.allocation_map[name] for name in self.spec.variants
                ],
                "target_n": self.sample_size_per_variant,
                "expected_n": [
                    int(round(self.total_sample_size * self.spec.allocation_map[name]))
                    for name in self.spec.variants
                ],
            }
        )

    def summary(self) -> str:
        timing = "duration unavailable"
        if self.assignment_window_days is not None:
            timing = f"assignment window {self.assignment_window_days:g} days; outcome window ends at {self.observation_end_days:g} days"
        return (
            f"Control: {self.spec.control}; variants: {', '.join(self.spec.variants)}. "
            f"Target {self.sample_size_per_variant} observations per variant, "
            f"{self.total_sample_size} total. {timing}. "
            f"Sizing uses {self.spec.primary_metric.kind}, alpha {self.spec.alpha:g}, power {self.spec.power:g}."
        )

    def __str__(self) -> str:
        return self.summary()


def plan_ab_test(
    variants: Sequence[str] | ABTestSpec | None = None,
    *,
    control: str | None = None,
    allocation: Mapping[str, float] | None = None,
    assignment_unit: str = "unit_id",
    analysis_unit: str | None = None,
    eligibility: str | None = None,
    baseline_rate: float | None = None,
    baseline_sd: float | None = None,
    minimum_detectable_effect: float | None = None,
    mde: float | None = None,
    power: float = 0.8,
    alpha: float = 0.05,
    contrast_family: str = "control",
    eligible_traffic_per_day: float | None = None,
    observation_window_days: float = 7.0,
    additional_observation_window_days: float = 0.0,
    metrics: Sequence[MetricSpec] = (),
    experiment_id: str = "experiment",
    prespecified_contrasts: Sequence[tuple[str, str]] = (),
) -> ABPlan:
    """Plan a fixed-horizon test without connecting to a traffic service.

    Example::

        plan = plan_ab_test(
            ["control", "new"], control="control", baseline_rate=.04,
            minimum_detectable_effect=.004, eligible_traffic_per_day=2000,
        )
        print(plan.sample_size_per_variant, plan.duration_days)
    """
    if isinstance(variants, ABTestSpec):
        if any(
            value is not None
            for value in (
                control,
                allocation,
                baseline_rate,
                baseline_sd,
                minimum_detectable_effect,
                mde,
            )
        ):
            raise ValueError("do not pass separate sizing arguments with an ABTestSpec")
        spec = variants
    else:
        if variants is None or control is None:
            raise TypeError("variants and control are required")
        if minimum_detectable_effect is not None and mde is not None:
            raise ValueError("use minimum_detectable_effect or mde, not both")
        spec = ABTestSpec(
            variants=variants,
            control=control,
            allocation=allocation,
            assignment_unit=assignment_unit,
            analysis_unit=analysis_unit,
            eligibility=eligibility,
            baseline_rate=baseline_rate,
            baseline_sd=baseline_sd,
            minimum_detectable_effect=(
                minimum_detectable_effect
                if minimum_detectable_effect is not None
                else mde
            ),
            power=power,
            alpha=alpha,
            contrast_family=contrast_family,
            eligible_traffic_per_day=eligible_traffic_per_day,
            observation_window_days=observation_window_days,
            additional_observation_window_days=additional_observation_window_days,
            metrics=metrics,
            experiment_id=experiment_id,
            prespecified_contrasts=prespecified_contrasts,
        )
    metric = spec.primary_metric
    difference = spec.minimum_detectable_effect
    if difference is None:
        raise ValueError("minimum_detectable_effect is required for planning")
    difference = float(difference)
    comparisons = _comparison_count(spec.variants, spec.control, spec.contrast_family)
    if metric.kind == "conversion":
        if spec.baseline_rate is None:
            raise ValueError("baseline_rate is required for a conversion metric")
        n = _proportion_sample_size(
            spec.baseline_rate,
            difference if metric.direction == "higher" else -difference,
            spec.alpha,
            spec.power,
            comparisons,
        )
    else:
        if spec.baseline_sd is None:
            raise ValueError("baseline_sd is required for a mean metric")
        n = _mean_sample_size(
            spec.baseline_sd, difference, spec.alpha, spec.power, comparisons
        )
    min_allocation = min(spec.allocation_map.values())
    total = int(math.ceil(n / min_allocation))
    assignment_days = None
    outcome_end = None
    if spec.eligible_traffic_per_day is not None:
        assignment_days = total / spec.eligible_traffic_per_day
        assignment_days = float(math.ceil(assignment_days))
        outcome_end = (
            assignment_days
            + spec.observation_window_days
            + spec.additional_observation_window_days
        )
    rows = []
    baseline_rate = spec.baseline_rate
    baseline_sd = spec.baseline_sd
    if metric.kind == "conversion":
        if baseline_rate is None:
            raise ValueError("baseline_rate is required for sensitivity")
        baseline_rate = float(baseline_rate)
    else:
        if baseline_sd is None:
            raise ValueError("baseline_sd is required for sensitivity")
        baseline_sd = float(baseline_sd)
    for baseline_factor in (0.5, 1.0, 1.5):
        for effect_factor in (0.5, 1.0, 1.5):
            size: float | int
            if metric.kind == "conversion":
                assert baseline_rate is not None
                base = min(max(baseline_rate * baseline_factor, 1e-9), 1 - 1e-9)
                try:
                    size = _proportion_sample_size(
                        base,
                        (
                            difference * effect_factor
                            if metric.direction == "higher"
                            else -difference * effect_factor
                        ),
                        spec.alpha,
                        spec.power,
                        comparisons,
                    )
                except ValueError:
                    size = np.nan
            else:
                assert baseline_sd is not None
                size = _mean_sample_size(
                    baseline_sd * baseline_factor,
                    difference * effect_factor,
                    spec.alpha,
                    spec.power,
                    comparisons,
                )
            rows.append(
                {
                    "baseline_factor": baseline_factor,
                    "effect_factor": effect_factor,
                    "sample_size_per_variant": size,
                }
            )
    assumptions = {
        "metric": metric.to_dict(),
        "comparisons": comparisons,
        "allocation": dict(spec.allocation_map),
        "baseline_rate": spec.baseline_rate,
        "baseline_sd": spec.baseline_sd,
        "minimum_detectable_effect": difference,
        "alpha": spec.alpha,
        "power": spec.power,
    }
    return ABPlan(
        spec, n, total, assignment_days, outcome_end, pd.DataFrame(rows), assumptions
    )


plan_test = plan_ab_test


def _unit_frame(
    units: int | Sequence[Any] | pd.DataFrame, unit_column: str
) -> tuple[pd.DataFrame, np.ndarray]:
    if isinstance(units, int):
        if units < 1:
            raise ValueError("units must be positive")
        frame = pd.DataFrame({unit_column: np.arange(units)})
    elif isinstance(units, pd.DataFrame):
        if unit_column not in units:
            raise KeyError(unit_column)
        frame = units.copy()
    else:
        frame = pd.DataFrame({unit_column: list(units)})
    if frame[unit_column].isna().any() or frame[unit_column].duplicated().any():
        raise ValueError(f"{unit_column} must contain unique non-missing identifiers")
    return frame.reset_index(drop=True), np.ones(len(frame), dtype=bool)


def assign_variants(
    units: int | Sequence[Any] | pd.DataFrame,
    variants: Sequence[str] | None = None,
    *,
    plan: ABPlan | ABTestSpec | None = None,
    allocation: Mapping[str, float] | None = None,
    seed: int | None = None,
    unit_column: str = "unit_id",
    experiment_id: str = "experiment",
    assigned_at: str | datetime | pd.Timestamp | None = None,
    eligible: Sequence[bool] | str | None = None,
) -> pd.DataFrame:
    """Generate a reproducible local assignment table.

    The returned table keeps ``variant`` (assignment), ``exposure_variant`` and
    ``outcome`` in separate columns. Reordering rows does not change assignments.
    """
    if plan is not None:
        spec = plan.spec if isinstance(plan, ABPlan) else plan
        variants = spec.variants
        allocation = spec.allocation_map
        unit_column = spec.assignment_unit
        experiment_id = spec.experiment_id
    if variants is None:
        raise TypeError("variants or plan is required")
    names = _names(variants, "variants")
    weights = _allocation(names, allocation)
    frame, _ = _unit_frame(units, unit_column)
    if eligible is None:
        eligible_mask = np.ones(len(frame), dtype=bool)
    elif isinstance(eligible, str):
        if eligible not in frame:
            raise KeyError(eligible)
        eligible_mask = frame[eligible].fillna(False).to_numpy(bool)
    else:
        eligible_mask = np.asarray(list(eligible), dtype=bool)
        if len(eligible_mask) != len(frame):
            raise ValueError("eligible must have the same length as units")
    rng = np.random.default_rng(seed)
    n_eligible = int(eligible_mask.sum())
    raw = np.array([weights[name] * n_eligible for name in names])
    counts = np.floor(raw).astype(int)
    for index in np.argsort(-(raw - counts))[: n_eligible - counts.sum()]:
        counts[index] += 1
    assigned = np.repeat(names, counts)
    rng.shuffle(assigned)
    variants_out = np.full(len(frame), pd.NA, dtype=object)
    variants_out[eligible_mask] = assigned
    frame.insert(0, "experiment_id", experiment_id)
    frame["variant"] = variants_out
    frame["assigned_at"] = (
        pd.to_datetime(assigned_at) if assigned_at is not None else pd.NaT
    )
    frame["eligible"] = eligible_mask
    frame["exposed"] = pd.NA
    frame["exposure_variant"] = pd.NA
    frame["exposed_at"] = pd.NaT
    frame["outcome"] = pd.NA
    frame["outcome_at"] = pd.NaT
    return frame


def import_assignment(
    data: pd.DataFrame,
    *,
    unit_column: str = "unit_id",
    variant_column: str = "variant",
    experiment_id: str = "experiment",
) -> pd.DataFrame:
    """Validate an externally generated assignment and normalize its columns."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if unit_column not in data or variant_column not in data:
        missing = unit_column if unit_column not in data else variant_column
        raise KeyError(missing)
    if data[unit_column].isna().any() or data[unit_column].duplicated().any():
        raise ValueError("external assignment must have one row per unique unit")
    out = data.copy()
    if "experiment_id" not in out:
        out.insert(0, "experiment_id", experiment_id)
    if variant_column != "variant":
        out["variant"] = out[variant_column]
    return out


def record_exposure(
    assignment: pd.DataFrame,
    exposure: pd.DataFrame,
    *,
    unit_column: str = "unit_id",
    exposure_variant: str = "exposure_variant",
    exposed_at: str = "exposed_at",
) -> pd.DataFrame:
    """Attach exposure observations without replacing original assignment."""
    if unit_column not in exposure or exposure_variant not in exposure:
        raise KeyError(unit_column if unit_column not in exposure else exposure_variant)
    if exposure[unit_column].duplicated().any():
        raise ValueError("exposure must contain at most one row per unit")
    out = assignment.copy()
    right = exposure[
        [unit_column, exposure_variant]
        + ([exposed_at] if exposed_at in exposure else [])
    ].copy()
    right["exposed"] = True
    out = out.drop(
        columns=["exposed", "exposure_variant", "exposed_at"], errors="ignore"
    ).merge(right, on=unit_column, how="left")
    return out


def record_outcomes(
    assignment: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    unit_column: str = "unit_id",
    outcome_column: str = "outcome",
    outcome_at: str = "outcome_at",
) -> pd.DataFrame:
    """Attach outcomes to an assignment table, preserving missing outcomes."""
    if unit_column not in outcomes or outcome_column not in outcomes:
        raise KeyError(unit_column if unit_column not in outcomes else outcome_column)
    if outcomes[unit_column].duplicated().any():
        raise ValueError("outcomes must contain at most one row per unit")
    out = assignment.copy()
    right_cols = [unit_column, outcome_column] + (
        [outcome_at] if outcome_at in outcomes else []
    )
    right = outcomes[right_cols]
    return out.drop(columns=["outcome", "outcome_at"], errors="ignore").merge(
        right, on=unit_column, how="left"
    )


attach_exposure = record_exposure
attach_outcomes = record_outcomes


@dataclass(frozen=True)
class ABIssue:
    """One audit finding and its consequence."""

    code: str
    severity: str
    message: str
    affects: tuple[str, ...] = ()
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "affects": list(self.affects),
            "evidence": dict(self.evidence),
        }


@dataclass(frozen=True)
class ABAudit:
    """Quality checks for assignment, exposure, losses, windows and SRM."""

    issues: tuple[ABIssue, ...] = ()
    srm: pd.DataFrame = field(default_factory=pd.DataFrame)
    losses: pd.DataFrame = field(default_factory=pd.DataFrame)
    duplicates: pd.DataFrame = field(default_factory=pd.DataFrame)
    crossovers: pd.DataFrame = field(default_factory=pd.DataFrame)
    pending: pd.DataFrame = field(default_factory=pd.DataFrame)
    aa: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def blockers(self) -> tuple[ABIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "blocker")

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(issue.message for issue in self.issues)

    @property
    def status(self) -> str:
        if self.blockers:
            return "review_data"
        return "review_data" if self.issues else "pass"

    @property
    def srm_p_value(self) -> float | None:
        if self.srm.empty or "p_value" not in self.srm:
            return None
        return (
            float(self.srm["p_value"].dropna().iloc[0])
            if self.srm["p_value"].notna().any()
            else None
        )

    def summary(self) -> str:
        if not self.issues:
            return "Assignment and observation audit passed."
        return "\n".join(f"[{issue.severity}] {issue.message}" for issue in self.issues)

    def __str__(self) -> str:
        return self.summary()


def _srm_table(
    frame: pd.DataFrame,
    variants: Sequence[str],
    allocation: Mapping[str, float],
    alpha: float,
) -> tuple[pd.DataFrame, float]:
    counts = frame["variant"].value_counts().reindex(variants, fill_value=0).astype(int)
    total = int(counts.sum())
    expected = np.array([allocation[name] * total for name in variants])
    observed = counts.to_numpy(float)
    statistic = (
        float(((observed - expected) ** 2 / expected).sum()) if total else np.nan
    )
    p_value = (
        float(stats.chi2.sf(statistic, len(variants) - 1))
        if total and len(variants) > 1
        else np.nan
    )
    out = pd.DataFrame(
        {
            "variant": variants,
            "observed": observed.astype(int),
            "expected": expected,
            "allocation": [allocation[name] for name in variants],
            "p_value": p_value,
            "srm": p_value < alpha if np.isfinite(p_value) else False,
        }
    )
    return out, p_value


def audit_ab_test(
    assignment: pd.DataFrame,
    spec: ABTestSpec | ABPlan | None = None,
    *,
    variants: Sequence[str] | None = None,
    control: str | None = None,
    allocation: Mapping[str, float] | None = None,
    unit_column: str = "unit_id",
    alpha: float = 0.05,
    observation_window_days: float = 7.0,
    run_aa: bool = False,
) -> ABAudit:
    """Audit an assignment table before interpreting an A/B result.

    Checks include duplicate or conflicting assignments, sample-ratio mismatch,
    crossovers, differential loss, pending outcomes and impossible dates.
    """
    if not isinstance(assignment, pd.DataFrame):
        raise TypeError("assignment must be a pandas DataFrame")
    if isinstance(spec, ABPlan):
        spec = spec.spec
    if spec is not None:
        variants = spec.variants
        control = spec.control
        allocation = spec.allocation_map
        unit_column = spec.assignment_unit
        alpha = spec.alpha
        observation_window_days = spec.observation_window_days
    if variants is None:
        if "variant" not in assignment:
            raise KeyError("variant")
        variants = tuple(
            str(value) for value in assignment["variant"].dropna().unique()
        )
    variants = _names(variants, "variants")
    if control is not None and control not in variants:
        raise ValueError("control must be one of variants")
    allocation = _allocation(variants, allocation)
    if unit_column not in assignment or "variant" not in assignment:
        missing = unit_column if unit_column not in assignment else "variant"
        raise KeyError(missing)
    frame = assignment.loc[assignment["variant"].notna()].copy()
    issues: list[ABIssue] = []
    duplicates = frame.loc[frame[unit_column].duplicated(keep=False)].copy()
    if not duplicates.empty:
        issues.append(
            ABIssue(
                "duplicate_assignment",
                "blocker",
                "A unit appears more than once in the assignment table.",
                (unit_column,),
                {"rows": len(duplicates)},
            )
        )
    conflicts = frame.groupby(unit_column, dropna=False)["variant"].nunique()
    conflict_units = conflicts[conflicts > 1].index
    if len(conflict_units):
        issues.append(
            ABIssue(
                "assignment_crossover",
                "blocker",
                "A unit is assigned to more than one variant.",
                ("variant",),
                {"units": len(conflict_units)},
            )
        )
    srm, srm_p = _srm_table(frame, variants, allocation, alpha)
    if np.isfinite(srm_p) and srm_p < alpha:
        issues.append(
            ABIssue(
                "sample_ratio_mismatch",
                "blocker",
                f"Observed assignment proportions differ from the planned allocation (SRM p={srm_p:.4g}).",
                ("variant",),
                {"p_value": srm_p},
            )
        )
    crossovers = pd.DataFrame()
    if "exposure_variant" in assignment:
        exposure_values = assignment["exposure_variant"].to_numpy(object)
        assigned_values = assignment["variant"].to_numpy(object)
        crossover_mask = np.array(
            [
                bool(pd.notna(exposure) and pd.notna(assigned) and exposure != assigned)
                for exposure, assigned in zip(exposure_values, assigned_values)
            ],
            dtype=bool,
        )
        crossovers = assignment.loc[crossover_mask].copy()
        if not crossovers.empty:
            issues.append(
                ABIssue(
                    "variant_crossover",
                    "blocker",
                    "Some units were exposed to a different variant than the one assigned.",
                    ("variant", "exposure_variant"),
                    {"units": len(crossovers)},
                )
            )
    if "outcome" in assignment:
        pending = assignment.loc[
            assignment["variant"].notna() & assignment["outcome"].isna()
        ].copy()
    else:
        pending = pd.DataFrame(columns=assignment.columns)
    if not pending.empty:
        issues.append(
            ABIssue(
                "pending_outcome",
                "warning",
                f"{len(pending)} assigned units have no recorded outcome.",
                ("outcome",),
                {"units": len(pending)},
            )
        )
    losses_rows = []
    for variant in variants:
        group = frame.loc[frame["variant"].eq(variant)]
        exposed = (
            group["exposed"].fillna(False).astype(bool).sum()
            if "exposed" in group
            else np.nan
        )
        observed_outcomes = (
            group["outcome"].notna().sum() if "outcome" in group else np.nan
        )
        losses_rows.append(
            {
                "variant": variant,
                "assigned": len(group),
                "exposed": exposed,
                "outcomes": observed_outcomes,
                "exposure_rate": exposed / len(group) if len(group) else np.nan,
                "outcome_rate": (
                    observed_outcomes / len(group) if len(group) else np.nan
                ),
            }
        )
    losses = pd.DataFrame(losses_rows)
    if "outcome" in frame and len(variants) > 1:
        complete = frame.assign(_complete=frame["outcome"].notna())
        table = pd.crosstab(complete["variant"], complete["_complete"]).reindex(
            index=variants, columns=[False, True], fill_value=0
        )
        if table.to_numpy().sum() and (table > 0).all().all():
            loss_p = float(stats.chi2_contingency(table, correction=False)[1])
            if loss_p < alpha:
                issues.append(
                    ABIssue(
                        "differential_loss",
                        "warning",
                        f"Outcome completion differs by variant (p={loss_p:.4g}).",
                        ("outcome",),
                        {"p_value": loss_p},
                    )
                )
    if {"assigned_at", "outcome_at"}.issubset(assignment.columns):
        assigned_at = pd.to_datetime(assignment["assigned_at"], errors="coerce")
        outcome_at = pd.to_datetime(assignment["outcome_at"], errors="coerce")
        invalid_dates = assignment.loc[outcome_at.notna() & (outcome_at < assigned_at)]
        if not invalid_dates.empty:
            issues.append(
                ABIssue(
                    "outcome_before_assignment",
                    "blocker",
                    "Some outcomes occur before assignment.",
                    ("assigned_at", "outcome_at"),
                    {"rows": len(invalid_dates)},
                )
            )
        window = outcome_at - assigned_at
        too_late = assignment.loc[
            window.dt.total_seconds().div(86400).gt(observation_window_days)
        ]
        if not too_late.empty:
            issues.append(
                ABIssue(
                    "outcome_outside_window",
                    "warning",
                    "Some outcomes arrive after the declared observation window.",
                    ("outcome_at",),
                    {"rows": len(too_late)},
                )
            )
    aa = pd.DataFrame()
    if run_aa:
        if "outcome" not in assignment:
            issues.append(
                ABIssue(
                    "aa_unavailable",
                    "warning",
                    "The A/A check could not run because no outcome column is present.",
                    ("outcome",),
                )
            )
        else:
            aa = aa_test(
                frame, variant_column="variant", outcome_column="outcome", alpha=alpha
            )
            if not bool(aa.loc[0, "passed"]):
                issues.append(
                    ABIssue(
                        "aa_failure",
                        "warning",
                        "The A/A check found a variant difference before the primary comparison.",
                        ("variant", "outcome"),
                        {"p_value": float(aa.loc[0, "p_value"])},
                    )
                )
    return ABAudit(tuple(issues), srm, losses, duplicates, crossovers, pending, aa)


def _wilson(successes: float, total: float, alpha: float) -> tuple[float, float]:
    if total <= 0:
        return np.nan, np.nan
    z = stats.norm.ppf(1 - alpha / 2)
    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return float(center - half), float(center + half)


def _conversion_difference(
    x1: float, n1: float, x0: float, n0: float, alpha: float
) -> tuple[float, float, float, float]:
    if n1 <= 0 or n0 <= 0:
        return np.nan, np.nan, np.nan, np.nan
    p1, p0 = x1 / n1, x0 / n0
    lower1, upper1 = _wilson(x1, n1, alpha)
    lower0, upper0 = _wilson(x0, n0, alpha)
    difference = p1 - p0
    lower = difference - math.sqrt((p1 - lower1) ** 2 + (upper0 - p0) ** 2)
    upper = difference + math.sqrt((upper1 - p1) ** 2 + (p0 - lower0) ** 2)
    pooled = (x1 + x0) / (n1 + n0)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
    z = (
        difference / se
        if se
        else (0.0 if difference == 0 else math.copysign(np.inf, difference))
    )
    p_value = (
        float(2 * stats.norm.sf(abs(z)))
        if np.isfinite(z)
        else (1.0 if difference == 0 else 0.0)
    )
    return float(difference), float(lower), float(upper), p_value


def _holm(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(np.nan_to_num(p, nan=1.0))
    adjusted = np.full(len(p), np.nan)
    running = 0.0
    m = len(p)
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * (p[index] if np.isfinite(p[index]) else 1.0))
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def _pairs(
    variants: Sequence[str],
    control: str,
    family: str,
    prespecified: Sequence[tuple[str, str]] = (),
) -> list[tuple[str, str]]:
    if prespecified:
        return list(prespecified)
    if family == "all":
        return [(left, right) for left, right in itertools.combinations(variants, 2)]
    return [(variant, control) for variant in variants if variant != control]


def _aggregate_metric_data(
    data: pd.DataFrame,
    metric: MetricSpec,
    variant_column: str,
    analysis_unit: str | None,
) -> pd.DataFrame:
    """Collapse repeated observations to the declared analysis unit."""
    if not analysis_unit or analysis_unit not in data or metric.aggregation == "row":
        return data
    keys = [variant_column, analysis_unit]
    if metric.kind == "conversion":
        columns = (
            [metric.numerator, metric.denominator]
            if metric.numerator and metric.denominator
            else [metric.response]
        )
    else:
        columns = [metric.response]
    missing = [column for column in columns if column not in data]
    if missing:
        raise KeyError(missing[0])
    frame = data[keys + columns].copy()
    aggregations = {
        column: (
            "mean" if metric.aggregation == "mean" or metric.kind == "mean" else "sum"
        )
        for column in columns
    }
    if metric.kind == "conversion" and metric.response and not metric.numerator:
        aggregations[metric.response] = "sum"
        frame["__denominator"] = 1.0
        aggregations["__denominator"] = "sum"
    grouped = (
        frame.groupby(keys, dropna=False, observed=True).agg(aggregations).reset_index()
    )
    if "__denominator" in grouped:
        grouped["__denominator"] = grouped["__denominator"].astype(float)
        grouped["__denominator"] = grouped["__denominator"].where(
            grouped["__denominator"].gt(0)
        )
    return grouped


def _metric_values(
    data: pd.DataFrame, metric: MetricSpec
) -> tuple[pd.Series, pd.Series]:
    if metric.kind == "conversion":
        if metric.numerator and metric.denominator:
            numerator = pd.to_numeric(data[metric.numerator], errors="coerce")
            denominator = pd.to_numeric(data[metric.denominator], errors="coerce")
            if metric.missing == "failure":
                numerator = numerator.fillna(0.0)
                denominator = denominator.fillna(1.0)
            return numerator, denominator
        if metric.response not in data:
            raise KeyError(metric.response)
        values = pd.to_numeric(data[metric.response], errors="coerce")
        valid = values.notna()
        if metric.missing == "failure":
            values = values.fillna(0)
            valid = pd.Series(True, index=data.index)
        denominator = (
            data["__denominator"]
            if "__denominator" in data
            else pd.Series(1.0, index=data.index)
        )
        return values.where(valid), pd.to_numeric(denominator, errors="coerce").where(
            valid
        )
    if metric.response not in data:
        raise KeyError(metric.response)
    values = pd.to_numeric(data[metric.response], errors="coerce")
    return values, pd.Series(1.0, index=data.index)


@dataclass(frozen=True)
class ABAnalysis:
    """Effect estimates, uncertainty, decision and quality warnings."""

    contrasts: pd.DataFrame
    decision: str
    recommendation: str
    primary_metric: str
    audit: ABAudit | None = None
    warnings: tuple[str, ...] = ()
    assumptions: Mapping[str, Any] = field(default_factory=dict)

    @property
    def effects(self) -> pd.DataFrame:
        return self.contrasts

    @property
    def status(self) -> str:
        return self.decision

    def summary(self) -> str:
        return f"Decision: {self.decision}. {self.recommendation}"

    def __str__(self) -> str:
        return self.summary() + (
            "\n" + self.contrasts.to_string(index=False)
            if not self.contrasts.empty
            else ""
        )


ABResult = ABAnalysis


def analyze_ab_test(
    data: pd.DataFrame,
    spec: ABTestSpec | ABPlan | None = None,
    *,
    control: str | None = None,
    variants: Sequence[str] | None = None,
    variant_column: str = "variant",
    outcome_column: str = "outcome",
    metric: MetricSpec | None = None,
    metrics: Sequence[MetricSpec] = (),
    contrasts: Sequence[tuple[str, str]] = (),
    audit: ABAudit | None = None,
    alpha: float | None = None,
    minimum_benefit: float | None = None,
    segments: Sequence[str] = (),
) -> ABAnalysis:
    """Estimate fixed-horizon A/B effects by original assignment.

    Conversion metrics use a Newcombe-Wilson score interval. Mean metrics use
    Welch's interval. Multiple prespecified contrasts receive Holm-adjusted
    p-values and Bonferroni simultaneous intervals. Relative effects are left
    undefined when the control mean or rate is zero.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if variant_column not in data:
        raise KeyError(variant_column)
    if isinstance(spec, ABPlan):
        spec = spec.spec
    if spec is not None:
        control = spec.control
        variants = spec.variants
        alpha = spec.alpha
        metric_list = list(spec.metrics)
        if not contrasts:
            contrasts = spec.prespecified_contrasts
    else:
        if control is None:
            raise TypeError("control or spec is required")
        variants = tuple(variants or data[variant_column].dropna().unique())
        metric_list = []
        alpha = 0.05 if alpha is None else alpha
    if variants is None or control is None:
        raise TypeError("variants and control are required")
    variants = _names(variants, "variants")
    if control not in variants:
        raise ValueError("control must be one of variants")
    alpha = 0.05 if alpha is None else check_open_unit("alpha", alpha)
    if metric is not None:
        metric_list.insert(0, metric)
    metric_list.extend(metrics)
    if not metric_list:
        metric_list = [
            MetricSpec("primary", response=outcome_column, kind="conversion")
        ]
    # Keep one copy of each named metric, with an explicit primary first.
    unique_metrics: list[MetricSpec] = []
    seen: set[str] = set()
    for item in metric_list:
        if item.name not in seen:
            unique_metrics.append(item)
            seen.add(item.name)
    rows: list[dict[str, Any]] = []
    warning_list: list[str] = []
    for metric_spec in unique_metrics:
        pairs = _pairs(
            variants, control, spec.contrast_family if spec else "control", contrasts
        )
        family_size = max(1, len(pairs))
        interval_alpha = alpha / family_size if family_size > 1 else alpha
        metric_data = _aggregate_metric_data(
            data, metric_spec, variant_column, spec.analysis_unit if spec else None
        )
        values, denominators = _metric_values(metric_data, metric_spec)
        working = metric_data[[variant_column]].copy()
        working["_value"] = values
        working["_denominator"] = denominators
        working = working.loc[
            working[variant_column].isin(variants)
            & working["_value"].notna()
            & working["_denominator"].notna()
        ]
        summaries = {}
        for variant in variants:
            group = working.loc[working[variant_column].eq(variant)]
            summaries[variant] = (
                float(group["_value"].sum()),
                float(group["_denominator"].sum()),
                group["_value"].to_numpy(float),
            )
        raw_p = []
        local_rows = []
        for treatment, reference in pairs:
            first, second = summaries[treatment], summaries[reference]
            if metric_spec.kind == "conversion":
                estimate, lower, upper, p_value = _conversion_difference(
                    first[0], first[1], second[0], second[1], interval_alpha
                )
                treatment_value = first[0] / first[1] if first[1] else np.nan
                reference_value = second[0] / second[1] if second[1] else np.nan
                se = np.nan
            else:
                a, b = first[2], second[2]
                test = (
                    stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
                    if len(a) and len(b)
                    else None
                )
                treatment_value = float(np.mean(a)) if len(a) else np.nan
                reference_value = float(np.mean(b)) if len(b) else np.nan
                estimate = treatment_value - reference_value
                se = (
                    float(
                        np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))
                    )
                    if len(a) > 1 and len(b) > 1
                    else np.nan
                )
                df = (
                    float(test.df)
                    if test is not None and np.isfinite(test.df)
                    else np.nan
                )
                critical = (
                    float(stats.t.ppf(1 - interval_alpha / 2, df))
                    if np.isfinite(df)
                    else np.nan
                )
                lower, upper = estimate - critical * se, estimate + critical * se
                p_value = float(test.pvalue) if test is not None else np.nan
            raw_p.append(p_value)
            relative = (
                estimate / reference_value
                if np.isfinite(reference_value) and reference_value != 0
                else np.nan
            )
            local_rows.append(
                {
                    "metric": metric_spec.name,
                    "role": metric_spec.role,
                    "treatment": treatment,
                    "control": reference,
                    "estimate": estimate,
                    "treatment_value": treatment_value,
                    "control_value": reference_value,
                    "relative_effect": relative,
                    "lower": lower,
                    "upper": upper,
                    "std_error": se,
                    "p_value": p_value,
                    "n_treatment": (
                        first[1] if metric_spec.kind == "conversion" else len(first[2])
                    ),
                    "n_control": (
                        second[1]
                        if metric_spec.kind == "conversion"
                        else len(second[2])
                    ),
                    "interval_method": (
                        "newcombe_wilson_score"
                        if metric_spec.kind == "conversion"
                        else "welch_t"
                    ),
                    "interval_scope": (
                        "simultaneous" if family_size > 1 else "individual"
                    ),
                    "exploratory": bool(
                        metric_spec.exploratory or metric_spec.role == "exploratory"
                    ),
                }
            )
            if not np.isfinite(relative) and reference_value == 0:
                warning_list.append(
                    f"Relative effect is undefined for {metric_spec.name!r} because the control value is zero."
                )
        adjusted = _holm(raw_p)
        for row, adjusted_p in zip(local_rows, adjusted):
            row["p_adjusted"] = adjusted_p
            rows.append(row)
    table = pd.DataFrame(rows)
    if audit is not None:
        warning_list.extend(audit.warnings)
    elif "variant" not in data or data[variant_column].isna().any():
        warning_list.append("Some rows have no original assignment and were excluded.")
    primary_names = {
        item.name
        for item in unique_metrics
        if item.role == "primary" and not item.exploratory
    }
    primary = (
        table.loc[table["metric"].isin(primary_names)] if not table.empty else table
    )
    guardrails = table.loc[table["role"].eq("guardrail")] if not table.empty else table
    blocked = audit is not None and audit.status == "review_data"
    if blocked:
        decision, recommendation = (
            "review_data",
            "Review assignment, exposure, losses and observation windows before deciding.",
        )
    else:
        benefit = (
            0.0
            if minimum_benefit is None
            else _nonnegative("minimum_benefit", minimum_benefit)
        )
        # Evaluate the direction from the metric definitions rather than from a table string.
        metric_by_name = {item.name: item for item in unique_metrics}
        adopted = not primary.empty
        rejected = False
        for _, row in primary.iterrows():
            threshold = (
                metric_by_name[row["metric"]].minimum_benefit
                if minimum_benefit is None
                else benefit
            )
            if metric_by_name[row["metric"]].direction == "higher":
                adopted &= bool(row["lower"] > threshold and row["p_adjusted"] <= alpha)
                rejected |= bool(row["upper"] < threshold)
            else:
                adopted &= bool(
                    row["upper"] < -threshold and row["p_adjusted"] <= alpha
                )
                rejected |= bool(row["lower"] > -threshold)
        for _, row in guardrails.iterrows():
            metric_spec = metric_by_name[row["metric"]]
            margin = (
                metric_spec.harm_margin
                if metric_spec.harm_margin is not None
                else metric_spec.minimum_benefit
            )
            harmful = (
                row["upper"] > margin
                if metric_spec.direction == "lower"
                else row["lower"] < -margin
            )
            if harmful and row["p_adjusted"] <= alpha:
                rejected = True
                adopted = False
        if rejected:
            decision, recommendation = (
                "reject",
                "The planned effect or a protection metric shows evidence against adoption.",
            )
        elif adopted:
            decision, recommendation = (
                "adopt",
                "The primary benefit clears its practical margin and the protection metrics pass.",
            )
        else:
            decision, recommendation = (
                "inconclusive",
                "The fixed-horizon data do not yet clear the practical decision margins.",
            )
    if segments:
        segment_tables = []
        for segment_column in segments:
            if segment_column not in data:
                raise KeyError(segment_column)
            for value, segment_data in data.groupby(
                segment_column, dropna=False, observed=True
            ):
                segment_result = analyze_ab_test(
                    segment_data,
                    spec,
                    control=control,
                    variants=variants,
                    variant_column=variant_column,
                    outcome_column=outcome_column,
                    metric=metric,
                    metrics=metrics,
                    contrasts=contrasts,
                    audit=None,
                    alpha=alpha,
                    minimum_benefit=minimum_benefit,
                    segments=(),
                )
                segment_table = segment_result.contrasts.copy()
                segment_table.insert(0, "segment", f"{segment_column}={value}")
                segment_table["exploratory"] = True
                segment_tables.append(segment_table)
        if segment_tables:
            table = pd.concat([table, *segment_tables], ignore_index=True, sort=False)
            warning_list.append(
                "Segment analyses are exploratory because they were not part of the primary decision family."
            )
    return ABAnalysis(
        table,
        decision,
        recommendation,
        next(iter(primary_names), unique_metrics[0].name),
        audit,
        tuple(dict.fromkeys(warning_list)),
        {"alpha": alpha, "control": control, "original_assignment": True},
    )


analyze = analyze_ab_test


def aa_test(
    data: pd.DataFrame,
    *,
    variant_column: str = "variant",
    outcome_column: str = "outcome",
    kind: str = "conversion",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run a simple predeclared A/A check across assigned variants."""
    _check_kind(kind)
    groups = [
        group[outcome_column].dropna().to_numpy(float)
        for _, group in data.groupby(variant_column, observed=True)
        if len(group[outcome_column].dropna())
    ]
    if len(groups) < 2:
        raise ValueError("A/A test needs at least two variants with outcomes")
    if kind == "conversion":
        table = pd.crosstab(data[variant_column], data[outcome_column]).to_numpy()
        result = stats.chi2_contingency(table, correction=False)
    else:
        result = stats.f_oneway(*groups)
    return pd.DataFrame(
        [
            {
                "test": "aa_conversion" if kind == "conversion" else "aa_mean",
                "statistic": float(result.statistic),
                "p_value": float(result.pvalue),
                "alpha": alpha,
                "passed": bool(result.pvalue >= alpha),
            }
        ]
    )


run_aa_test = aa_test


def audit(
    assignment: pd.DataFrame, spec: ABTestSpec | ABPlan | None = None, **kwargs: Any
) -> ABAudit:
    """Short alias for :func:`audit_ab_test`."""
    return audit_ab_test(assignment, spec, **kwargs)


assign = assign_variants

__all__ = [
    "MetricSpec",
    "GuardrailMetric",
    "ABTestSpec",
    "ABSpec",
    "ABPlan",
    "ABIssue",
    "ABAudit",
    "ABAnalysis",
    "ABResult",
    "plan_ab_test",
    "plan_test",
    "assign_variants",
    "assign",
    "import_assignment",
    "record_exposure",
    "record_outcomes",
    "attach_exposure",
    "attach_outcomes",
    "audit_ab_test",
    "audit",
    "analyze_ab_test",
    "analyze",
    "aa_test",
    "run_aa_test",
]
