"""Shared validation and assignment-unit metadata for sequential analyses.

This module deliberately keeps validation separate from estimators.  Assignment tables
may contain repeated event rows for ratio metrics, but every row still has to resolve to
one original assignment.  Missing values are reported rather than filled in silently.
"""

from __future__ import annotations

import html as _html
import json
import math
import uuid
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from dataclasses import replace
from datetime import date, datetime, timezone
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence, cast

import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import quad
from scipy.special import betainc, betaincc
from scipy.stats import beta as beta_distribution

from doe4all.ab import ABPlan, ABTestSpec, GuardrailMetric, MetricSpec
from doe4all.analysis import (
    RSMResult,
    Target,
)
from doe4all.analysis import desirability as _fit_desirability
from doe4all.analysis import lack_of_fit as _fit_lack_of_fit
from doe4all.analysis import predict as _fit_predict
from doe4all.analysis import predict_interval as _fit_predict_interval
from doe4all.analysis import rsm_fit as _fit_rsm
from doe4all.analysis import steepest_path as _fit_steepest_path

_MISSING = object()


class PostTreatmentCovariateError(ValueError):
    """Raised when a declared history covariate is measured after treatment."""


@dataclass(frozen=True)
class ExploratoryStatus:
    """Scope metadata for results that cannot support a confirmatory claim.

    A result may still be useful for planning or investigation, but an exploratory
    result must not carry a controlled type-I-error or stopping-error claim.  The
    reasons are retained so reports can explain exactly which protocol constraint
    prevented confirmatory use.
    """

    status: str = "confirmatory"
    reasons: tuple[str, ...] = ()
    error_controlled: bool = True

    def __post_init__(self) -> None:
        if self.status not in {"confirmatory", "exploratory"}:
            raise ValueError("status must be 'confirmatory' or 'exploratory'")
        normalized = tuple(str(reason).strip() for reason in self.reasons)
        if any(not reason for reason in normalized):
            raise ValueError("exploratory reasons must be non-empty")
        if self.status == "confirmatory" and normalized:
            raise ValueError("confirmatory status cannot have exploratory reasons")
        if self.status == "exploratory" and not normalized:
            raise ValueError("exploratory status requires at least one reason")
        if self.status == "exploratory" and self.error_controlled:
            raise ValueError("exploratory status cannot claim controlled error")
        object.__setattr__(self, "reasons", normalized)
        object.__setattr__(self, "error_controlled", bool(self.error_controlled))

    @property
    def confirmatory(self) -> bool:
        """Whether the result may support the declared confirmatory claim."""
        return self.status == "confirmatory"

    @property
    def exploratory(self) -> bool:
        """Whether the result is explicitly outside the confirmatory scope."""
        return self.status == "exploratory"

    @property
    def limitations(self) -> tuple[str, ...]:
        """Reasons suitable for a report limitations section."""
        return self.reasons

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible scope metadata."""
        return {
            "status": self.status,
            "confirmatory": self.confirmatory,
            "exploratory": self.exploratory,
            "error_controlled": self.error_controlled,
            "reasons": list(self.reasons),
        }

    as_dict = to_dict


@dataclass(frozen=True)
class RatioMetricSpec:
    """Declaration for a ratio metric measured from event or unit rows.

    ``aggregation`` records the protocol declaration.  The implementation always
    aggregates numerator and denominator by the assignment unit before a ratio is
    formed; the declaration is retained in the returned metadata for auditability.
    """

    name: str
    numerator: str
    denominator: str
    aggregation: str = "unit"
    window_days: float = 7.0
    missing: str = "exclude"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ratio metric name must be non-empty")
        for field_name in ("numerator", "denominator"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty column name")
        if self.aggregation not in {"unit", "sum", "mean", "row"}:
            raise ValueError("aggregation must be 'unit', 'sum', 'mean' or 'row'")
        if not isinstance(self.window_days, Real) or not np.isfinite(self.window_days):
            raise ValueError("window_days must be finite")
        if float(self.window_days) <= 0:
            raise ValueError("window_days must be positive")
        if self.missing not in {"exclude", "failure"}:
            raise ValueError("missing must be 'exclude' or 'failure'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "aggregation": self.aggregation,
            "window_days": float(self.window_days),
            "missing": self.missing,
        }


# The shorter name is convenient in protocol declarations.
RatioMetric = RatioMetricSpec


@dataclass(frozen=True)
class RatioAggregation:
    """Assignment-unit representation of a ratio metric and its audit metadata."""

    data: pd.DataFrame
    metadata: Mapping[str, Any]

    @property
    def unit_data(self) -> pd.DataFrame:
        """Return the aggregated rows without exposing the stored frame for edits."""
        return self.data.copy()

    @property
    def aggregated(self) -> pd.DataFrame:
        """Alias for :attr:`unit_data` used by analysis callers."""
        return self.unit_data

    @property
    def by_variant(self) -> pd.DataFrame:
        """Return aggregate totals and contributing-unit counts by variant."""
        columns = [
            "variant",
            "numerator_total",
            "denominator_total",
            "ratio",
            "assignment_units",
            "excluded_units",
            "zero_denominator_units",
        ]
        return self.data.attrs.get("by_variant", pd.DataFrame(columns=columns)).copy()

    @property
    def zero_denominator_units(self) -> int:
        return int(self.metadata.get("zero_denominator_units", 0))

    @property
    def contributing_units(self) -> Mapping[str, int]:
        return dict(self.metadata.get("contributing_units_by_variant", {}))

    def to_dict(self) -> dict[str, Any]:
        result = _json_value(dict(self.metadata))
        result["data"] = _records(self.data)
        result["by_variant"] = _records(self.by_variant)
        return result


@dataclass(frozen=True)
class RatioMetricResult:
    """Assignment-unit ratio contrasts and delta-method uncertainty.

    ``aggregate_ratio_metric`` supplies one numerator/denominator pair per original
    assignment unit.  This result uses the ratio of group totals as the point
    estimate and estimates its variance from the assignment-unit influence values
    ``numerator - ratio * denominator``.  Event rows therefore cannot increase the
    effective sample size after they have been aggregated to the assignment unit.
    """

    aggregation: RatioAggregation
    contrasts: pd.DataFrame
    level: float = 0.95
    interval_method: str = "assignment_unit_delta_method"
    warnings: tuple[str, ...] = ()

    @property
    def effects(self) -> pd.DataFrame:
        """Return the ratio contrast table."""
        return self.contrasts.copy()

    @property
    def table(self) -> pd.DataFrame:
        """Alias for :attr:`contrasts`."""
        return self.effects

    @property
    def by_variant(self) -> pd.DataFrame:
        """Return numerator, denominator and unit totals by variant."""
        return self.aggregation.by_variant

    @property
    def estimate(self) -> float:
        """Return the sole absolute ratio contrast when one was requested."""
        if len(self.contrasts) != 1:
            return float("nan")
        return float(self.contrasts.iloc[0]["estimate"])

    @property
    def ratio_contrast(self) -> float:
        """Alias for the absolute ratio contrast estimate."""
        return self.estimate

    @property
    def absolute_contrast(self) -> float:
        """Explicit name for the treatment-minus-control ratio difference."""
        return self.estimate

    @property
    def ratio_effect(self) -> float:
        """Alias for the absolute ratio contrast estimate."""
        return self.estimate

    @property
    def standard_error(self) -> float:
        """Return the sole contrast standard error when one was requested."""
        if len(self.contrasts) != 1:
            return float("nan")
        return float(self.contrasts.iloc[0]["std_error"])

    @property
    def std_error(self) -> float:
        """Alias for :attr:`standard_error`."""
        return self.standard_error

    @property
    def uncertainty(self) -> float:
        """Return standard-error uncertainty for a single contrast."""
        return self.standard_error

    @property
    def variance(self) -> float:
        """Return contrast variance when one contrast was requested."""
        standard_error = self.standard_error
        return float(standard_error**2) if np.isfinite(standard_error) else float("nan")

    @property
    def n_treatment(self) -> int:
        """Return the treatment assignment-unit count for one contrast."""
        if len(self.contrasts) != 1:
            return 0
        return int(self.contrasts.iloc[0]["n_treatment"])

    @property
    def n_control(self) -> int:
        """Return the control assignment-unit count for one contrast."""
        if len(self.contrasts) != 1:
            return 0
        return int(self.contrasts.iloc[0]["n_control"])

    @property
    def lower(self) -> float:
        """Return the lower bound for one contrast."""
        return self.confidence_interval[0]

    @property
    def upper(self) -> float:
        """Return the upper bound for one contrast."""
        return self.confidence_interval[1]

    @property
    def unit_data(self) -> pd.DataFrame:
        """Return the aggregated assignment-unit observations."""
        return self.aggregation.unit_data

    @property
    def zero_denominator_rule(self) -> str:
        """Return the declared zero-denominator handling rule."""
        return str(self.aggregation.metadata.get("zero_denominator_rule", ""))

    @property
    def assignment_units(self) -> Mapping[str, int]:
        """Alias for the contributing assignment-unit counts."""
        return self.contributing_units

    @property
    def confidence_interval(self) -> tuple[float, float]:
        """Return the sole confidence interval, or ``(nan, nan)`` for many rows."""
        if len(self.contrasts) != 1:
            return (float("nan"), float("nan"))
        row = self.contrasts.iloc[0]
        return (float(row["lower"]), float(row["upper"]))

    @property
    def interval(self) -> tuple[float, float]:
        """Alias for :attr:`confidence_interval`."""
        return self.confidence_interval

    @property
    def numerator_totals(self) -> Mapping[str, float]:
        """Numerator totals for contributing units by variant."""
        return dict(self.aggregation.metadata.get("numerator_totals", {}))

    @property
    def denominator_totals(self) -> Mapping[str, float]:
        """Denominator totals for contributing units by variant."""
        return dict(self.aggregation.metadata.get("denominator_totals", {}))

    @property
    def contributing_units(self) -> Mapping[str, int]:
        """Number of assignment units used for each variant."""
        return self.aggregation.contributing_units

    @property
    def zero_denominator_units(self) -> int:
        """Number of assignment units affected by a zero denominator."""
        return self.aggregation.zero_denominator_units

    @property
    def zero_denominator_by_variant(self) -> Mapping[str, int]:
        """Zero-denominator counts keyed by variant."""
        return dict(self.aggregation.metadata.get("zero_denominator_by_variant", {}))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible ratio analysis report."""
        return {
            "contrasts": _records(self.contrasts),
            "by_variant": _records(self.by_variant),
            "aggregation": self.aggregation.to_dict(),
            "level": float(self.level),
            "interval_method": self.interval_method,
            "warnings": list(self.warnings),
        }

    as_dict = to_dict


# A descriptive alias for callers that use analysis rather than metric terminology.
RatioAnalysis = RatioMetricResult


@dataclass(frozen=True)
class PanelIssue:
    """A data-quality finding produced while validating an assignment panel."""

    code: str
    severity: str
    message: str
    affects: tuple[str, ...] = ()
    evidence: Mapping[str, Any] = dataclass_field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "affects": list(self.affects),
            "evidence": _json_value(dict(self.evidence)),
        }


@dataclass(frozen=True)
class AssignmentPanelValidation:
    """Validation result for assignment-unit identity and missing-data handling.

    ``unit_panel`` has one row per assigned unit.  It contains only validation masks,
    not imputed analysis values.  ``by_variant`` reports counts of unique assignment
    units, so repeated event rows cannot inflate missingness counts.
    """

    data: pd.DataFrame
    unit_panel: pd.DataFrame
    by_variant: pd.DataFrame
    unit_column: str
    variant_column: str
    history_columns: tuple[str, ...] = ()
    outcome_column: str | None = None
    missing_rule: str = "exclude"
    issues: tuple[PanelIssue, ...] = ()
    ratio_aggregation: RatioAggregation | None = None

    @property
    def status(self) -> str:
        return "review_data" if self.issues else "pass"

    @property
    def blockers(self) -> tuple[PanelIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "blocker")

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(issue.message for issue in self.issues)

    @property
    def missing_history_by_variant(self) -> pd.DataFrame:
        columns = ["variant", "assigned_units", "missing_history_units"]
        return self.by_variant.reindex(columns=columns).copy()

    @property
    def missing_outcome_by_variant(self) -> pd.DataFrame:
        columns = ["variant", "assigned_units", "missing_outcome_units"]
        return self.by_variant.reindex(columns=columns).copy()

    @property
    def missing_outcomes_by_variant(self) -> pd.DataFrame:
        return self.missing_outcome_by_variant

    @property
    def missing_history_count(self) -> int:
        return int(self.unit_panel.get("missing_history", pd.Series(dtype=bool)).sum())

    @property
    def missing_outcome_count(self) -> int:
        return int(self.unit_panel.get("missing_outcome", pd.Series(dtype=bool)).sum())

    @property
    def ratio_metadata(self) -> Mapping[str, Any]:
        if self.ratio_aggregation is None:
            return {}
        return dict(self.ratio_aggregation.metadata)

    @property
    def aggregated_ratio(self) -> pd.DataFrame | None:
        if self.ratio_aggregation is None:
            return None
        return self.ratio_aggregation.unit_data

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "unit_column": self.unit_column,
            "variant_column": self.variant_column,
            "history_columns": list(self.history_columns),
            "outcome_column": self.outcome_column,
            "missing_rule": self.missing_rule,
            "status": self.status,
            "by_variant": _records(self.by_variant),
            "unit_panel": _records(self.unit_panel),
            "issues": [issue.to_dict() for issue in self.issues],
        }
        if self.ratio_aggregation is not None:
            result["ratio_aggregation"] = self.ratio_aggregation.to_dict()
        return result


# A concise alias for callers that prefer the name used in the design document.
PanelValidation = AssignmentPanelValidation


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): _json_value(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value) and not isinstance(value, (list, tuple, dict)):
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    return value


def _column_names(value: str | Sequence[str] | None, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    values: tuple[str, ...]
    if isinstance(value, str):
        values = (value,)
    else:
        values = tuple(value)
    if any(not isinstance(item, str) or not item.strip() for item in values):
        raise ValueError(f"{label} must contain non-empty column names")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} must not contain duplicate columns")
    return values


def _require_column(data: pd.DataFrame, column: str, label: str) -> None:
    if column not in data.columns:
        raise KeyError(f"{label} column {column!r} is missing")


def _metric_value(metric: Any, name: str, default: Any = None) -> Any:
    if metric is None:
        return default
    if isinstance(metric, Mapping):
        return metric.get(name, default)
    return getattr(metric, name, default)


def _ratio_fields(
    metric: Any,
    numerator: str | None,
    denominator: str | None,
    missing: str | None,
) -> tuple[str, str, str, str, float | None]:
    metric_numerator = _metric_value(metric, "numerator")
    metric_denominator = _metric_value(metric, "denominator")
    numerator = numerator or metric_numerator
    denominator = denominator or metric_denominator
    if not isinstance(numerator, str) or not numerator.strip():
        raise ValueError("ratio metric requires a numerator column")
    if not isinstance(denominator, str) or not denominator.strip():
        raise ValueError("ratio metric requires a denominator column")
    resolved_missing = missing or _metric_value(metric, "missing", "exclude")
    if resolved_missing not in {"exclude", "failure"}:
        raise ValueError("missing must be 'exclude' or 'failure'")
    aggregation = _metric_value(metric, "aggregation", "unit")
    window_days = _metric_value(metric, "window_days")
    return numerator, denominator, str(resolved_missing), str(aggregation), window_days


def _normalise_timing(value: Any) -> str | None:
    if isinstance(value, (bool, np.bool_)):
        return "post" if bool(value) else "pre"
    if isinstance(value, str):
        normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
        if normalized in {
            "post",
            "post_treatment",
            "after_assignment",
            "after_exposure",
            "after_treatment",
        }:
            return "post"
        if normalized in {
            "pre",
            "pre_treatment",
            "before_assignment",
            "before_exposure",
        }:
            return "pre"
    return None


def _check_history_timing(
    data: pd.DataFrame,
    history_columns: Sequence[str],
    *,
    post_treatment_covariates: Sequence[str],
    covariate_timing: Mapping[str, Any] | None,
    history_time_columns: Mapping[str, str] | None,
    assignment_time_column: str | None,
    exposure_time_column: str | None,
    metric_name: str,
) -> None:
    explicit_post = set(post_treatment_covariates)
    timing = covariate_timing or {}
    for column in history_columns:
        is_post = column in explicit_post
        declared = _normalise_timing(timing.get(column))
        if declared == "post":
            is_post = True
        if is_post:
            raise PostTreatmentCovariateError(
                f"Pre-treatment history column {column!r} is post-treatment; "
                f"it affects metric {metric_name!r}."
            )

    if not history_time_columns:
        return
    for history_column, time_column in history_time_columns.items():
        if history_column not in history_columns:
            continue
        _require_column(data, time_column, "history timestamp")
        history_time = pd.to_datetime(data[time_column], errors="coerce")
        reference_columns = [
            column
            for column in (assignment_time_column, exposure_time_column)
            if column and column in data.columns
        ]
        for reference_column in reference_columns:
            reference = pd.to_datetime(data[reference_column], errors="coerce")
            after = (
                history_time.notna() & reference.notna() & (history_time > reference)
            )
            if bool(after.any()):
                raise PostTreatmentCovariateError(
                    f"Pre-treatment history column {history_column!r} is recorded "
                    f"after {reference_column!r}; it affects metric {metric_name!r}."
                )


def _validate_missing_rule(missing: str) -> str:
    if missing not in {"exclude", "failure"}:
        raise ValueError("missing must be 'exclude' or 'failure'")
    return missing


def _unit_assignment_frame(
    data: pd.DataFrame, unit_column: str, variant_column: str
) -> pd.DataFrame:
    assigned = data.loc[
        data[variant_column].notna(), [unit_column, variant_column]
    ].copy()
    if assigned.empty:
        raise ValueError("assignment panel contains no assigned units")
    conflicts = assigned.groupby(unit_column, dropna=False)[variant_column].nunique()
    if bool((conflicts > 1).any()):
        units = conflicts.index[conflicts > 1].tolist()
        raise ValueError(
            f"assignment unit {units[0]!r} is assigned to more than one variant"
        )
    return assigned.drop_duplicates().reset_index(drop=True)


def _unit_missing_mask(
    data: pd.DataFrame,
    unit_column: str,
    variant_column: str,
    columns: Sequence[str],
) -> pd.Series:
    if not columns:
        return pd.Series(False, index=data[unit_column].drop_duplicates().index)
    rows: list[tuple[Any, bool]] = []
    assigned = data.loc[data[variant_column].notna()]
    for unit, group in assigned.groupby(unit_column, dropna=False, sort=False):
        missing = any(not bool(group[column].notna().any()) for column in columns)
        rows.append((unit, missing))
    return pd.Series(dict(rows), dtype=bool)


def aggregate_ratio_metric(
    data: pd.DataFrame,
    metric: Any = None,
    *,
    numerator: str | None = None,
    denominator: str | None = None,
    assignment_unit: str = "unit_id",
    unit: str | None = None,
    variant_column: str = "variant",
    variant: str | None = None,
    missing: str | None = None,
) -> RatioAggregation:
    """Aggregate a ratio metric by assignment unit before calculating totals.

    The returned ``data`` contains one row per ``assignment_unit`` and variant.  A
    zero denominator is never silently discarded: it is counted and either excluded
    or retained as a zero-valued failure according to ``missing``.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if unit is not None:
        assignment_unit = unit
    if variant is not None:
        variant_column = variant
    numerator, denominator, missing, aggregation, window_days = _ratio_fields(
        metric, numerator, denominator, missing
    )
    for column in (assignment_unit, variant_column, numerator, denominator):
        _require_column(data, column, "ratio metric")
    if data[assignment_unit].isna().any():
        raise ValueError(f"{assignment_unit} must not contain missing identifiers")

    assigned = data.loc[data[variant_column].notna()].copy()
    conflicts = assigned.groupby(assignment_unit, dropna=False)[
        variant_column
    ].nunique()
    if bool((conflicts > 1).any()):
        units = conflicts.index[conflicts > 1].tolist()
        raise ValueError(
            f"assignment unit {units[0]!r} is assigned to more than one variant"
        )
    assigned[numerator] = pd.to_numeric(assigned[numerator], errors="coerce")
    assigned[denominator] = pd.to_numeric(assigned[denominator], errors="coerce")
    for column, label in ((numerator, "numerator"), (denominator, "denominator")):
        values = assigned[column].dropna().to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"ratio {label} values must be finite when present")
    denominator_values = assigned[denominator].dropna()
    if bool(denominator_values.lt(0).any()):
        raise ValueError("ratio denominator values must be non-negative")
    grouped = (
        assigned.groupby(
            [assignment_unit, variant_column], dropna=False, observed=True
        )[[numerator, denominator]]
        .agg("sum", min_count=1)
        .reset_index()
    )
    missing_rows = grouped[[numerator, denominator]].isna().any(axis=1)
    zero_denominator = grouped[denominator].eq(0)
    if missing == "failure":
        grouped[numerator] = grouped[numerator].fillna(0.0)
        grouped[denominator] = grouped[denominator].fillna(0.0)
    grouped["missing_observation"] = missing_rows.to_numpy(bool)
    grouped["zero_denominator"] = zero_denominator.to_numpy(bool)
    grouped["included"] = (
        pd.Series(True, index=grouped.index)
        if missing == "failure"
        else (~grouped["missing_observation"] & ~grouped["zero_denominator"])
    )
    grouped["ratio"] = np.where(
        grouped[denominator].gt(0),
        grouped[numerator] / grouped[denominator],
        0.0 if missing == "failure" else np.nan,
    )
    included = grouped.loc[grouped["included"]]
    by_variant_rows: list[dict[str, Any]] = []
    for value, group in grouped.groupby(variant_column, observed=True, dropna=False):
        contributing = group.loc[group["included"]]
        denominator_total = float(contributing[denominator].sum())
        numerator_total = float(contributing[numerator].sum())
        by_variant_rows.append(
            {
                "variant": value,
                "numerator_total": numerator_total,
                "denominator_total": denominator_total,
                "ratio": (
                    numerator_total / denominator_total
                    if denominator_total > 0
                    else np.nan
                ),
                "assignment_units": int(len(contributing)),
                "excluded_units": int((~group["included"]).sum()),
                "zero_denominator_units": int(group["zero_denominator"].sum()),
            }
        )
    by_variant = pd.DataFrame(by_variant_rows)
    grouped.attrs["by_variant"] = by_variant
    zero_by_variant = {
        str(value): int(group["zero_denominator"].sum())
        for value, group in grouped.groupby(variant_column, observed=True, dropna=False)
    }
    missing_by_variant = {
        str(value): int(group["missing_observation"].sum())
        for value, group in grouped.groupby(variant_column, observed=True, dropna=False)
    }
    contributing_by_variant = {
        str(row["variant"]): int(row["assignment_units"])
        for row in by_variant.to_dict(orient="records")
    }
    metadata: dict[str, Any] = {
        "metric": _metric_value(metric, "name", "ratio"),
        "numerator": numerator,
        "denominator": denominator,
        "aggregation": aggregation,
        "aggregation_rule": "sum numerator and denominator by assignment unit",
        "assignment_unit": assignment_unit,
        "variant_column": variant_column,
        "window_days": window_days,
        "missing": missing,
        "zero_denominator_rule": (
            "count_as_failure" if missing == "failure" else "exclude"
        ),
        "uncertainty_unit": assignment_unit,
        "event_rows": int(len(data)),
        "assignment_units": int(grouped[assignment_unit].nunique()),
        "contributing_units": int(len(included)),
        "contributing_units_by_variant": contributing_by_variant,
        "zero_denominator_units": int(grouped["zero_denominator"].sum()),
        "zero_denominator_by_variant": zero_by_variant,
        "missing_units": int(grouped["missing_observation"].sum()),
        "missing_by_variant": missing_by_variant,
        "numerator_totals": {
            str(row["variant"]): float(row["numerator_total"])
            for row in by_variant.to_dict(orient="records")
        },
        "denominator_totals": {
            str(row["variant"]): float(row["denominator_total"])
            for row in by_variant.to_dict(orient="records")
        },
    }
    return RatioAggregation(grouped, metadata)


# Alias used by callers that want to make the unit-level operation explicit.
aggregate_ratio_metric_data = aggregate_ratio_metric


def _ratio_group_statistics(
    frame: pd.DataFrame,
    variant_column: str,
    value: Any,
) -> dict[str, Any]:
    """Calculate a ratio-of-totals and its assignment-unit variance component."""
    group = frame.loc[frame[variant_column].eq(value) & frame["included"]].copy()
    numerator = group["__ratio_numerator"].to_numpy(float)
    denominator = group["__ratio_denominator"].to_numpy(float)
    n_units = int(len(group))
    numerator_total = float(numerator.sum())
    denominator_total = float(denominator.sum())
    ratio = (
        numerator_total / denominator_total if denominator_total > 0 else float("nan")
    )
    variance = float("nan")
    if n_units > 1 and np.isfinite(ratio):
        mean_denominator = float(np.mean(denominator))
        if mean_denominator > 0:
            influence = numerator - ratio * denominator
            variance = float(
                np.var(influence, ddof=1) / (n_units * mean_denominator**2)
            )
    return {
        "ratio": ratio,
        "numerator_total": numerator_total,
        "denominator_total": denominator_total,
        "assignment_units": n_units,
        "variance": variance,
        "zero_denominator_units": int(group["zero_denominator"].sum()),
        "missing_units": int(group["missing_observation"].sum()),
    }


def analyze_ratio_metric(
    data: pd.DataFrame,
    metric: Any = None,
    *,
    control: Any | None = None,
    treatment: Any | None = None,
    variants: Sequence[Any] | None = None,
    contrasts: Sequence[tuple[Any, Any]] = (),
    numerator: str | None = None,
    denominator: str | None = None,
    assignment_unit: str = "unit_id",
    unit: str | None = None,
    variant_column: str = "variant",
    variant: str | None = None,
    missing: str | None = None,
    level: float = 0.95,
) -> RatioMetricResult:
    """Analyze a ratio metric using assignment units as the uncertainty units.

    Numerator and denominator values are first summed within each assignment unit.
    Each requested variant ratio is then the ratio of those assignment-unit totals.
    The contrast is an absolute treatment-minus-control ratio difference.  Its
    standard error uses the delta method on assignment-unit influence values, not
    event-row counts, so event and equivalent pre-aggregated representations have
    the same point estimate and uncertainty.

    ``missing='exclude'`` removes units with a missing value or zero denominator.
    ``missing='failure'`` retains those units as zero-valued ratio failures for
    uncertainty calculations.  The affected counts remain in the result and in the
    underlying aggregation metadata.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if isinstance(level, bool) or not isinstance(level, Real):
        raise TypeError("level must be a real number")
    level = float(level)
    if not np.isfinite(level) or not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if unit is not None:
        assignment_unit = unit
    if variant is not None:
        variant_column = variant

    aggregation = aggregate_ratio_metric(
        data,
        metric,
        numerator=numerator,
        denominator=denominator,
        assignment_unit=assignment_unit,
        variant_column=variant_column,
        missing=missing,
    )
    frame = aggregation.unit_data
    frame["__ratio_numerator"] = pd.to_numeric(
        frame[_ratio_fields(metric, numerator, denominator, missing)[0]],
        errors="coerce",
    )
    frame["__ratio_denominator"] = pd.to_numeric(
        frame[_ratio_fields(metric, numerator, denominator, missing)[1]],
        errors="coerce",
    )
    observed = tuple(frame[variant_column].drop_duplicates().tolist())
    available = set(observed)
    if not observed:
        raise ValueError("ratio metric contains no assigned variants")
    if variants is None:
        selected_variants = observed
    else:
        selected_variants = tuple(variants)
        if not selected_variants:
            raise ValueError("variants must contain at least one variant")
        unknown = [value for value in selected_variants if value not in available]
        if unknown:
            raise ValueError(f"variant {unknown[0]!r} is not present in the data")
    if control is None:
        raise TypeError("control is required")
    if control not in available:
        raise ValueError(f"control variant {control!r} is not present in the data")
    if control not in selected_variants:
        selected_variants = (control, *selected_variants)
    if treatment is not None and treatment not in available:
        raise ValueError(f"treatment variant {treatment!r} is not present in the data")

    if contrasts:
        if treatment is not None:
            raise ValueError("provide contrasts or treatment, not both")
        pairs = tuple((left, right) for left, right in contrasts)
    elif treatment is not None:
        pairs = ((treatment, control),)
    else:
        pairs = tuple(
            (value, control) for value in selected_variants if value != control
        )
    if not pairs:
        raise ValueError("at least one treatment-versus-control contrast is required")
    for left, right in pairs:
        if left not in available or right not in available:
            missing_variant = left if left not in available else right
            raise ValueError(f"variant {missing_variant!r} is not present in the data")
        if left == right:
            raise ValueError("ratio contrast variants must be different")

    summaries = {
        value: _ratio_group_statistics(frame, variant_column, value)
        for value in set(value for pair in pairs for value in pair)
    }
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    if aggregation.zero_denominator_units:
        warnings.append(
            "Some assignment units have a zero ratio denominator; the declared "
            f"{aggregation.metadata['zero_denominator_rule']} rule was applied."
        )
    for treatment_value, control_value in pairs:
        treatment_summary = summaries[treatment_value]
        control_summary = summaries[control_value]
        treatment_variance = treatment_summary["variance"]
        control_variance = control_summary["variance"]
        variance_values = (treatment_variance, control_variance)
        if all(np.isfinite(value) for value in variance_values):
            variance_sum = treatment_variance + control_variance
            standard_error = float(np.sqrt(max(variance_sum, 0.0)))
            if variance_sum == 0:
                degrees_of_freedom = float("inf")
            else:
                terms = []
                for variance, summary in zip(
                    variance_values, (treatment_summary, control_summary)
                ):
                    n_units = summary["assignment_units"]
                    terms.append(
                        variance**2 / (n_units - 1) if n_units > 1 else float("nan")
                    )
                degrees_of_freedom = (
                    float(variance_sum**2 / sum(terms))
                    if all(np.isfinite(term) for term in terms) and sum(terms) > 0
                    else float("nan")
                )
        else:
            standard_error = float("nan")
            degrees_of_freedom = float("nan")
        estimate = treatment_summary["ratio"] - control_summary["ratio"]
        if np.isfinite(standard_error):
            if standard_error == 0:
                critical = float(stats.norm.ppf(1 - (1 - level) / 2))
            elif np.isfinite(degrees_of_freedom):
                critical = float(stats.t.ppf(1 - (1 - level) / 2, degrees_of_freedom))
            else:
                critical = float(stats.norm.ppf(1 - (1 - level) / 2))
            lower = float(estimate - critical * standard_error)
            upper = float(estimate + critical * standard_error)
        else:
            lower = float("nan")
            upper = float("nan")
            warnings.append(
                f"Uncertainty is unavailable for contrast {treatment_value!r} "
                f"versus {control_value!r}; each variant needs at least two "
                "contributing assignment units with a positive denominator total."
            )
        rows.append(
            {
                "treatment": treatment_value,
                "control": control_value,
                "estimate": float(estimate),
                "treatment_value": treatment_summary["ratio"],
                "control_value": control_summary["ratio"],
                "numerator_treatment": treatment_summary["numerator_total"],
                "denominator_treatment": treatment_summary["denominator_total"],
                "numerator_control": control_summary["numerator_total"],
                "denominator_control": control_summary["denominator_total"],
                "n_treatment": treatment_summary["assignment_units"],
                "n_control": control_summary["assignment_units"],
                "std_error": standard_error,
                "uncertainty_unit": assignment_unit,
                "degrees_of_freedom": degrees_of_freedom,
                "lower": lower,
                "upper": upper,
                "level": level,
                "interval_method": "assignment_unit_delta_method",
                "zero_denominator_treatment": treatment_summary[
                    "zero_denominator_units"
                ],
                "zero_denominator_control": control_summary["zero_denominator_units"],
                "missing_treatment": treatment_summary["missing_units"],
                "missing_control": control_summary["missing_units"],
            }
        )
    return RatioMetricResult(
        aggregation=aggregation,
        contrasts=pd.DataFrame(rows),
        level=level,
        warnings=tuple(dict.fromkeys(warnings)),
    )


# Common names for callers using either analysis- or metric-oriented terminology.
ratio_metric_analysis = analyze_ratio_metric
analyze_ratio = analyze_ratio_metric


def validate_assignment_panel(
    data: pd.DataFrame,
    *,
    assignment_unit: str = "unit_id",
    unit: str | None = None,
    variant_column: str = "variant",
    variant: str | None = None,
    history: str | Sequence[str] | None = None,
    pre_treatment_history: str | Sequence[str] | None = None,
    outcome: str | None = None,
    missing: str | None = None,
    ratio_metric: Any = None,
    numerator: str | None = None,
    denominator: str | None = None,
    post_treatment_covariates: Sequence[str] = (),
    post_treatment: Sequence[str] = (),
    covariate_timing: Mapping[str, Any] | None = None,
    history_time_columns: Mapping[str, str] | None = None,
    assignment_time_column: str | None = "assigned_at",
    exposure_time_column: str | None = "exposed_at",
    metric_name: str | None = None,
) -> AssignmentPanelValidation:
    """Validate an assignment-unit panel and report missingness by variant.

    Repeated rows are accepted because ratio metrics can arrive as event tables.  A
    unit may not have conflicting original assignments.  History and outcome values
    remain missing under the declared rule; this function never imputes them.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if unit is not None:
        assignment_unit = unit
    if variant is not None:
        variant_column = variant
    if missing is None:
        missing = (
            _metric_value(ratio_metric, "missing", "exclude")
            if ratio_metric is not None
            else "exclude"
        )
    _validate_missing_rule(missing)
    _require_column(data, assignment_unit, "assignment unit")
    _require_column(data, variant_column, "variant")
    if data[assignment_unit].isna().any():
        raise ValueError(f"{assignment_unit} must not contain missing identifiers")
    history_columns = _column_names(
        pre_treatment_history if pre_treatment_history is not None else history,
        "pre_treatment_history",
    )
    if (
        history is not None
        and pre_treatment_history is not None
        and _column_names(history, "history") != history_columns
    ):
        raise ValueError("history and pre_treatment_history must agree")
    for column in history_columns:
        _require_column(data, column, "pre-treatment history")
    explicit_post = tuple(
        dict.fromkeys(
            _column_names(post_treatment_covariates, "post_treatment_covariates")
            + _column_names(post_treatment, "post_treatment")
        )
    )
    _check_history_timing(
        data,
        history_columns,
        post_treatment_covariates=explicit_post,
        covariate_timing=covariate_timing,
        history_time_columns=history_time_columns,
        assignment_time_column=assignment_time_column,
        exposure_time_column=exposure_time_column,
        metric_name=metric_name or outcome or "outcome",
    )
    if outcome is not None:
        _require_column(data, outcome, "outcome")
    assigned = _unit_assignment_frame(data, assignment_unit, variant_column)
    history_missing = _unit_missing_mask(
        data, assignment_unit, variant_column, history_columns
    )
    outcome_columns = (outcome,) if outcome is not None else ()
    outcome_missing = _unit_missing_mask(
        data, assignment_unit, variant_column, outcome_columns
    )
    unit_panel = assigned.copy()
    unit_panel["missing_history"] = [
        bool(history_missing.get(unit_value, False))
        for unit_value in unit_panel[assignment_unit]
    ]
    unit_panel["missing_outcome"] = [
        bool(outcome_missing.get(unit_value, False))
        for unit_value in unit_panel[assignment_unit]
    ]
    by_variant_rows: list[dict[str, Any]] = []
    for value, group in unit_panel.groupby(variant_column, observed=True, dropna=False):
        by_variant_rows.append(
            {
                "variant": value,
                "assigned_units": int(len(group)),
                "missing_history_units": int(group["missing_history"].sum()),
                "missing_outcome_units": int(group["missing_outcome"].sum()),
            }
        )
    by_variant = pd.DataFrame(by_variant_rows)
    issues: list[PanelIssue] = []
    if bool(unit_panel["missing_history"].any()):
        issues.append(
            PanelIssue(
                "missing_pre_treatment_history",
                "warning",
                "Pre-treatment history is missing for some assignment units; "
                "units are retained under the declared missing-data rule.",
                tuple(history_columns),
                {
                    "units": int(unit_panel["missing_history"].sum()),
                    "missing_rule": missing,
                    "by_variant": by_variant.set_index("variant")
                    .get("missing_history_units", pd.Series(dtype=int))
                    .to_dict(),
                },
            )
        )
    if bool(unit_panel["missing_outcome"].any()):
        affects = (outcome,) if outcome is not None else ()
        issues.append(
            PanelIssue(
                "missing_outcome",
                "warning",
                "Outcome is missing for some assignment units; units are retained "
                "under the declared missing-data rule.",
                affects,
                {
                    "units": int(unit_panel["missing_outcome"].sum()),
                    "missing_rule": missing,
                },
            )
        )
    ratio_aggregation = None
    if ratio_metric is not None or numerator is not None or denominator is not None:
        ratio_aggregation = aggregate_ratio_metric(
            data,
            ratio_metric,
            numerator=numerator,
            denominator=denominator,
            assignment_unit=assignment_unit,
            variant_column=variant_column,
            missing=missing,
        )
        if ratio_aggregation.zero_denominator_units:
            issues.append(
                PanelIssue(
                    "zero_ratio_denominator",
                    "warning",
                    "Some assignment units have a zero ratio denominator; the "
                    "declared missing-data rule was applied.",
                    (str(_metric_value(ratio_metric, "denominator", denominator)),),
                    {
                        "units": ratio_aggregation.zero_denominator_units,
                        "missing_rule": missing,
                        "by_variant": ratio_aggregation.metadata[
                            "zero_denominator_by_variant"
                        ],
                    },
                )
            )
    return AssignmentPanelValidation(
        data=data.copy(),
        unit_panel=unit_panel,
        by_variant=by_variant,
        unit_column=assignment_unit,
        variant_column=variant_column,
        history_columns=history_columns,
        outcome_column=outcome,
        missing_rule=missing,
        issues=tuple(issues),
        ratio_aggregation=ratio_aggregation,
    )


validate_assignment_unit_panel = validate_assignment_panel
validate_panel = validate_assignment_panel

_PROTOCOL_OPTIONS = {"fixed", "precision", "monitoring", "bayesian"}
_PROTOCOL_UNSET = object()
_PROTOCOL_AB_FIELDS = {
    "variants",
    "control",
    "allocation",
    "assignment_unit",
    "analysis_unit",
    "eligibility",
    "baseline_rate",
    "baseline_sd",
    "minimum_detectable_effect",
    "power",
    "alpha",
    "contrast_family",
    "eligible_traffic_per_day",
    "observation_window_days",
    "additional_observation_window_days",
    "metrics",
    "experiment_id",
    "prespecified_contrasts",
}


def _protocol_text(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a non-empty string")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _protocol_metric_dict(metric: Any) -> dict[str, Any]:
    if not hasattr(metric, "to_dict"):
        raise TypeError("metric declarations must provide to_dict()")
    value = metric.to_dict()
    if not isinstance(value, Mapping):
        raise TypeError("metric to_dict() must return a mapping")
    return dict(value)


def _protocol_validate_metric(metric: MetricSpec) -> None:
    if not isinstance(metric, MetricSpec):
        raise TypeError("primary and guardrail declarations must be MetricSpec objects")
    _protocol_text("metric.name", metric.name)
    _protocol_text("metric.response", metric.response)
    if not isinstance(metric.window_days, Real) or not np.isfinite(
        float(metric.window_days)
    ):
        raise ValueError(f"metric {metric.name!r} window_days must be finite")
    if float(metric.window_days) <= 0:
        raise ValueError(f"metric {metric.name!r} window_days must be positive")


def _protocol_unique_metrics(metrics: Sequence[MetricSpec]) -> tuple[MetricSpec, ...]:
    result: list[MetricSpec] = []
    by_name: dict[str, MetricSpec] = {}
    for metric in metrics:
        _protocol_validate_metric(metric)
        previous = by_name.get(metric.name)
        if previous is not None:
            if _protocol_metric_dict(previous) != _protocol_metric_dict(metric):
                raise ValueError(
                    f"metric name {metric.name!r} has conflicting declarations"
                )
            continue
        by_name[metric.name] = metric
        result.append(metric)
    return tuple(result)


def _protocol_ratio(value: Any) -> RatioMetricSpec | MetricSpec:
    if isinstance(value, RatioMetricSpec):
        return value
    if isinstance(value, MetricSpec):
        if value.kind != "ratio":
            raise ValueError(
                f"ratio_metrics entry {value.name!r} must have kind='ratio'"
            )
        return value
    raise TypeError(
        "ratio_metrics must contain RatioMetricSpec or ratio MetricSpec objects"
    )


@dataclass(frozen=True, init=False)
class SequentialProtocol:
    """Validated declarations for one fixed-horizon or sequential A/B option.

    The fixed-horizon ``ABTestSpec`` remains the assignment and estimand authority.
    ``option`` defaults to ``"fixed"`` and is recorded canonically as one of
    ``fixed``, ``precision``, ``monitoring`` or ``bayesian``.  This class only
    validates and serializes declarations; estimators consume it in later layers.
    """

    ab_spec: ABTestSpec
    option: str
    primary_metric: MetricSpec
    guardrails: tuple[MetricSpec, ...]
    pre_treatment_history: tuple[str, ...]
    ratio_metrics: tuple[Any, ...]
    analysis_aggregation: str | None
    missing_data: str | None
    review_schedule: tuple[float, ...]
    spending_method: str | None
    boundary_type: str | None
    priors: Mapping[str, tuple[float, float]]
    practical_threshold: float | None
    losses: Mapping[str, float]
    calibration_id: str | None
    calibration_result: Any

    def __init__(
        self,
        ab_spec: ABTestSpec | ABPlan | None = None,
        *,
        variants: Sequence[str] | None = None,
        control: str | None = None,
        allocation: Mapping[str, float] | None | object = _PROTOCOL_UNSET,
        assignment_unit: str | object = _PROTOCOL_UNSET,
        analysis_unit: str | None | object = _PROTOCOL_UNSET,
        eligibility: str | None = None,
        baseline_rate: float | None = None,
        baseline_sd: float | None = None,
        minimum_detectable_effect: float | None = None,
        power: float = 0.8,
        alpha: float = 0.05,
        contrast_family: str = "control",
        eligible_traffic_per_day: float | None = None,
        observation_window_days: float = 7.0,
        additional_observation_window_days: float = 0.0,
        experiment_id: str = "experiment",
        prespecified_contrasts: Sequence[tuple[str, str]] = (),
        option: str = "fixed",
        primary_metric: MetricSpec | None = None,
        metrics: Sequence[MetricSpec] = (),
        guardrails: Sequence[MetricSpec] = (),
        pre_treatment_history: str | Sequence[str] | None = None,
        ratio_metrics: Sequence[Any] | Mapping[str, Any] = (),
        analysis_aggregation: str | None = None,
        missing_data: str | None = None,
        review_schedule: Sequence[float] = (),
        spending_method: str | None = None,
        boundary_type: str | None = None,
        priors: Mapping[str, Sequence[float]] | None = None,
        practical_threshold: float | None = None,
        losses: Mapping[str, float] | None = None,
        calibration_id: str | None = None,
        calibration_result: Any = None,
    ) -> None:
        if isinstance(ab_spec, ABPlan):
            ab_spec = ab_spec.spec
        if ab_spec is None:
            if variants is None or control is None:
                raise TypeError("variants and control are required")
            if allocation is _PROTOCOL_UNSET or allocation is None:
                raise ValueError(
                    "allocation must be declared for a confirmatory protocol"
                )
            if assignment_unit is _PROTOCOL_UNSET:
                raise ValueError(
                    "assignment_unit must be declared for a confirmatory protocol"
                )
            if analysis_unit is _PROTOCOL_UNSET:
                raise ValueError(
                    "analysis_unit must be declared for a confirmatory protocol"
                )
            ab_spec = ABTestSpec(
                variants=variants,
                control=control,
                allocation=cast(Mapping[str, float], allocation),
                assignment_unit=_protocol_text("assignment_unit", assignment_unit),
                analysis_unit=_protocol_text("analysis_unit", analysis_unit),
                eligibility=eligibility,
                baseline_rate=baseline_rate,
                baseline_sd=baseline_sd,
                minimum_detectable_effect=minimum_detectable_effect,
                power=power,
                alpha=alpha,
                contrast_family=contrast_family,
                eligible_traffic_per_day=eligible_traffic_per_day,
                observation_window_days=observation_window_days,
                additional_observation_window_days=additional_observation_window_days,
                metrics=(),
                experiment_id=experiment_id,
                prespecified_contrasts=prespecified_contrasts,
            )
        elif not isinstance(ab_spec, ABTestSpec):
            raise TypeError("ab_spec must be an ABTestSpec or ABPlan")
        elif any(
            value is not None for value in (variants, control, eligibility)
        ) or any(
            value is not _PROTOCOL_UNSET
            for value in (allocation, assignment_unit, analysis_unit)
        ):
            raise ValueError("do not pass fixed-horizon fields with ab_spec")

        _protocol_text("assignment_unit", ab_spec.assignment_unit)
        _protocol_text("analysis_unit", ab_spec.analysis_unit)
        if ab_spec.contrast_family not in {"control", "all"}:
            raise ValueError("contrast_family must be 'control' or 'all'")
        option_name = _protocol_text("option", option).lower()
        if option_name not in _PROTOCOL_OPTIONS:
            raise ValueError(
                "option must be one of bayesian, fixed, monitoring, precision"
            )

        declared = list(ab_spec.metrics)
        declared.extend(metrics)
        normalized: list[MetricSpec] = []
        for metric in declared:
            _protocol_validate_metric(metric)
            normalized.append(metric)
        for metric in guardrails:
            _protocol_validate_metric(metric)
            normalized.append(
                metric
                if metric.role == "guardrail"
                else replace(metric, role="guardrail")
            )
        if primary_metric is not None:
            _protocol_validate_metric(primary_metric)
            if primary_metric.role != "primary" or primary_metric.exploratory:
                raise ValueError(
                    "primary_metric must be a non-exploratory primary metric"
                )
            normalized.append(primary_metric)

        unique = _protocol_unique_metrics(normalized)
        candidates = [
            metric
            for metric in unique
            if metric.role == "primary" and not metric.exploratory
        ]
        if primary_metric is not None:
            selected = primary_metric
        elif len(candidates) == 1:
            selected = candidates[0]
        elif not candidates:
            raise ValueError(
                "primary_metric must be declared for a confirmatory protocol"
            )
        else:
            raise ValueError(
                "exactly one non-exploratory primary_metric must be declared"
            )
        _protocol_validate_metric(selected)
        unique = _protocol_unique_metrics((*unique, selected))

        history_values = (
            ()
            if pre_treatment_history is None
            else (
                (pre_treatment_history,)
                if isinstance(pre_treatment_history, str)
                else tuple(pre_treatment_history)
            )
        )
        if any(
            not isinstance(value, str) or not value.strip() for value in history_values
        ):
            raise ValueError(
                "pre_treatment_history must contain non-empty column names"
            )
        if len(set(history_values)) != len(history_values):
            raise ValueError("pre_treatment_history must not contain duplicates")

        if analysis_aggregation is not None:
            _protocol_text("analysis_aggregation", analysis_aggregation)
        if (
            ab_spec.assignment_unit != ab_spec.analysis_unit
            and analysis_aggregation is None
        ):
            raise ValueError(
                "analysis_aggregation must be declared when analysis_unit differs from assignment_unit"
            )

        ratios = (
            list(ratio_metrics.values())
            if isinstance(ratio_metrics, Mapping)
            else list(ratio_metrics)
        )
        ratio_values = tuple(_protocol_ratio(value) for value in ratios)
        ratio_values += tuple(metric for metric in unique if metric.kind == "ratio")
        ratio_by_name: dict[str, Any] = {}
        for ratio in ratio_values:
            name = _protocol_text("ratio metric name", ratio.name)
            if name in ratio_by_name and _protocol_metric_dict(
                ratio_by_name[name]
            ) != _protocol_metric_dict(ratio):
                raise ValueError(
                    f"ratio metric name {name!r} has conflicting declarations"
                )
            ratio_by_name[name] = ratio

        schedule = tuple(float(value) for value in review_schedule)
        if (
            len(set(schedule)) != len(schedule)
            or any(not np.isfinite(value) or not 0 < value <= 1 for value in schedule)
            or any(right <= left for left, right in zip(schedule, schedule[1:]))
        ):
            raise ValueError(
                "review_schedule must be strictly increasing values in (0, 1]"
            )
        if missing_data is not None:
            _protocol_text("missing_data", missing_data)
        if spending_method is not None:
            _protocol_text("spending_method", spending_method)
        if boundary_type is not None:
            _protocol_text("boundary_type", boundary_type)
        if calibration_id is not None:
            _protocol_text("calibration_id", calibration_id)

        ordered = [selected]
        ordered.extend(metric for metric in unique if metric.name != selected.name)
        rebuilt = replace(ab_spec, metrics=tuple(ordered))
        object.__setattr__(self, "ab_spec", rebuilt)
        object.__setattr__(self, "option", option_name)
        object.__setattr__(self, "primary_metric", selected)
        object.__setattr__(
            self,
            "guardrails",
            tuple(metric for metric in ordered if metric.role == "guardrail"),
        )
        object.__setattr__(self, "pre_treatment_history", tuple(history_values))
        object.__setattr__(self, "ratio_metrics", tuple(ratio_by_name.values()))
        object.__setattr__(self, "analysis_aggregation", analysis_aggregation)
        object.__setattr__(self, "missing_data", missing_data)
        object.__setattr__(self, "review_schedule", schedule)
        object.__setattr__(self, "spending_method", spending_method)
        object.__setattr__(self, "boundary_type", boundary_type)
        object.__setattr__(
            self,
            "priors",
            {
                str(key): (float(values[0]), float(values[1]))
                for key, values in (priors or {}).items()
            },
        )
        object.__setattr__(
            self,
            "practical_threshold",
            None if practical_threshold is None else float(practical_threshold),
        )
        object.__setattr__(
            self,
            "losses",
            {str(key): float(value) for key, value in (losses or {}).items()},
        )
        object.__setattr__(self, "calibration_id", calibration_id)
        object.__setattr__(self, "calibration_result", _json_value(calibration_result))

    @property
    def variants(self) -> tuple[str, ...]:
        return tuple(self.ab_spec.variants)

    @property
    def control(self) -> str:
        return cast(str, self.ab_spec.control)

    @property
    def allocation(self) -> Mapping[str, float]:
        return self.ab_spec.allocation_map

    @property
    def allocation_map(self) -> Mapping[str, float]:
        return self.ab_spec.allocation_map

    @property
    def assignment_unit(self) -> str:
        return self.ab_spec.assignment_unit

    @property
    def analysis_unit(self) -> str:
        return cast(str, self.ab_spec.analysis_unit)

    @property
    def contrast_family(self) -> str:
        return self.ab_spec.contrast_family

    @property
    def metrics(self) -> tuple[MetricSpec, ...]:
        return tuple(self.ab_spec.metrics)

    @property
    def spec(self) -> ABTestSpec:
        """The wrapped fixed-horizon specification."""
        return self.ab_spec

    @property
    def guardrail_metrics(self) -> tuple[MetricSpec, ...]:
        return self.guardrails

    @property
    def analysis_option(self) -> str:
        return self.option

    @property
    def fixed_horizon(self) -> bool:
        return self.option == "fixed"

    @property
    def selected_option(self) -> str:
        return self.option

    def to_dict(self) -> dict[str, Any]:
        """Return the complete protocol as JSON-compatible values."""
        result = dict(self.ab_spec.to_dict())
        result.update(
            {
                "option": self.option,
                "primary_metric": _protocol_metric_dict(self.primary_metric),
                "guardrails": [
                    _protocol_metric_dict(metric) for metric in self.guardrails
                ],
                "pre_treatment_history": list(self.pre_treatment_history),
                "ratio_metrics": [
                    _protocol_metric_dict(metric) for metric in self.ratio_metrics
                ],
                "analysis_aggregation": self.analysis_aggregation,
                "missing_data": self.missing_data,
                "review_schedule": list(self.review_schedule),
                "spending_method": self.spending_method,
                "boundary_type": self.boundary_type,
                "priors": _json_value(self.priors),
                "practical_threshold": self.practical_threshold,
                "losses": _json_value(self.losses),
                "calibration_id": self.calibration_id,
                "calibration_result": _json_value(self.calibration_result),
            }
        )
        return _json_value(result)

    as_dict = to_dict

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SequentialProtocol":
        """Restore a protocol created by :meth:`to_dict`."""
        if not isinstance(value, Mapping):
            raise TypeError("value must be a mapping")
        payload = dict(value)
        core = {key: payload[key] for key in _PROTOCOL_AB_FIELDS if key in payload}
        metric_values = core.get("metrics", ()) or ()
        core["metrics"] = tuple(MetricSpec(**dict(item)) for item in metric_values)
        ab_spec = ABTestSpec(**core)
        primary_value = payload.get("primary_metric")
        primary = (
            MetricSpec(**dict(primary_value)) if primary_value is not None else None
        )
        guards = tuple(
            GuardrailMetric(**{**dict(item), "role": "guardrail"})
            for item in payload.get("guardrails", ())
        )
        ratios = []
        for item in payload.get("ratio_metrics", ()):
            data = dict(item)
            ratios.append(
                MetricSpec(**data) if "kind" in data else RatioMetricSpec(**data)
            )
        raw_priors = payload.get("priors")
        return cls(
            ab_spec,
            option=payload.get("option", "fixed"),
            primary_metric=primary,
            guardrails=guards,
            pre_treatment_history=payload.get("pre_treatment_history"),
            ratio_metrics=ratios,
            analysis_aggregation=payload.get("analysis_aggregation"),
            missing_data=payload.get("missing_data"),
            review_schedule=payload.get("review_schedule") or (),
            spending_method=payload.get("spending_method"),
            boundary_type=payload.get("boundary_type"),
            priors={key: tuple(value) for key, value in (raw_priors or {}).items()},
            practical_threshold=payload.get("practical_threshold"),
            losses=payload.get("losses"),
            calibration_id=payload.get("calibration_id"),
            calibration_result=payload.get("calibration_result"),
        )


# ---------------------------------------------------------------------------
# Serializable monitoring state and append-only staged-run history


def _record_json_value(value: Any) -> Any:
    """Return a JSON-compatible copy of a value stored in a record."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if value is pd.NaT:
        return None
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return _record_json_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): _record_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_record_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_record_json_value(item) for item in value.tolist()]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        return None
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _record_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _record_timestamp(value: Any) -> str:
    if value is None:
        value = datetime.now(timezone.utc)
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return _record_text("date", str(value))


def _record_float(name: str, value: Any, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0):
        qualifier = "finite and non-negative" if nonnegative else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def _record_positive_integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _record_schedule_values(
    name: str, value: Sequence[float] | Mapping[Any, float], schedule: Sequence[float]
) -> tuple[float, ...]:
    if isinstance(value, Mapping):
        resolved = []
        for fraction in schedule:
            if fraction in value:
                resolved.append(value[fraction])
            elif str(fraction) in value:
                resolved.append(value[str(fraction)])
            else:
                raise ValueError(f"{name} must contain every review-schedule look")
        value = resolved
    return tuple(_record_float(name, item, nonnegative=True) for item in value)


_DEFAULT_REVIEW_SCHEDULE = (0.50, 0.75, 1.00)
_DEFAULT_SPENDING_METHOD = "lan_de_mets_obrien_fleming"
_DEFAULT_BOUNDARY_TYPE = "obrien_fleming"


def validate_review_schedule(
    review_schedule: Sequence[float] = _DEFAULT_REVIEW_SCHEDULE,
) -> tuple[float, ...]:
    """Validate and normalize information fractions for confirmatory looks.

    A schedule is strictly increasing, contains fractions in ``(0, 1]`` and ends
    at the planned closeout fraction ``1.0``.  The default schedule is the
    prespecified 50%, 75% and 100% sequence from the sequential protocol.  Other
    schedules are accepted when they satisfy the same information-fraction rules;
    callers are responsible for documenting any schedule-specific calibration.
    """
    if isinstance(review_schedule, (str, bytes, bytearray)):
        raise TypeError("review_schedule must be a sequence of numbers")
    try:
        values = tuple(float(value) for value in review_schedule)
    except (TypeError, ValueError) as error:
        raise TypeError("review_schedule must be a sequence of numbers") from error
    if not values:
        raise ValueError("review_schedule must contain at least one look")
    if any(not np.isfinite(value) or not 0 < value <= 1 for value in values):
        raise ValueError("review_schedule values must be finite and in (0, 1]")
    if any(right <= left for left, right in zip(values, values[1:])):
        raise ValueError("review_schedule must be strictly increasing")
    if not math.isclose(values[-1], 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("review_schedule must include a final 1.0 look")
    return values


def _monitoring_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError("alpha must be a real number")
    value = float(alpha)
    if not np.isfinite(value) or not 0 < value < 1:
        raise ValueError("alpha must be finite and in (0, 1)")
    return value


def _monitoring_alternative(alternative: str) -> str:
    if not isinstance(alternative, str):
        raise TypeError("alternative must be a string")
    normalized = alternative.strip().lower().replace("_", "-").replace(" ", "-")
    if normalized in {"two-sided", "two-sided-test", "two"}:
        return "two-sided"
    if normalized in {
        "one-sided",
        "one-sided-test",
        "one",
        "greater",
        "less",
        "upper",
        "lower",
    }:
        return "one-sided"
    raise ValueError("alternative must be 'one-sided' or 'two-sided'")


def _monitoring_method(value: str, *, label: str, aliases: Mapping[str, str]) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return aliases[normalized]
    except KeyError as error:
        allowed = ", ".join(sorted(set(aliases.values())))
        raise ValueError(f"unsupported {label}; expected one of {allowed}") from error


def _monitoring_schedule_argument(
    review_schedule: Sequence[float] | None,
    information_fractions: Sequence[float] | None,
) -> tuple[float, ...]:
    if review_schedule is not None and information_fractions is not None:
        raise TypeError("provide review_schedule or information_fractions, not both")
    return validate_review_schedule(
        _DEFAULT_REVIEW_SCHEDULE
        if review_schedule is None and information_fractions is None
        else review_schedule if review_schedule is not None else information_fractions  # type: ignore[arg-type]
    )


def lan_de_mets_alpha_spending(
    review_schedule: Sequence[float] | None = None,
    *,
    information_fractions: Sequence[float] | None = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> tuple[float, ...]:
    """Return cumulative Lan--DeMets O'Brien--Fleming alpha spending.

    The information-spending function is
    ``2 * (1 - Phi(z_(alpha/2) / sqrt(t)))`` for a two-sided test and its
    one-sided analogue for a one-sided test.  It spends the declared alpha only
    at the supplied scheduled looks and reaches exactly ``alpha`` at closeout.
    """
    schedule = _monitoring_schedule_argument(review_schedule, information_fractions)
    alpha_value = _monitoring_alpha(alpha)
    alternative_name = _monitoring_alternative(alternative)
    tails = 2.0 if alternative_name == "two-sided" else 1.0
    z_alpha = float(stats.norm.isf(alpha_value / tails))
    spent = tails * stats.norm.sf(z_alpha / np.sqrt(np.asarray(schedule, dtype=float)))
    spent = np.maximum.accumulate(np.asarray(spent, dtype=float))
    spent = np.clip(spent, 0.0, alpha_value)
    spent[-1] = alpha_value
    return tuple(float(value) for value in spent)


# A short alias is useful for callers that use the method name as a function.
lan_de_mets_spending = lan_de_mets_alpha_spending


def obrien_fleming_boundaries(
    review_schedule: Sequence[float] | None = None,
    *,
    information_fractions: Sequence[float] | None = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
    alpha_spending: Sequence[float] | None = None,
) -> tuple[float, ...]:
    """Return positive O'Brien--Fleming-type critical values by scheduled look.

    If ``alpha_spending`` is omitted, the matching Lan--DeMets spending values
    are calculated first.  Supplying the values allows an independent reference
    implementation to audit the boundary conversion.  Boundary magnitudes use
    ``Phi^-1(1 - alpha_spent / 2)`` for two-sided tests and
    ``Phi^-1(1 - alpha_spent)`` for one-sided tests.
    """
    schedule = _monitoring_schedule_argument(review_schedule, information_fractions)
    alpha_value = _monitoring_alpha(alpha)
    alternative_name = _monitoring_alternative(alternative)
    tails = 2.0 if alternative_name == "two-sided" else 1.0
    if alpha_spending is None:
        spending = lan_de_mets_alpha_spending(
            schedule, alpha=alpha_value, alternative=alternative_name
        )
    else:
        try:
            spending = tuple(float(value) for value in alpha_spending)
        except (TypeError, ValueError) as error:
            raise TypeError("alpha_spending must be a sequence of numbers") from error
        if len(spending) != len(schedule):
            raise ValueError("alpha_spending must match review_schedule length")
        if any(
            not np.isfinite(value) or value < 0 or value > alpha_value
            for value in spending
        ):
            raise ValueError("alpha_spending must be in [0, alpha]")
        if any(right < left for left, right in zip(spending, spending[1:])):
            raise ValueError("alpha_spending must be cumulative and nondecreasing")
        if not math.isclose(spending[-1], alpha_value, rel_tol=0, abs_tol=1e-12):
            raise ValueError("alpha_spending must reach alpha at the final look")
    boundaries = stats.norm.isf(np.asarray(spending, dtype=float) / tails)
    return tuple(float(value) for value in boundaries)


@dataclass(frozen=True)
class MonitoringPlan:
    """Validated schedule, alpha spending and boundaries for monitoring.

    ``maximum_sample_size`` is the total number of assignment units at the
    planned closeout.  ``sample_sizes`` are the corresponding rounded targets at
    each information fraction.  The plan contains no observed look and can be
    serialized before data are reviewed.
    """

    maximum_sample_size: int
    review_schedule: Sequence[float]
    alpha_spending: Sequence[float]
    boundaries: Sequence[float]
    alpha: float = 0.05
    alternative: str = "two-sided"
    spending_method: str = _DEFAULT_SPENDING_METHOD
    boundary_type: str = _DEFAULT_BOUNDARY_TYPE
    sample_sizes: Sequence[int] = ()
    protocol_id: str | None = None
    assignment_unit: str = "unit_id"
    variant_column: str = "variant"
    response: str = "outcome"
    control: Any | None = None
    treatment: Any | None = None
    metric_kind: str = "mean"
    direction: str = "higher"
    status: str = "confirmatory"
    exploratory_reasons: Sequence[str] = ()

    def __post_init__(self) -> None:
        if isinstance(self.maximum_sample_size, bool) or not isinstance(
            self.maximum_sample_size, (int, np.integer)
        ):
            raise TypeError("maximum_sample_size must be an integer")
        maximum = int(self.maximum_sample_size)
        if maximum < 1:
            raise ValueError("maximum_sample_size must be positive")
        object.__setattr__(self, "maximum_sample_size", maximum)

        schedule = validate_review_schedule(self.review_schedule)
        object.__setattr__(self, "review_schedule", schedule)
        alpha_value = _monitoring_alpha(self.alpha)
        object.__setattr__(self, "alpha", alpha_value)
        alternative = _monitoring_alternative(self.alternative)
        object.__setattr__(self, "alternative", alternative)
        spending_method = _monitoring_method(
            self.spending_method,
            label="spending_method",
            aliases={
                "lan_de_mets_obrien_fleming": _DEFAULT_SPENDING_METHOD,
                "obrien_fleming": _DEFAULT_SPENDING_METHOD,
                "obf": _DEFAULT_SPENDING_METHOD,
            },
        )
        object.__setattr__(self, "spending_method", spending_method)
        boundary_type = _monitoring_method(
            self.boundary_type,
            label="boundary_type",
            aliases={
                "obrien_fleming": _DEFAULT_BOUNDARY_TYPE,
                "obf": _DEFAULT_BOUNDARY_TYPE,
            },
        )
        object.__setattr__(self, "boundary_type", boundary_type)

        spending = tuple(
            _record_float("alpha_spending", value) for value in self.alpha_spending
        )
        if len(spending) != len(schedule):
            raise ValueError("alpha_spending must match review_schedule length")
        if any(value > alpha_value for value in spending):
            raise ValueError("alpha_spending cannot exceed alpha")
        if any(right < left for left, right in zip(spending, spending[1:])):
            raise ValueError("alpha_spending must be cumulative and nondecreasing")
        if not math.isclose(spending[-1], alpha_value, rel_tol=0, abs_tol=1e-12):
            raise ValueError("alpha_spending must reach alpha at the final look")
        object.__setattr__(self, "alpha_spending", spending)

        boundaries = tuple(
            _record_float("boundaries", value) for value in self.boundaries
        )
        if len(boundaries) != len(schedule):
            raise ValueError("boundaries must match review_schedule length")
        if any(value <= 0 for value in boundaries):
            raise ValueError("boundaries must be positive")
        object.__setattr__(self, "boundaries", boundaries)

        sizes = tuple(self.sample_sizes)
        if not sizes:
            sizes = tuple(
                max(1, int(math.ceil(maximum * fraction))) for fraction in schedule
            )
        if len(sizes) != len(schedule):
            raise ValueError("sample_sizes must match review_schedule length")
        normalized_sizes: list[int] = []
        for size in sizes:
            if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
                raise TypeError("sample_sizes must contain integers")
            if int(size) < 1 or int(size) > maximum:
                raise ValueError(
                    "sample_sizes must be between 1 and maximum_sample_size"
                )
            normalized_sizes.append(int(size))
        if any(
            right < left for left, right in zip(normalized_sizes, normalized_sizes[1:])
        ):
            raise ValueError("sample_sizes must be nondecreasing")
        if normalized_sizes[-1] != maximum:
            raise ValueError("sample_sizes must reach maximum_sample_size at closeout")
        object.__setattr__(self, "sample_sizes", tuple(normalized_sizes))
        if self.protocol_id is not None:
            object.__setattr__(
                self, "protocol_id", _record_text("protocol_id", self.protocol_id)
            )
        for name in ("assignment_unit", "variant_column", "response"):
            object.__setattr__(self, name, _record_text(name, getattr(self, name)))
        if self.control is not None and isinstance(
            self.control, (list, tuple, dict, set)
        ):
            raise TypeError("control must be a scalar variant value")
        if self.treatment is not None and isinstance(
            self.treatment, (list, tuple, dict, set)
        ):
            raise TypeError("treatment must be a scalar variant value")
        if self.metric_kind not in {"conversion", "mean"}:
            raise ValueError("metric_kind must be 'conversion' or 'mean'")
        if self.direction not in {"higher", "lower"}:
            raise ValueError("direction must be 'higher' or 'lower'")
        scope = ExploratoryStatus(
            status=self.status,
            reasons=tuple(self.exploratory_reasons),
            error_controlled=self.status == "confirmatory",
        )
        object.__setattr__(self, "status", scope.status)
        object.__setattr__(self, "exploratory_reasons", scope.reasons)

    @property
    def scope_status(self) -> ExploratoryStatus:
        """Return the confirmatory or exploratory scope of this plan."""
        return ExploratoryStatus(
            status=self.status,
            reasons=tuple(self.exploratory_reasons),
            error_controlled=self.status == "confirmatory",
        )

    @property
    def confirmatory(self) -> bool:
        """Whether this plan supports a confirmatory error claim."""
        return self.scope_status.confirmatory

    @property
    def exploratory(self) -> bool:
        """Whether this plan is explicitly exploratory."""
        return self.scope_status.exploratory

    @property
    def error_controlled(self) -> bool:
        """Whether the plan's stopping error claim is controlled."""
        return self.scope_status.error_controlled

    def is_scheduled_look(self, information_fraction: float) -> bool:
        """Return whether an information fraction is a planned review look."""
        fraction = _record_float("information_fraction", information_fraction)
        return any(
            math.isclose(fraction, scheduled, rel_tol=0, abs_tol=1e-12)
            for scheduled in self.review_schedule
        )

    def validate_look(
        self,
        information_fraction: float,
        *,
        confirmatory: bool = True,
    ) -> ExploratoryStatus:
        """Validate a look and classify an unscheduled request as exploratory.

        Confirmatory callers receive an error for any fraction outside the declared
        review schedule.  A caller explicitly requesting an exploratory look gets
        scope metadata instead, without inheriting the plan's error claim.
        """
        fraction = _record_float("information_fraction", information_fraction)
        if self.is_scheduled_look(fraction):
            return self.scope_status
        reason = (
            f"information fraction {fraction:g} is not in the review_schedule; "
            "the look is outside the confirmatory review schedule"
        )
        if confirmatory:
            raise ValueError(reason)
        reasons = tuple(dict.fromkeys((*self.exploratory_reasons, reason)))
        return ExploratoryStatus(
            status="exploratory", reasons=reasons, error_controlled=False
        )

    # Descriptive aliases keep the schedule gate easy to discover for callers.
    validate_scheduled_look = validate_look
    look_status = validate_look

    @property
    def variant_values(self) -> tuple[Any, Any]:
        """Return the configured control and treatment values when available."""
        return self.control, self.treatment

    @property
    def information_fractions(self) -> tuple[float, ...]:
        """Scheduled information fractions."""
        return tuple(self.review_schedule)

    @property
    def cumulative_alpha(self) -> tuple[float, ...]:
        """Cumulative type-I-error allowance at each look."""
        return tuple(self.alpha_spending)

    @property
    def incremental_alpha(self) -> tuple[float, ...]:
        """New alpha allowance assigned to each successive look."""
        previous = 0.0
        result = []
        for value in self.alpha_spending:
            result.append(float(value - previous))
            previous = value
        return tuple(result)

    @property
    def boundary_values(self) -> tuple[float, ...]:
        """Critical values in scheduled look order."""
        return tuple(self.boundaries)

    @property
    def look_sample_sizes(self) -> tuple[int, ...]:
        """Rounded maximum sample size targets for each look."""
        return tuple(self.sample_sizes)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible monitoring plan."""
        return {
            "maximum_sample_size": self.maximum_sample_size,
            "review_schedule": list(self.review_schedule),
            "information_fractions": list(self.review_schedule),
            "alpha": self.alpha,
            "alternative": self.alternative,
            "spending_method": self.spending_method,
            "boundary_type": self.boundary_type,
            "alpha_spending": list(self.alpha_spending),
            "incremental_alpha": list(self.incremental_alpha),
            "boundaries": list(self.boundaries),
            "sample_sizes": list(self.sample_sizes),
            "protocol_id": self.protocol_id,
            "assignment_unit": self.assignment_unit,
            "variant_column": self.variant_column,
            "response": self.response,
            "control": _json_value(self.control),
            "treatment": _json_value(self.treatment),
            "metric_kind": self.metric_kind,
            "direction": self.direction,
            "status": self.status,
            "exploratory_reasons": list(self.exploratory_reasons),
            "error_controlled": self.error_controlled,
        }

    as_dict = to_dict

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MonitoringPlan":
        """Restore a monitoring plan from serialized values."""
        if not isinstance(value, Mapping):
            raise TypeError("monitoring plan must be a mapping")
        payload = dict(value)
        payload.pop("information_fractions", None)
        payload.pop("incremental_alpha", None)
        payload.pop("error_controlled", None)
        return cls(**payload)


def plan_monitoring(
    protocol: "SequentialProtocol",
    *,
    maximum_sample_size: int | None = None,
    max_sample_size: int | None = None,
    review_schedule: Sequence[float] | None = None,
    information_fractions: Sequence[float] | None = None,
    spending: str = _DEFAULT_SPENDING_METHOD,
    spending_method: str | None = None,
    boundary_type: str = _DEFAULT_BOUNDARY_TYPE,
    alternative: str = "two-sided",
    alpha: float | None = None,
    confirmatory: bool = True,
    allow_exploratory: bool = False,
    segments: Sequence[str] = (),
) -> MonitoringPlan:
    """Create a planned monitoring schedule for a two-group protocol.

    The maximum sample size must be supplied by the caller because a protocol can
    declare an analysis without declaring a sizing model.  A value on a wrapped
    plan, when present, is used as a convenience fallback.
    """
    if not isinstance(protocol, SequentialProtocol):
        raise TypeError("protocol must be a SequentialProtocol")
    if not isinstance(confirmatory, bool) or not isinstance(allow_exploratory, bool):
        raise TypeError("confirmatory and allow_exploratory must be booleans")
    try:
        segment_names = tuple(str(value).strip() for value in segments)
    except TypeError as error:
        raise TypeError("segments must be a sequence of column names") from error
    if any(not value for value in segment_names):
        raise ValueError("segments must contain non-empty column names")

    exploratory_reasons: list[str] = []
    if protocol.option != "monitoring":
        exploratory_reasons.append(
            f"protocol option {protocol.option!r} is not monitoring; "
            "the monitoring result is unsupported for confirmatory use"
        )
    if len(protocol.variants) != 2:
        exploratory_reasons.append(
            "monitoring currently supports one prespecified two-variant contrast; "
            "multiple variants require a jointly calibrated procedure"
        )
    if segment_names:
        exploratory_reasons.append(
            "segment-specific interim reviews are unsupported without a jointly "
            "calibrated procedure"
        )
    if not confirmatory:
        exploratory_reasons.append(
            "the caller requested exploratory monitoring rather than a confirmatory claim"
        )
    if exploratory_reasons and confirmatory and not allow_exploratory:
        raise ValueError("; ".join(exploratory_reasons))

    if maximum_sample_size is not None and max_sample_size is not None:
        raise TypeError("provide maximum_sample_size or max_sample_size, not both")
    maximum = (
        maximum_sample_size if maximum_sample_size is not None else max_sample_size
    )
    if maximum is None:
        for name in ("maximum_sample_size", "total_sample_size"):
            candidate = getattr(protocol, name, None)
            if candidate is not None:
                maximum = candidate
                break
    if maximum is None:
        raise ValueError("maximum_sample_size must be provided for monitoring")

    if review_schedule is not None and information_fractions is not None:
        raise TypeError("provide review_schedule or information_fractions, not both")
    if review_schedule is None and information_fractions is None:
        schedule = (
            tuple(protocol.review_schedule)
            if protocol.review_schedule
            else _DEFAULT_REVIEW_SCHEDULE
        )
    else:
        schedule = validate_review_schedule(
            review_schedule if review_schedule is not None else information_fractions  # type: ignore[arg-type]
        )
    schedule = validate_review_schedule(schedule)
    if protocol.review_schedule and (
        len(protocol.review_schedule) != len(schedule)
        or not np.allclose(protocol.review_schedule, schedule, rtol=0, atol=1e-12)
    ):
        reason = (
            "requested review_schedule differs from the protocol schedule; "
            "the alternate schedule is exploratory unless it has been validated"
        )
        exploratory_reasons.append(reason)
        if confirmatory and not allow_exploratory:
            raise ValueError(reason)
    alpha_value = protocol.spec.alpha if alpha is None else _monitoring_alpha(alpha)
    method = spending_method if spending_method is not None else spending
    method_name = _monitoring_method(
        method,
        label="spending_method",
        aliases={
            "lan_de_mets_obrien_fleming": _DEFAULT_SPENDING_METHOD,
            "obrien_fleming": _DEFAULT_SPENDING_METHOD,
            "obf": _DEFAULT_SPENDING_METHOD,
        },
    )
    if method_name != _DEFAULT_SPENDING_METHOD:
        raise ValueError(f"unsupported spending_method: {method_name}")
    spending_values = lan_de_mets_alpha_spending(
        schedule, alpha=alpha_value, alternative=alternative
    )
    boundary_values = obrien_fleming_boundaries(
        schedule,
        alpha=alpha_value,
        alternative=alternative,
        alpha_spending=spending_values,
    )
    return MonitoringPlan(
        maximum_sample_size=int(maximum),
        review_schedule=schedule,
        alpha=alpha_value,
        alternative=alternative,
        spending_method=method_name,
        boundary_type=boundary_type,
        alpha_spending=spending_values,
        boundaries=boundary_values,
        protocol_id=protocol.spec.experiment_id,
        assignment_unit=protocol.assignment_unit,
        variant_column="variant",
        response=protocol.primary_metric.response,
        control=protocol.control,
        treatment=next(
            (name for name in protocol.variants if name != protocol.control), None
        ),
        metric_kind=protocol.primary_metric.kind,
        direction=protocol.primary_metric.direction,
        status="exploratory" if exploratory_reasons else "confirmatory",
        exploratory_reasons=tuple(dict.fromkeys(exploratory_reasons)),
    )


@dataclass(frozen=True)
class MonitoringLook:
    """One accepted look in a planned monitoring schedule."""

    information_fraction: float
    sample_size: int
    statistic: float | None = None
    cumulative_information: float | None = None
    alpha_spending: float | None = None
    boundary: float | None = None
    decision: str = "continue"
    accepted_at: str | None = None

    def __post_init__(self) -> None:
        fraction = _record_float("information_fraction", self.information_fraction)
        if not 0 < fraction <= 1:
            raise ValueError("information_fraction must be in (0, 1]")
        object.__setattr__(self, "information_fraction", fraction)
        if isinstance(self.sample_size, bool) or not isinstance(
            self.sample_size, (int, np.integer)
        ):
            raise TypeError("sample_size must be an integer")
        if int(self.sample_size) < 0:
            raise ValueError("sample_size must be non-negative")
        object.__setattr__(self, "sample_size", int(self.sample_size))
        for name in (
            "statistic",
            "cumulative_information",
            "alpha_spending",
            "boundary",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _record_float(name, value))
        object.__setattr__(self, "decision", _record_text("decision", self.decision))
        if self.accepted_at is not None:
            object.__setattr__(self, "accepted_at", _record_timestamp(self.accepted_at))

    def to_dict(self) -> dict[str, Any]:
        """Serialize this look to a JSON-compatible dictionary."""
        return {
            "information_fraction": self.information_fraction,
            "sample_size": self.sample_size,
            "statistic": self.statistic,
            "cumulative_information": self.cumulative_information,
            "alpha_spending": self.alpha_spending,
            "boundary": self.boundary,
            "decision": self.decision,
            "accepted_at": self.accepted_at,
        }

    as_dict = to_dict

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MonitoringLook":
        """Restore a look from serialized values."""
        if not isinstance(value, Mapping):
            raise TypeError("look must be a mapping")
        return cls(**dict(value))


@dataclass(frozen=True)
class MonitoringState:
    """Immutable, serializable state used to resume planned monitoring."""

    maximum_sample_size: int
    review_schedule: Sequence[float]
    alpha_spending: Sequence[float] | Mapping[Any, float] = ()
    boundaries: Sequence[float] | Mapping[Any, float] = ()
    looks: Sequence[MonitoringLook | Mapping[str, Any]] = ()
    stopping_time: float | None = None
    state_version: str = "1"
    cumulative_information: float = 0.0
    protocol_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "maximum_sample_size",
            _record_positive_integer("maximum_sample_size", self.maximum_sample_size),
        )
        schedule = tuple(
            _record_float("review_schedule", value, nonnegative=True)
            for value in self.review_schedule
        )
        if not schedule:
            raise ValueError("review_schedule must contain at least one look")
        if any(value <= 0 or value > 1 for value in schedule):
            raise ValueError("review_schedule values must be in (0, 1]")
        if any(right <= left for left, right in zip(schedule, schedule[1:])):
            raise ValueError("review_schedule must be strictly increasing")
        if not math.isclose(schedule[-1], 1.0, rel_tol=0, abs_tol=1e-12):
            raise ValueError("review_schedule must include a final 1.0 look")
        object.__setattr__(self, "review_schedule", schedule)

        spending = _record_schedule_values(
            "alpha_spending", self.alpha_spending, schedule
        )
        if spending and len(spending) != len(schedule):
            raise ValueError("alpha_spending must match review_schedule length")
        if any(right < left for left, right in zip(spending, spending[1:])):
            raise ValueError("alpha_spending must be cumulative and nondecreasing")
        if any(value > 1 for value in spending):
            raise ValueError("alpha_spending values cannot exceed 1")
        object.__setattr__(self, "alpha_spending", spending)

        boundaries = _record_schedule_values("boundaries", self.boundaries, schedule)
        if boundaries and len(boundaries) != len(schedule):
            raise ValueError("boundaries must match review_schedule length")
        object.__setattr__(self, "boundaries", boundaries)

        normalized_looks: tuple[MonitoringLook, ...] = tuple(
            look if isinstance(look, MonitoringLook) else MonitoringLook.from_dict(look)
            for look in self.looks
        )
        previous = -1.0
        for look in normalized_looks:
            if not any(
                math.isclose(
                    look.information_fraction, scheduled, rel_tol=0, abs_tol=1e-12
                )
                for scheduled in schedule
            ):
                raise ValueError("every look must use a scheduled information_fraction")
            if look.information_fraction <= previous:
                raise ValueError("looks must be stored in schedule order")
            previous = look.information_fraction
        object.__setattr__(self, "looks", normalized_looks)

        info = _record_float(
            "cumulative_information", self.cumulative_information, nonnegative=True
        )
        object.__setattr__(self, "cumulative_information", info)
        if self.stopping_time is not None:
            stopping = _record_float("stopping_time", self.stopping_time)
            if not any(
                math.isclose(stopping, scheduled, rel_tol=0, abs_tol=1e-12)
                for scheduled in schedule
            ):
                raise ValueError(
                    "stopping_time must be a scheduled information_fraction"
                )
            object.__setattr__(self, "stopping_time", stopping)
        object.__setattr__(
            self, "state_version", _record_text("state_version", self.state_version)
        )
        if self.protocol_id is not None:
            object.__setattr__(
                self, "protocol_id", _record_text("protocol_id", self.protocol_id)
            )

    @property
    def stopped(self) -> bool:
        """Whether the state contains a stopping look."""
        return self.stopping_time is not None

    @property
    def boundary_history(self) -> tuple[float | None, ...]:
        """Boundary values recorded by accepted looks."""
        looks = cast(Sequence[MonitoringLook], self.looks)
        return tuple(look.boundary for look in looks)

    def with_look(self, look: MonitoringLook | Mapping[str, Any]) -> "MonitoringState":
        """Return a new state with one valid scheduled look appended."""
        accepted = (
            look if isinstance(look, MonitoringLook) else MonitoringLook.from_dict(look)
        )
        index = next(
            (
                index
                for index, value in enumerate(self.review_schedule)
                if math.isclose(
                    value, accepted.information_fraction, rel_tol=0, abs_tol=1e-12
                )
            ),
            None,
        )
        if index is None:
            raise ValueError("information_fraction is not in the review_schedule")
        looks = cast(Sequence[MonitoringLook], self.looks)
        if looks and accepted.information_fraction <= looks[-1].information_fraction:
            raise ValueError("looks must be appended in review_schedule order")
        if self.stopped:
            raise ValueError("cannot append a look after monitoring has stopped")
        if accepted.sample_size > self.maximum_sample_size:
            raise ValueError("sample_size cannot exceed maximum_sample_size")
        values = accepted.to_dict()
        if values["alpha_spending"] is None and self.alpha_spending:
            values["alpha_spending"] = self.alpha_spending[index]
        if values["boundary"] is None and self.boundaries:
            values["boundary"] = self.boundaries[index]
        accepted = MonitoringLook.from_dict(values)
        stopping_time = self.stopping_time
        if accepted.decision in {
            "stop",
            "stop_for_benefit",
            "stop_for_harm",
            "reject",
            "adopt",
        } or (
            accepted.decision == "complete"
            and math.isclose(
                accepted.information_fraction,
                self.review_schedule[-1],
                rel_tol=0,
                abs_tol=1e-12,
            )
        ):
            stopping_time = accepted.information_fraction
        cumulative_information = self.cumulative_information
        if accepted.cumulative_information is not None:
            cumulative_information = accepted.cumulative_information
        return MonitoringState(
            maximum_sample_size=self.maximum_sample_size,
            review_schedule=self.review_schedule,
            alpha_spending=self.alpha_spending,
            boundaries=self.boundaries,
            looks=(*looks, accepted),
            stopping_time=stopping_time,
            state_version=self.state_version,
            cumulative_information=cumulative_information,
            protocol_id=self.protocol_id,
        )

    append_look = with_look

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete monitoring state."""
        looks = cast(Sequence[MonitoringLook], self.looks)
        return {
            "maximum_sample_size": self.maximum_sample_size,
            "review_schedule": list(self.review_schedule),
            "alpha_spending": list(self.alpha_spending),
            "boundaries": list(self.boundaries),
            "looks": [look.to_dict() for look in looks],
            "stopping_time": self.stopping_time,
            "state_version": self.state_version,
            "cumulative_information": self.cumulative_information,
            "protocol_id": self.protocol_id,
        }

    as_dict = to_dict

    def to_json(self, **kwargs: Any) -> str:
        """Serialize the complete monitoring state as JSON text."""
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MonitoringState":
        """Restore monitoring state from serialized values."""
        if not isinstance(value, Mapping):
            raise TypeError("monitoring state must be a mapping")
        payload = dict(value)
        payload.setdefault("state_version", "1")
        return cls(**payload)

    @classmethod
    def from_json(cls, value: str | bytes | bytearray) -> "MonitoringState":
        """Restore monitoring state from JSON text."""
        if isinstance(value, (bytes, bytearray)):
            value = value.decode("utf-8")
        if not isinstance(value, str):
            raise TypeError("JSON state must be text or bytes")
        return cls.from_dict(json.loads(value))


@dataclass(frozen=True)
class MonitoringResult:
    """One scheduled monitoring look and its stopping-compatible inference.

    The confidence interval uses the critical value assigned to the observed look,
    rather than the ordinary final-look critical value.  This records an interval
    compatible with the planned stopping rule when an early boundary is crossed.
    ``state`` is the immutable state to persist for a later scheduled look.
    """

    plan: MonitoringPlan
    state: MonitoringState
    information_fraction: float
    sample_size: int
    statistic: float | None
    estimate: float | None
    standard_error: float | None
    confidence_interval: tuple[float | None, float | None]
    decision: str
    boundary: float
    boundary_crossed: bool
    alpha_spending: float
    n_control: int
    n_treatment: int
    control_estimate: float | None = None
    treatment_estimate: float | None = None
    p_value: float | None = None
    missing_units: int = 0
    analysis_units: int = 0
    inference: Mapping[str, Any] = dataclass_field(default_factory=dict)

    @property
    def status(self) -> str:
        """Alias for the scheduled-look decision state."""
        return self.decision

    @property
    def scope_status(self) -> ExploratoryStatus:
        """Return the plan scope separately from the look decision."""
        return self.plan.scope_status

    @property
    def analysis_status(self) -> str:
        """Return ``confirmatory`` or ``exploratory`` scope metadata."""
        return self.scope_status.status

    @property
    def confirmatory(self) -> bool:
        """Whether the scheduled look may support a confirmatory claim."""
        return self.scope_status.confirmatory

    @property
    def exploratory(self) -> bool:
        """Whether the scheduled look is exploratory."""
        return self.scope_status.exploratory

    @property
    def error_controlled(self) -> bool:
        """Whether the monitoring plan carries a controlled error claim."""
        return self.scope_status.error_controlled

    @property
    def monitoring_state(self) -> MonitoringState:
        """Alias for the state that should be saved for the next look."""
        return self.state

    @property
    def stopping_time(self) -> float | None:
        """First stopping look recorded in the returned state."""
        return self.state.stopping_time

    @property
    def stopped(self) -> bool:
        """Whether this look crossed a boundary or completed the plan."""
        return self.state.stopped

    @property
    def stopping_compatible_interval(self) -> tuple[float | None, float | None]:
        """Confidence interval calibrated to this look's boundary."""
        return self.confidence_interval

    @property
    def interval(self) -> tuple[float | None, float | None]:
        """Alias for the stopping-compatible confidence interval."""
        return self.confidence_interval

    @property
    def lower(self) -> float | None:
        return self.confidence_interval[0]

    @property
    def upper(self) -> float | None:
        return self.confidence_interval[1]

    @property
    def variance(self) -> float | None:
        if self.standard_error is None or not np.isfinite(self.standard_error):
            return None
        return float(self.standard_error**2)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible scheduled-look report."""
        return {
            "information_fraction": self.information_fraction,
            "sample_size": self.sample_size,
            "statistic": _json_value(self.statistic),
            "estimate": _json_value(self.estimate),
            "standard_error": _json_value(self.standard_error),
            "confidence_interval": [
                _json_value(self.confidence_interval[0]),
                _json_value(self.confidence_interval[1]),
            ],
            "decision": self.decision,
            "scope_status": self.scope_status.to_dict(),
            "boundary": self.boundary,
            "boundary_crossed": self.boundary_crossed,
            "alpha_spending": self.alpha_spending,
            "stopping_time": self.stopping_time,
            "n_control": self.n_control,
            "n_treatment": self.n_treatment,
            "control_estimate": _json_value(self.control_estimate),
            "treatment_estimate": _json_value(self.treatment_estimate),
            "p_value": _json_value(self.p_value),
            "missing_units": self.missing_units,
            "analysis_units": self.analysis_units,
            "inference": _json_value(dict(self.inference)),
            "state": self.state.to_dict(),
            "plan": self.plan.to_dict(),
        }

    as_dict = to_dict


def _monitoring_state_for_plan(
    plan: MonitoringPlan,
    state: MonitoringState | Mapping[str, Any] | str | bytes | bytearray | None,
) -> MonitoringState:
    """Normalize and validate a persisted state against a monitoring plan."""
    if state is None:
        return MonitoringState(
            maximum_sample_size=plan.maximum_sample_size,
            review_schedule=plan.review_schedule,
            alpha_spending=plan.alpha_spending,
            boundaries=plan.boundaries,
            protocol_id=plan.protocol_id,
        )
    if isinstance(state, MonitoringState):
        normalized = state
    elif isinstance(state, Mapping):
        normalized = MonitoringState.from_dict(state)
    elif isinstance(state, (str, bytes, bytearray)):
        normalized = MonitoringState.from_json(state)
    else:
        raise TypeError(
            "state must be a MonitoringState or serialized monitoring state"
        )

    if normalized.maximum_sample_size != plan.maximum_sample_size:
        raise ValueError("monitoring state maximum_sample_size does not match plan")
    if normalized.state_version != "1":
        raise ValueError("monitoring state_version is incompatible with plan")
    if len(normalized.review_schedule) != len(plan.review_schedule) or any(
        not math.isclose(left, right, rel_tol=0, abs_tol=1e-12)
        for left, right in zip(normalized.review_schedule, plan.review_schedule)
    ):
        raise ValueError("monitoring state review_schedule does not match plan")
    if (
        normalized.protocol_id
        and plan.protocol_id
        and normalized.protocol_id != plan.protocol_id
    ):
        raise ValueError("monitoring state protocol_id does not match plan")
    if normalized.alpha_spending and any(
        not math.isclose(left, right, rel_tol=0, abs_tol=1e-12)
        for left, right in zip(normalized.alpha_spending, plan.alpha_spending)
    ):
        raise ValueError("monitoring state alpha_spending does not match plan")
    if normalized.boundaries and any(
        not math.isclose(left, right, rel_tol=0, abs_tol=1e-12)
        for left, right in zip(normalized.boundaries, plan.boundaries)
    ):
        raise ValueError("monitoring state boundaries do not match plan")
    # Older hand-created states may omit plan vectors.  Fill them from the plan
    # while preserving every accepted look and the stopping history.
    return MonitoringState(
        maximum_sample_size=normalized.maximum_sample_size,
        review_schedule=normalized.review_schedule,
        alpha_spending=normalized.alpha_spending or plan.alpha_spending,
        boundaries=normalized.boundaries or plan.boundaries,
        looks=normalized.looks,
        stopping_time=normalized.stopping_time,
        state_version=normalized.state_version,
        cumulative_information=normalized.cumulative_information,
        protocol_id=normalized.protocol_id or plan.protocol_id,
    )


def _monitoring_unit_snapshot(
    plan: MonitoringPlan,
    data: pd.DataFrame,
    target_sample_size: int,
    *,
    unit: str | None,
    variant: str | None,
    response: str | None,
) -> tuple[pd.DataFrame, Any, Any, int]:
    """Validate a cumulative assignment table and select the scheduled snapshot."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    unit_column = unit or plan.assignment_unit
    variant_column = variant or plan.variant_column
    response_column = response or plan.response
    for column, label in (
        (unit_column, "assignment unit"),
        (variant_column, "variant"),
        (response_column, "response"),
    ):
        _require_column(data, column, label)
    if data[unit_column].isna().any():
        raise ValueError(f"{unit_column} must not contain missing identifiers")
    assigned = data.loc[data[variant_column].notna()].copy()
    if assigned.empty:
        raise ValueError("monitoring data contains no assigned units")
    conflicts = assigned.groupby(unit_column, dropna=False)[variant_column].nunique()
    if bool((conflicts > 1).any()):
        units = conflicts.index[conflicts > 1].tolist()
        raise ValueError(
            f"assignment unit {units[0]!r} is assigned to more than one variant"
        )
    values = list(pd.unique(assigned[variant_column]))
    control = (
        plan.control
        if plan.control is not None
        else ("control" if "control" in values else values[0])
    )
    treatment = (
        plan.treatment
        if plan.treatment is not None
        else (
            "new"
            if "new" in values and "new" != control
            else next((value for value in values if value != control), None)
        )
    )
    if treatment is None or control not in values or treatment not in values:
        raise ValueError("monitoring data must contain one control and one treatment")
    unexpected = set(values) - {control, treatment}
    if unexpected:
        raise ValueError("monitoring requires exactly two variants")

    # The first occurrence of each assignment unit is its cumulative order.  If a
    # caller passes a final table to an early look, use that look's planned target;
    # if it passes a snapshot, the target is checked rather than silently invented.
    unit_order = list(pd.unique(assigned[unit_column]))
    if len(unit_order) < target_sample_size:
        raise ValueError(
            f"information_fraction requires at least {target_sample_size} assigned units; "
            f"received {len(unit_order)}"
        )
    selected_units = set(unit_order[:target_sample_size])
    selected = assigned.loc[assigned[unit_column].isin(selected_units)].copy()
    return selected, control, treatment, len(unit_order)


def _monitoring_estimate_table(
    plan: MonitoringPlan,
    data: pd.DataFrame,
    *,
    control: Any,
    treatment: Any,
    unit: str | None,
    variant: str | None,
    response: str | None,
) -> tuple[float, float, float, float, int, int, int]:
    """Aggregate responses to assignment units and calculate a contrast and SE."""
    unit_column = unit or plan.assignment_unit
    variant_column = variant or plan.variant_column
    response_column = response or plan.response
    frame = data[[unit_column, variant_column, response_column]].copy()
    numeric = pd.to_numeric(frame[response_column], errors="coerce")
    invalid = frame[response_column].notna() & numeric.isna()
    if bool(invalid.any()):
        raise TypeError(f"{response_column!r} must contain numeric values")
    frame["__response"] = numeric
    if plan.metric_kind == "conversion":
        observed = frame["__response"].dropna()
        if bool((~observed.isin([0, 1])).any()):
            raise ValueError("conversion response must contain only binary 0/1 values")
        unit_values = (
            frame.groupby([unit_column, variant_column], sort=False, observed=True)[
                "__response"
            ]
            .max()
            .reset_index()
        )
    else:
        unit_values = (
            frame.groupby([unit_column, variant_column], sort=False, observed=True)[
                "__response"
            ]
            .mean()
            .reset_index()
        )
    missing = int(unit_values["__response"].isna().sum())
    unit_values = unit_values.loc[unit_values["__response"].notna()]
    control_values = unit_values.loc[
        unit_values[variant_column].eq(control), "__response"
    ].to_numpy(float)
    treatment_values = unit_values.loc[
        unit_values[variant_column].eq(treatment), "__response"
    ].to_numpy(float)
    n_control = int(control_values.size)
    n_treatment = int(treatment_values.size)
    if not n_control or not n_treatment:
        raise ValueError("each monitoring group must contain an observed response")
    control_mean = float(np.mean(control_values))
    treatment_mean = float(np.mean(treatment_values))
    estimate = treatment_mean - control_mean
    if plan.metric_kind == "conversion":
        control_variance = control_mean * (1.0 - control_mean)
        treatment_variance = treatment_mean * (1.0 - treatment_mean)
    else:
        control_variance = (
            float(np.var(control_values, ddof=1)) if n_control > 1 else np.nan
        )
        treatment_variance = (
            float(np.var(treatment_values, ddof=1)) if n_treatment > 1 else np.nan
        )
    variance = (
        control_variance / n_control + treatment_variance / n_treatment
        if np.isfinite(control_variance) and np.isfinite(treatment_variance)
        else np.nan
    )
    standard_error = (
        float(np.sqrt(max(variance, 0.0))) if np.isfinite(variance) else np.nan
    )
    return (
        estimate,
        standard_error,
        control_mean,
        treatment_mean,
        n_control,
        n_treatment,
        missing,
    )


def _monitoring_z_statistic(effect: float, standard_error: float) -> float | None:
    if not np.isfinite(effect) or not np.isfinite(standard_error):
        return None
    if standard_error == 0:
        if effect == 0:
            return 0.0
        return float(math.copysign(1e12, effect))
    return float(effect / standard_error)


def update_monitoring(
    plan: MonitoringPlan,
    data: pd.DataFrame,
    *,
    information_fraction: float,
    state: MonitoringState | Mapping[str, Any] | str | bytes | bytearray | None = None,
    monitoring_state: (
        MonitoringState | Mapping[str, Any] | str | bytes | bytearray | None
    ) = None,
    unit: str | None = None,
    variant: str | None = None,
    response: str | None = None,
) -> MonitoringResult:
    """Process exactly one valid scheduled look and return resumable state.

    ``data`` is cumulative assignment data.  The rows are reduced to assignment
    units and the first ``plan.sample_sizes`` units for the requested look are
    analyzed.  A look outside the declared schedule, a repeated look, or a look
    after a stop is rejected before calculating a confirmatory statistic.
    """
    if not isinstance(plan, MonitoringPlan):
        raise TypeError("plan must be a MonitoringPlan")
    if state is not None and monitoring_state is not None:
        raise TypeError("provide state or monitoring_state, not both")
    persisted = state if state is not None else monitoring_state
    current_state = _monitoring_state_for_plan(plan, persisted)
    fraction = float(information_fraction)
    if not np.isfinite(fraction):
        raise ValueError("information_fraction must be finite")
    index = next(
        (
            index
            for index, scheduled in enumerate(plan.review_schedule)
            if math.isclose(fraction, scheduled, rel_tol=0, abs_tol=1e-12)
        ),
        None,
    )
    if index is None:
        raise ValueError("information_fraction is not in the review_schedule")
    state_looks = cast(Sequence[MonitoringLook], current_state.looks)
    if state_looks and fraction <= state_looks[-1].information_fraction:
        raise ValueError("look has already been accepted or is out of order")
    if current_state.stopped:
        raise ValueError("cannot update monitoring after it has stopped")

    target = plan.sample_sizes[index]
    snapshot, control, treatment, _ = _monitoring_unit_snapshot(
        plan,
        data,
        target,
        unit=unit,
        variant=variant,
        response=response,
    )
    (
        estimate,
        standard_error,
        control_mean,
        treatment_mean,
        n_control,
        n_treatment,
        missing,
    ) = _monitoring_estimate_table(
        plan,
        snapshot,
        control=control,
        treatment=treatment,
        unit=unit,
        variant=variant,
        response=response,
    )
    favorable_sign = 1.0 if plan.direction == "higher" else -1.0
    statistic_raw = _monitoring_z_statistic(estimate, standard_error)
    statistic = None if statistic_raw is None else float(favorable_sign * statistic_raw)
    boundary = float(plan.boundaries[index])
    if statistic is None:
        crossed = False
    else:
        crossed = bool(
            statistic >= boundary
            or (plan.alternative == "two-sided" and statistic <= -boundary)
        )
    if crossed and statistic is not None:
        decision = "stop_for_benefit" if statistic >= boundary else "stop_for_harm"
    elif index == len(plan.review_schedule) - 1:
        decision = "complete"
    else:
        decision = "continue"

    if (
        standard_error is not None
        and np.isfinite(standard_error)
        and statistic is not None
    ):
        critical = boundary
        lower = float(estimate - critical * standard_error)
        upper = float(estimate + critical * standard_error)
        if plan.alternative == "one-sided":
            p_value = float(stats.norm.sf(statistic))
        else:
            p_value = float(2.0 * stats.norm.sf(abs(statistic)))
    else:
        lower = upper = float("nan")
        p_value = float("nan")
    look = MonitoringLook(
        information_fraction=plan.review_schedule[index],
        sample_size=target,
        statistic=statistic,
        cumulative_information=plan.review_schedule[index],
        alpha_spending=plan.alpha_spending[index],
        boundary=boundary,
        decision=decision,
    )
    next_state = current_state.with_look(look)
    return MonitoringResult(
        plan=plan,
        state=next_state,
        information_fraction=plan.review_schedule[index],
        sample_size=target,
        statistic=statistic,
        estimate=float(estimate),
        standard_error=(
            None if not np.isfinite(standard_error) else float(standard_error)
        ),
        confidence_interval=(
            None if not np.isfinite(lower) else lower,
            None if not np.isfinite(upper) else upper,
        ),
        decision=decision,
        boundary=boundary,
        boundary_crossed=crossed,
        alpha_spending=float(plan.alpha_spending[index]),
        n_control=n_control,
        n_treatment=n_treatment,
        control_estimate=control_mean,
        treatment_estimate=treatment_mean,
        p_value=None if not np.isfinite(p_value) else p_value,
        missing_units=missing,
        analysis_units=n_control + n_treatment,
        inference={
            "method": "group_sequential_normal_approximation",
            "critical_value": boundary,
            "stopping_compatible": True,
            "alternative": plan.alternative,
            "direction": plan.direction,
        },
    )


@dataclass(frozen=True)
class AAMonitoringResult:
    """Simulation summary for a null A/A monitoring experiment.

    The two reported rates use the same simulated experiments.  ``fixed_closeout_rate``
    tests the final look only, while ``naive_peeking_rate`` declares a false positive
    when any of the scheduled looks crosses the ordinary unadjusted threshold.  The
    latter is intentionally labelled naive because it does not use a calibrated
    sequential boundary.
    """

    n_simulations: int
    n_looks: int
    per_look_sample_size: int
    null_rate: float
    alpha: float
    seed: int | None
    fixed_closeout_rate: float
    naive_peeking_rate: float
    fixed_closeout_standard_error: float
    naive_peeking_standard_error: float
    fixed_closeout_interval: tuple[float, float]
    naive_peeking_interval: tuple[float, float]
    lookwise_false_positive_rates: Sequence[float] = ()
    fixed_closeout_false_positives: int = 0
    naive_peeking_false_positives: int = 0
    stopping_rule: str = "first_significant"

    @property
    def final_only_rate(self) -> float:
        """False-positive rate from the single final closeout query."""
        return self.fixed_closeout_rate

    @property
    def fixed_horizon_rate(self) -> float:
        """Alias for the fixed-horizon closeout rate."""
        return self.fixed_closeout_rate

    @property
    def peeking_rate(self) -> float:
        """False-positive rate from the naive first-significant rule."""
        return self.naive_peeking_rate

    @property
    def fixed_closeout_uncertainty(self) -> float:
        """Monte Carlo standard error of the fixed-closeout rate."""
        return self.fixed_closeout_standard_error

    @property
    def naive_peeking_uncertainty(self) -> float:
        """Monte Carlo standard error of the naive-peeking rate."""
        return self.naive_peeking_standard_error

    @property
    def simulation_uncertainty(self) -> Mapping[str, Any]:
        """Return standard errors and intervals for both estimated rates."""
        return {
            "fixed_closeout_standard_error": self.fixed_closeout_standard_error,
            "naive_peeking_standard_error": self.naive_peeking_standard_error,
            "fixed_closeout_interval": self.fixed_closeout_interval,
            "naive_peeking_interval": self.naive_peeking_interval,
        }

    @property
    def inflation_ratio(self) -> float:
        """Ratio of naive-peeking to fixed-closeout false-positive rates."""
        if self.fixed_closeout_rate == 0:
            return float("inf") if self.naive_peeking_rate > 0 else 1.0
        return float(self.naive_peeking_rate / self.fixed_closeout_rate)

    def __iter__(self):
        """Support the case-06 ``peeking, final_only = ...`` idiom."""
        yield self.naive_peeking_rate
        yield self.fixed_closeout_rate

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible simulation report."""
        return {
            "n_simulations": self.n_simulations,
            "n_looks": self.n_looks,
            "per_look_sample_size": self.per_look_sample_size,
            "null_rate": self.null_rate,
            "alpha": self.alpha,
            "seed": self.seed,
            "fixed_closeout_rate": self.fixed_closeout_rate,
            "final_only_rate": self.final_only_rate,
            "fixed_horizon_rate": self.fixed_horizon_rate,
            "naive_peeking_rate": self.naive_peeking_rate,
            "peeking_rate": self.peeking_rate,
            "fixed_closeout_standard_error": self.fixed_closeout_standard_error,
            "naive_peeking_standard_error": self.naive_peeking_standard_error,
            "simulation_uncertainty": _json_value(self.simulation_uncertainty),
            "fixed_closeout_interval": list(self.fixed_closeout_interval),
            "naive_peeking_interval": list(self.naive_peeking_interval),
            "lookwise_false_positive_rates": list(self.lookwise_false_positive_rates),
            "fixed_closeout_false_positives": self.fixed_closeout_false_positives,
            "naive_peeking_false_positives": self.naive_peeking_false_positives,
            "stopping_rule": self.stopping_rule,
            "inflation_ratio": self.inflation_ratio,
        }

    as_dict = to_dict


# Descriptive aliases make the result discoverable from either simulation terminology.
AAMonitoringSimulation = AAMonitoringResult
AASimulationResult = AAMonitoringResult


def _simulation_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{label} must be an integer")
    value = int(value)
    if value < 1:
        raise ValueError(f"{label} must be positive")
    return value


def _simulation_probability(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a real number")
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be in [0, 1]")
    return value


def _simulation_alpha(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("alpha must be a real number")
    value = float(value)
    if not np.isfinite(value) or not 0 < value < 1:
        raise ValueError("alpha must be in (0, 1)")
    return value


def _wilson_interval(
    rate: float, n: int, *, level: float = 0.95
) -> tuple[float, float]:
    """Return a finite Wilson interval for a simulated binomial rate."""
    z = float(stats.norm.isf((1.0 - level) / 2.0))
    denominator = 1.0 + z**2 / n
    center = (rate + z**2 / (2.0 * n)) / denominator
    half_width = (
        z
        * math.sqrt(max(rate * (1.0 - rate) / n + z**2 / (4.0 * n**2), 0.0))
        / denominator
    )
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def _resolve_aa_simulation_arguments(
    n_simulations: int,
    n_looks: int,
    per_look: int,
    conversion_rate: float | None,
    *,
    n_sim: int | None,
    days: int | None,
    per_day: int | None,
    p: float | None,
) -> tuple[int, int, int, float]:
    """Resolve names used by the stored notebook case and the public API."""
    if n_sim is not None:
        if n_simulations != 2000 and int(n_simulations) != int(n_sim):
            raise TypeError("provide n_simulations or n_sim, not both")
        n_simulations = n_sim
    if days is not None:
        if n_looks != 14 and int(n_looks) != int(days):
            raise TypeError("provide n_looks or days, not both")
        n_looks = days
    if per_day is not None:
        if per_look != 3000 and int(per_look) != int(per_day):
            raise TypeError("provide per_look or per_day, not both")
        per_look = per_day
    if p is not None:
        if conversion_rate is not None:
            raise TypeError("provide conversion_rate or p, not both")
        conversion_rate = p
    if conversion_rate is None:
        conversion_rate = 0.04
    return (
        _simulation_integer(n_simulations, "n_simulations"),
        _simulation_integer(n_looks, "n_looks"),
        _simulation_integer(per_look, "per_look"),
        _simulation_probability(conversion_rate, "conversion_rate"),
    )


def simulate_aa_monitoring(
    n_simulations: int = 2000,
    n_looks: int = 14,
    per_look: int = 3000,
    conversion_rate: float | None = None,
    alpha: float = 0.05,
    seed: int | np.integer | None = 3,
    *,
    n_sim: int | None = None,
    days: int | None = None,
    per_day: int | None = None,
    p: float | None = None,
    stopping_rule: str = "first_significant",
    random_state: np.random.Generator | None = None,
) -> AAMonitoringResult:
    """Simulate A/A monitoring and quantify the cost of naive peeking.

    Each group receives independent binomial outcomes at every look.  The outcomes
    are accumulated over looks, matching the stored case-06 reference simulation.
    ``fixed_closeout_rate`` evaluates only the final look.  ``naive_peeking_rate``
    evaluates the invalid rule that stops after the first ordinary two-sided
    p-value below ``alpha``.  Neither rate is a replacement for a planned
    group-sequential analysis.

    ``days``, ``per_day``, ``p`` and ``n_sim`` are compatibility names for the
    stored notebook example.  A supplied ``random_state`` takes precedence over
    ``seed`` and is not mutated outside this simulation.
    """
    n_simulations, n_looks, per_look, null_rate = _resolve_aa_simulation_arguments(
        n_simulations,
        n_looks,
        per_look,
        conversion_rate,
        n_sim=n_sim,
        days=days,
        per_day=per_day,
        p=p,
    )
    alpha_value = _simulation_alpha(alpha)
    if not isinstance(stopping_rule, str):
        raise TypeError("stopping_rule must be a string")
    normalized_rule = stopping_rule.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized_rule not in {"first_significant", "naive_peeking", "any_significant"}:
        raise ValueError("stopping_rule must be 'first_significant' for naive peeking")
    if random_state is not None and not isinstance(random_state, np.random.Generator):
        raise TypeError("random_state must be a numpy.random.Generator")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
    ):
        raise TypeError("seed must be an integer or None")
    rng = random_state if random_state is not None else np.random.default_rng(seed)

    # Keep this order and calculation aligned with the reproducible case-06 output.
    control = rng.binomial(per_look, null_rate, size=(n_simulations, n_looks)).cumsum(
        axis=1
    )
    treatment = rng.binomial(per_look, null_rate, size=(n_simulations, n_looks)).cumsum(
        axis=1
    )
    sample_sizes = per_look * np.arange(1, n_looks + 1, dtype=float)
    control_rate = control / sample_sizes
    treatment_rate = treatment / sample_sizes
    pooled = (control + treatment) / (2.0 * sample_sizes)
    variance = pooled * (1.0 - pooled) * 2.0 / sample_sizes
    standard_error = np.sqrt(np.maximum(variance, 0.0))
    difference = treatment_rate - control_rate
    z_statistic = np.divide(
        difference,
        standard_error,
        out=np.zeros_like(difference, dtype=float),
        where=standard_error > 0,
    )
    p_values = 2.0 * stats.norm.sf(np.abs(z_statistic))
    significant = p_values < alpha_value
    closeout_flags = significant[:, -1]
    peeking_flags = significant.any(axis=1)
    fixed_count = int(closeout_flags.sum())
    peeking_count = int(peeking_flags.sum())
    fixed_rate = float(closeout_flags.mean())
    peeking_rate = float(peeking_flags.mean())
    lookwise = tuple(float(value) for value in significant.mean(axis=0))
    seed_value = None if seed is None else int(seed)
    return AAMonitoringResult(
        n_simulations=n_simulations,
        n_looks=n_looks,
        per_look_sample_size=per_look,
        null_rate=null_rate,
        alpha=alpha_value,
        seed=seed_value,
        fixed_closeout_rate=fixed_rate,
        naive_peeking_rate=peeking_rate,
        fixed_closeout_standard_error=float(
            math.sqrt(max(fixed_rate * (1.0 - fixed_rate) / n_simulations, 0.0))
        ),
        naive_peeking_standard_error=float(
            math.sqrt(max(peeking_rate * (1.0 - peeking_rate) / n_simulations, 0.0))
        ),
        fixed_closeout_interval=_wilson_interval(fixed_rate, n_simulations),
        naive_peeking_interval=_wilson_interval(peeking_rate, n_simulations),
        lookwise_false_positive_rates=lookwise,
        fixed_closeout_false_positives=fixed_count,
        naive_peeking_false_positives=peeking_count,
        stopping_rule=(
            "first_significant"
            if normalized_rule in {"first_significant", "naive_peeking"}
            else normalized_rule
        ),
    )


def compare_fixed_closeout_to_naive_peeking(**kwargs: Any) -> AAMonitoringResult:
    """Compare one planned final query with an invalid repeated-peeking rule."""
    return simulate_aa_monitoring(**kwargs)


# Short aliases cover the terminology used in the stored A/A example and reports.
simulate_aa_false_positive_rates = simulate_aa_monitoring
aa_monitoring_simulation = simulate_aa_monitoring
aa_false_positive_rates = simulate_aa_monitoring
compare_fixed_closeout_naive_peeking = compare_fixed_closeout_to_naive_peeking
fixed_closeout_vs_naive_peeking = compare_fixed_closeout_to_naive_peeking


def independent_boundary_reference(
    review_schedule: Sequence[float] | MonitoringPlan | None = None,
    *,
    information_fractions: Sequence[float] | None = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> tuple[float, ...]:
    """Calculate O'Brien--Fleming boundaries without the production helper.

    This reference uses the direct critical-value definition
    ``z_(1-alpha/tails) / sqrt(information_fraction)``.  It intentionally does
    not call :func:`lan_de_mets_alpha_spending` or
    :func:`obrien_fleming_boundaries`, allowing tests and audits to compare the
    planned values with an independent calculation.
    """
    if isinstance(review_schedule, MonitoringPlan):
        if information_fractions is not None:
            raise TypeError("information_fractions cannot accompany a MonitoringPlan")
        schedule = review_schedule.review_schedule
        alpha = review_schedule.alpha if alpha == 0.05 else alpha
        alternative = (
            review_schedule.alternative if alternative == "two-sided" else alternative
        )
    else:
        schedule = _monitoring_schedule_argument(review_schedule, information_fractions)
    alpha_value = _monitoring_alpha(alpha)
    alternative_name = _monitoring_alternative(alternative)
    tails = 2.0 if alternative_name == "two-sided" else 1.0
    critical_value = float(stats.norm.isf(alpha_value / tails))
    return tuple(critical_value / math.sqrt(float(fraction)) for fraction in schedule)


@dataclass(frozen=True)
class MonitoringBoundaryReference:
    """Independent boundary comparison for a monitoring schedule."""

    review_schedule: tuple[float, ...]
    planned_boundaries: tuple[float, ...]
    reference_boundaries: tuple[float, ...]
    absolute_differences: tuple[float, ...]
    tolerance: float

    @property
    def max_absolute_difference(self) -> float:
        """Largest absolute difference between planned and reference values."""
        return max(self.absolute_differences, default=0.0)

    @property
    def matches(self) -> bool:
        """Whether every planned boundary agrees within ``tolerance``."""
        return self.max_absolute_difference <= self.tolerance

    @property
    def passed(self) -> bool:
        """Alias for :attr:`matches` used by validation reports."""
        return self.matches

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible boundary audit."""
        return {
            "review_schedule": list(self.review_schedule),
            "planned_boundaries": list(self.planned_boundaries),
            "reference_boundaries": list(self.reference_boundaries),
            "absolute_differences": list(self.absolute_differences),
            "max_absolute_difference": self.max_absolute_difference,
            "tolerance": self.tolerance,
            "matches": self.matches,
            "passed": self.passed,
        }

    as_dict = to_dict


def check_monitoring_boundaries(
    plan_or_schedule: MonitoringPlan | Sequence[float],
    *,
    alpha: float | None = None,
    alternative: str | None = None,
    tolerance: float = 1e-10,
) -> MonitoringBoundaryReference:
    """Audit planned boundaries against an independent direct calculation."""
    if isinstance(plan_or_schedule, MonitoringPlan):
        schedule = tuple(plan_or_schedule.review_schedule)
        planned = tuple(plan_or_schedule.boundaries)
        alpha_value = plan_or_schedule.alpha if alpha is None else alpha
        alternative_value = (
            plan_or_schedule.alternative if alternative is None else alternative
        )
    else:
        schedule = validate_review_schedule(plan_or_schedule)
        alpha_value = 0.05 if alpha is None else alpha
        alternative_value = "two-sided" if alternative is None else alternative
        planned = obrien_fleming_boundaries(
            schedule, alpha=alpha_value, alternative=alternative_value
        )
    tolerance_value = float(tolerance)
    if not np.isfinite(tolerance_value) or tolerance_value < 0:
        raise ValueError("tolerance must be a finite non-negative number")
    reference = independent_boundary_reference(
        schedule, alpha=alpha_value, alternative=alternative_value
    )
    differences = tuple(abs(left - right) for left, right in zip(planned, reference))
    return MonitoringBoundaryReference(
        review_schedule=schedule,
        planned_boundaries=planned,
        reference_boundaries=reference,
        absolute_differences=differences,
        tolerance=tolerance_value,
    )


# Aliases keep the independent calculation useful in tests and audit code.
reference_monitoring_boundaries = independent_boundary_reference
independent_obrien_fleming_boundaries = independent_boundary_reference
compare_monitoring_boundaries = check_monitoring_boundaries
verify_monitoring_boundaries = check_monitoring_boundaries


@dataclass(frozen=True)
class StageRun:
    """One immutable stage-run revision with a stable run identifier."""

    run_id: str = dataclass_field(default_factory=lambda: str(uuid.uuid4()))
    stage: str = "exploration"
    date: Any = dataclass_field(default_factory=lambda: datetime.now(timezone.utc))
    block: str | None = None
    conditions: Mapping[str, Any] = dataclass_field(default_factory=dict)
    response: Any = None
    status: str = "proposed"
    cost: float | None = None
    previous_value: Any = None
    correction_reason: str | None = None
    revision: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _record_text("run_id", str(self.run_id)))
        object.__setattr__(self, "stage", _record_text("stage", self.stage))
        object.__setattr__(self, "date", _record_timestamp(self.date))
        if self.block is not None:
            object.__setattr__(self, "block", _record_text("block", str(self.block)))
        if not isinstance(self.conditions, Mapping):
            raise TypeError("conditions must be a mapping")
        object.__setattr__(
            self, "conditions", MappingProxyType(_record_json_value(self.conditions))
        )
        object.__setattr__(self, "response", _record_json_value(self.response))
        status = _record_text("status", self.status).lower()
        if status not in {"proposed", "executed", "failed", "pending", "corrected"}:
            raise ValueError(
                "status must be proposed, executed, failed, pending or corrected"
            )
        object.__setattr__(self, "status", status)
        if self.cost is not None:
            object.__setattr__(
                self, "cost", _record_float("cost", self.cost, nonnegative=True)
            )
        object.__setattr__(
            self, "previous_value", _record_json_value(self.previous_value)
        )
        if self.correction_reason is not None:
            object.__setattr__(
                self,
                "correction_reason",
                _record_text("correction_reason", self.correction_reason),
            )
        if isinstance(self.revision, bool) or not isinstance(
            self.revision, (int, np.integer)
        ):
            raise TypeError("revision must be an integer")
        if int(self.revision) < 0:
            raise ValueError("revision must be non-negative")
        object.__setattr__(self, "revision", int(self.revision))

    def to_dict(self) -> dict[str, Any]:
        """Serialize a stage-run revision."""
        return {
            "run_id": self.run_id,
            "stage": self.stage,
            "date": self.date,
            "block": self.block,
            "conditions": _record_json_value(self.conditions),
            "response": _record_json_value(self.response),
            "status": self.status,
            "cost": self.cost,
            "previous_value": _record_json_value(self.previous_value),
            "correction_reason": self.correction_reason,
            "revision": self.revision,
        }

    as_dict = to_dict

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "StageRun":
        """Restore a stage-run revision from serialized values."""
        if not isinstance(value, Mapping):
            raise TypeError("stage run must be a mapping")
        return cls(**dict(value))


@dataclass(frozen=True)
class StageCorrection:
    """An append-only correction record for one field of a stage run."""

    run_id: str
    field: str
    previous_value: Any
    corrected_value: Any
    reason: str
    correction_id: str = dataclass_field(default_factory=lambda: str(uuid.uuid4()))
    corrected_at: Any = dataclass_field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    revision: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _record_text("run_id", str(self.run_id)))
        object.__setattr__(self, "field", _record_text("field", self.field))
        object.__setattr__(self, "reason", _record_text("reason", self.reason))
        object.__setattr__(
            self,
            "correction_id",
            _record_text("correction_id", str(self.correction_id)),
        )
        object.__setattr__(self, "corrected_at", _record_timestamp(self.corrected_at))
        object.__setattr__(
            self, "previous_value", _record_json_value(self.previous_value)
        )
        object.__setattr__(
            self, "corrected_value", _record_json_value(self.corrected_value)
        )
        if isinstance(self.revision, bool) or not isinstance(
            self.revision, (int, np.integer)
        ):
            raise TypeError("revision must be an integer")
        if int(self.revision) < 1:
            raise ValueError("correction revision must be positive")
        object.__setattr__(self, "revision", int(self.revision))

    def to_dict(self) -> dict[str, Any]:
        """Serialize an append-only correction record."""
        return {
            "run_id": self.run_id,
            "field": self.field,
            "previous_value": _record_json_value(self.previous_value),
            "corrected_value": _record_json_value(self.corrected_value),
            "reason": self.reason,
            "correction_id": self.correction_id,
            "corrected_at": self.corrected_at,
            "revision": self.revision,
        }

    as_dict = to_dict

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "StageCorrection":
        """Restore a correction record from serialized values."""
        if not isinstance(value, Mapping):
            raise TypeError("stage correction must be a mapping")
        return cls(**dict(value))


@dataclass(frozen=True)
class StageContinuation:
    """One continuation option returned when a staged experiment is paused.

    A continuation references existing run identifiers when the history already
    contains work that can be completed or repeated.  It does not append a run or
    change the history; callers can review the option before recording a new run.
    """

    stage: str
    source_status: str
    action: str
    uncertainty_reduced: str
    run_ids: Sequence[str] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "stage", _record_text("stage", self.stage))
        source_status = _record_text("source_status", self.source_status).lower()
        if source_status not in {
            "proposed",
            "executed",
            "failed",
            "pending",
            "corrected",
        }:
            raise ValueError(
                "source_status must be proposed, executed, failed, pending or corrected"
            )
        object.__setattr__(self, "source_status", source_status)
        object.__setattr__(self, "action", _record_text("action", self.action))
        object.__setattr__(
            self,
            "uncertainty_reduced",
            _record_text("uncertainty_reduced", self.uncertainty_reduced),
        )
        values: tuple[str, ...]
        if isinstance(self.run_ids, str):
            values = (self.run_ids,)
        else:
            values = tuple(self.run_ids)
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("run_ids must contain non-empty strings")
        if len(set(values)) != len(values):
            raise ValueError("run_ids must not contain duplicates")
        object.__setattr__(self, "run_ids", tuple(value.strip() for value in values))

    @property
    def status(self) -> str:
        """Status of the runs that motivate this continuation."""
        return self.source_status

    @property
    def uncertainty(self) -> str:
        """Short alias for the uncertainty named by this continuation."""
        return self.uncertainty_reduced

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "source_status": self.source_status,
            "action": self.action,
            "uncertainty_reduced": self.uncertainty_reduced,
            "run_ids": list(self.run_ids),
        }

    as_dict = to_dict

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "StageContinuation":
        if not isinstance(value, Mapping):
            raise TypeError("stage continuation must be a mapping")
        return cls(**dict(value))


@dataclass(frozen=True)
class StageProposal:
    """Serializable next-action proposal for a paused stage.

    ``candidates`` are advisory only.  They identify the uncertainty reduced by
    each continuation while leaving the append-only :class:`StageHistory` intact.
    """

    stage: str
    paused: bool
    next_action: str
    candidates: Sequence[StageContinuation | Mapping[str, Any]] = ()
    model: str | None = None
    status_counts: Mapping[str, int] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "stage", _record_text("stage", self.stage))
        if not isinstance(self.paused, (bool, np.bool_)):
            raise TypeError("paused must be a boolean")
        object.__setattr__(self, "paused", bool(self.paused))
        object.__setattr__(
            self, "next_action", _record_text("next_action", self.next_action)
        )
        candidates: tuple[StageContinuation, ...] = tuple(
            (
                item
                if isinstance(item, StageContinuation)
                else StageContinuation.from_dict(item)
            )
            for item in self.candidates
        )
        object.__setattr__(self, "candidates", candidates)
        if self.model is not None:
            object.__setattr__(self, "model", _record_text("model", self.model))
        allowed = {"proposed", "executed", "failed", "pending", "corrected"}
        counts = {status: 0 for status in allowed}
        for status, count in dict(self.status_counts).items():
            if status not in allowed:
                raise ValueError(f"unknown stage status: {status!r}")
            if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
                raise TypeError("status_counts values must be integers")
            if int(count) < 0:
                raise ValueError("status_counts values must be non-negative")
            counts[status] = int(count)
        object.__setattr__(self, "status_counts", MappingProxyType(counts))

    def to_dict(self) -> dict[str, Any]:
        candidates = cast(Sequence[StageContinuation], self.candidates)
        return {
            "stage": self.stage,
            "paused": self.paused,
            "next_action": self.next_action,
            "candidates": [item.to_dict() for item in candidates],
            "model": self.model,
            "status_counts": dict(self.status_counts),
        }

    as_dict = to_dict

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "StageProposal":
        if not isinstance(value, Mapping):
            raise TypeError("stage proposal must be a mapping")
        return cls(**dict(value))

    @classmethod
    def from_json(cls, value: str | bytes | bytearray) -> "StageProposal":
        if isinstance(value, (bytes, bytearray)):
            value = value.decode("utf-8")
        if not isinstance(value, str):
            raise TypeError("JSON proposal must be text or bytes")
        return cls.from_dict(json.loads(value))


@dataclass(frozen=True)
class StageHistory:
    """Append-only stage-run revisions and their correction records."""

    runs: Sequence[StageRun | Mapping[str, Any]] = ()
    corrections: Sequence[StageCorrection | Mapping[str, Any]] = ()
    history_version: str = "1"

    def __post_init__(self) -> None:
        runs: tuple[StageRun, ...] = tuple(
            run if isinstance(run, StageRun) else StageRun.from_dict(run)
            for run in self.runs
        )
        corrections: tuple[StageCorrection, ...] = tuple(
            (
                correction
                if isinstance(correction, StageCorrection)
                else StageCorrection.from_dict(correction)
            )
            for correction in self.corrections
        )
        revisions: dict[str, set[int]] = {}
        for run in runs:
            if run.revision in revisions.setdefault(run.run_id, set()):
                raise ValueError("a run revision can occur only once in StageHistory")
            revisions[run.run_id].add(run.revision)
        if len({item.correction_id for item in corrections}) != len(corrections):
            raise ValueError("correction_id values must be unique")
        if any(item.run_id not in revisions for item in corrections):
            raise ValueError("every correction must reference a stored run_id")
        object.__setattr__(self, "runs", runs)
        object.__setattr__(self, "corrections", corrections)
        object.__setattr__(
            self,
            "history_version",
            _record_text("history_version", self.history_version),
        )

    @property
    def run_ids(self) -> tuple[str, ...]:
        """Stable run identifiers in first-record order."""
        runs = cast(Sequence[StageRun], self.runs)
        return tuple(dict.fromkeys(run.run_id for run in runs))

    @property
    def current_runs(self) -> tuple[StageRun, ...]:
        """Latest revision for each stable run identifier."""
        latest: dict[str, StageRun] = {}
        order: list[str] = []
        runs = cast(Sequence[StageRun], self.runs)
        for run in runs:
            if run.run_id not in latest:
                order.append(run.run_id)
            if run.run_id not in latest or run.revision > latest[run.run_id].revision:
                latest[run.run_id] = run
        return tuple(latest[run_id] for run_id in order)

    @property
    def corrected_runs(self) -> tuple[StageRun, ...]:
        """Current revisions whose status is ``corrected``."""
        return tuple(run for run in self.current_runs if run.status == "corrected")

    @property
    def status_counts(self) -> Mapping[str, int]:
        """Count current runs without collapsing corrected status."""
        counts = {
            status: 0
            for status in ("proposed", "executed", "failed", "pending", "corrected")
        }
        for run in self.current_runs:
            counts[run.status] += 1
        return MappingProxyType(counts)

    def to_frame(self, *, all_revisions: bool = False) -> pd.DataFrame:
        """Return current runs, or every revision, as a report table."""
        runs = cast(Sequence[StageRun], self.runs)
        records = runs if all_revisions else self.current_runs
        return pd.DataFrame([run.to_dict() for run in records])

    def append_run(self, run: StageRun | Mapping[str, Any]) -> "StageHistory":
        """Return a new history with one new stable run appended."""
        record = run if isinstance(run, StageRun) else StageRun.from_dict(run)
        if record.run_id in self.run_ids:
            raise ValueError(f"run_id already exists: {record.run_id}")
        return StageHistory(
            (*self.runs, record), self.corrections, self.history_version
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize all revisions and corrections in append order."""
        runs = cast(Sequence[StageRun], self.runs)
        corrections = cast(Sequence[StageCorrection], self.corrections)
        return {
            "runs": [run.to_dict() for run in runs],
            "corrections": [item.to_dict() for item in corrections],
            "history_version": self.history_version,
        }

    as_dict = to_dict

    def to_json(self, **kwargs: Any) -> str:
        """Serialize the complete history as JSON text."""
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "StageHistory":
        """Restore history from serialized values."""
        if not isinstance(value, Mapping):
            raise TypeError("stage history must be a mapping")
        payload = dict(value)
        payload.setdefault("history_version", "1")
        return cls(**payload)

    @classmethod
    def from_json(cls, value: str | bytes | bytearray) -> "StageHistory":
        """Restore history from JSON text."""
        if isinstance(value, (bytes, bytearray)):
            value = value.decode("utf-8")
        if not isinstance(value, str):
            raise TypeError("JSON history must be text or bytes")
        return cls.from_dict(json.loads(value))


def propose_next_stage(
    history: StageHistory, *, model: str | None = None
) -> StageProposal:
    """Propose continuations for a paused stage without changing its history.

    The proposal is intentionally conservative because no response-surface model is
    fitted by this task.  It prioritizes unresolved observations, then failed runs,
    corrected measurements and finally replication of executed runs.  Every option
    names the uncertainty it would reduce and references the motivating run IDs.
    """
    if not isinstance(history, StageHistory):
        raise TypeError("history must be a StageHistory")

    if history.runs:
        history_runs = cast(Sequence[StageRun], history.runs)
        stage = history_runs[-1].stage
    else:
        stage = "exploration"
    current = tuple(run for run in history.current_runs if run.stage == stage)
    status_order = ("pending", "proposed", "failed", "corrected", "executed")
    action_text = {
        "pending": "Complete pending stage runs before reviewing the stage",
        "proposed": "Execute the proposed stage runs before closing the stage",
        "failed": "Repeat or diagnose failed stage runs before drawing a conclusion",
        "corrected": "Verify corrected measurements before using the stage model",
        "executed": "Replicate an executed condition to quantify process variation",
    }
    uncertainty_text = {
        "pending": "the outcome and execution status of assigned pending conditions",
        "proposed": "the response at planned conditions that has not been observed",
        "failed": "whether the failure reflects the process or a measurement problem",
        "corrected": "whether the corrected measurement is stable enough for analysis",
        "executed": "within-condition repeatability and residual process variation",
    }
    candidates: list[StageContinuation] = []
    for status in status_order:
        run_ids = tuple(run.run_id for run in current if run.status == status)
        if not run_ids:
            continue
        action = action_text[status]
        uncertainty = uncertainty_text[status]
        if model is not None:
            action = f"{action} for the {model} review"
            uncertainty = f"{uncertainty} in the {model} review"
        candidates.append(
            StageContinuation(
                stage=stage,
                source_status=status,
                action=action,
                uncertainty_reduced=uncertainty,
                run_ids=run_ids,
            )
        )

    if not candidates:
        action = "Plan an exploratory stage run to establish a response baseline"
        uncertainty = "the baseline response and the initial process variation"
        if model is not None:
            action = f"{action} for the {model} review"
            uncertainty = f"{uncertainty} in the {model} review"
        candidates.append(
            StageContinuation(
                stage=stage,
                source_status="proposed",
                action=action,
                uncertainty_reduced=uncertainty,
            )
        )

    return StageProposal(
        stage=stage,
        paused=True,
        next_action=candidates[0].action,
        candidates=tuple(candidates),
        model=model,
        status_counts={
            status: sum(run.status == status for run in current)
            for status in ("proposed", "executed", "failed", "pending", "corrected")
        },
    )


def open_stage_history(
    data: pd.DataFrame | Mapping[str, Any] | None = None,
) -> StageHistory:
    """Create an empty or serialized stage history, or load a run DataFrame."""
    if data is None:
        return StageHistory()
    if isinstance(data, StageHistory):
        return data
    if isinstance(data, Mapping):
        return (
            StageHistory.from_dict(data)
            if "runs" in data
            else StageHistory().append_run(data)
        )
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame, mapping or None")
    history = StageHistory()
    for row in data.to_dict(orient="records"):
        clean = {}
        for key, value in row.items():
            missing = pd.isna(value)
            if not isinstance(missing, (bool, np.bool_)) or not bool(missing):
                clean[key] = value
        history = history.append_run(clean)
    return history


def record_stage_run(
    history: StageHistory, run: StageRun | Mapping[str, Any]
) -> StageHistory:
    """Append a proposed, executed, failed or pending run to a history."""
    if not isinstance(history, StageHistory):
        raise TypeError("history must be a StageHistory")
    return history.append_run(run)


def correct_stage_run(
    history: StageHistory,
    run_id: str,
    updates: Mapping[str, Any] | str | None = None,
    value: Any = _MISSING,
    reason: str | None = None,
    *,
    field: str | None = None,
    corrected_at: Any = None,
) -> StageHistory:
    """Append corrections while retaining the prior run revision and values."""
    if not isinstance(history, StageHistory):
        raise TypeError("history must be a StageHistory")
    run_id = _record_text("run_id", str(run_id))
    current = next((run for run in history.current_runs if run.run_id == run_id), None)
    if current is None:
        raise KeyError(run_id)
    if reason is None:
        raise TypeError("reason is required for a correction")
    reason = _record_text("reason", reason)
    if field is not None:
        if updates is not None:
            raise TypeError("provide field or updates, not both")
        updates = field
    if updates is None:
        raise TypeError("updates or field is required")
    if isinstance(updates, str):
        if value is _MISSING:
            raise TypeError("value is required when correcting one field")
        changes = {updates: value}
    else:
        if value is not _MISSING:
            raise TypeError("value is only valid when updates is a field name")
        if not isinstance(updates, Mapping) or not updates:
            raise TypeError("updates must be a non-empty mapping")
        changes = dict(updates)
    allowed = {"stage", "date", "block", "conditions", "response", "status", "cost"}
    unknown = set(changes) - allowed
    if unknown:
        raise ValueError(f"fields cannot be corrected: {sorted(unknown)[0]}")
    previous = {name: _record_json_value(getattr(current, name)) for name in changes}
    revision = current.revision + 1
    corrections = list(history.corrections)
    corrections.extend(
        StageCorrection(
            run_id=run_id,
            field=name,
            previous_value=previous[name],
            corrected_value=corrected,
            reason=reason,
            corrected_at=corrected_at,
            revision=revision,
        )
        for name, corrected in changes.items()
    )
    payload = current.to_dict()
    payload.update(changes)
    payload.update(
        {
            "revision": revision,
            "status": "corrected",
            "previous_value": (
                next(iter(previous.values())) if len(previous) == 1 else previous
            ),
            "correction_reason": reason,
        }
    )
    corrected = StageRun.from_dict(payload)
    return StageHistory(
        (*history.runs, corrected), tuple(corrections), history.history_version
    )


def correct_stage_value(
    history: StageHistory,
    run_id: str,
    field: str,
    value: Any,
    *,
    reason: str,
    corrected_at: Any = None,
) -> StageHistory:
    """Append one field correction to a stage history."""
    return correct_stage_run(
        history, run_id, field, value, reason, corrected_at=corrected_at
    )


# ---------------------------------------------------------------------------
# Assignment-unit precision adjustment


def _precision_columns(value: str | Sequence[str], label: str) -> tuple[str, ...]:
    """Normalize one or more numeric precision-adjustment columns."""
    columns = _column_names(value, label)
    if not columns:
        raise ValueError(f"{label} must contain at least one column")
    return columns


def _precision_numeric_frame(
    data: pd.DataFrame, columns: Sequence[str]
) -> pd.DataFrame:
    """Convert analysis columns to numeric values without silently coercing text."""
    result = data.copy()
    for column in columns:
        values = pd.to_numeric(result[column], errors="coerce")
        invalid = result[column].notna() & values.isna()
        if bool(invalid.any()):
            raise TypeError(f"{column!r} must contain numeric values")
        result[column] = values.astype(float)
    return result


def _precision_effect_stats(
    treatment_values: np.ndarray,
    control_values: np.ndarray,
    level: float,
) -> dict[str, float]:
    """Estimate a difference in means and a Welch confidence interval."""
    treatment_values = np.asarray(treatment_values, dtype=float)
    control_values = np.asarray(control_values, dtype=float)
    treatment_values = treatment_values[np.isfinite(treatment_values)]
    control_values = control_values[np.isfinite(control_values)]
    n_treatment = int(treatment_values.size)
    n_control = int(control_values.size)
    treatment_mean = float(np.mean(treatment_values)) if n_treatment else np.nan
    control_mean = float(np.mean(control_values)) if n_control else np.nan
    effect = treatment_mean - control_mean if n_treatment and n_control else np.nan
    treatment_variance = (
        float(np.var(treatment_values, ddof=1)) if n_treatment > 1 else np.nan
    )
    control_variance = (
        float(np.var(control_values, ddof=1)) if n_control > 1 else np.nan
    )
    if np.isfinite(treatment_variance) and np.isfinite(control_variance):
        variance = treatment_variance / n_treatment + control_variance / n_control
    else:
        variance = np.nan
    standard_error = float(np.sqrt(variance)) if np.isfinite(variance) else np.nan
    if np.isfinite(variance) and variance > 0:
        denominator = (treatment_variance / n_treatment) ** 2 / (n_treatment - 1) + (
            control_variance / n_control
        ) ** 2 / (n_control - 1)
        degrees_of_freedom = (
            float(variance**2 / denominator) if denominator > 0 else np.nan
        )
        critical = (
            float(stats.t.ppf(1 - (1 - level) / 2, degrees_of_freedom))
            if np.isfinite(degrees_of_freedom)
            else np.nan
        )
    elif np.isfinite(variance) and variance == 0 and n_treatment and n_control:
        degrees_of_freedom = np.inf
        critical = float(stats.norm.ppf(1 - (1 - level) / 2))
    else:
        degrees_of_freedom = np.nan
        critical = np.nan
    lower = effect - critical * standard_error if np.isfinite(critical) else np.nan
    upper = effect + critical * standard_error if np.isfinite(critical) else np.nan
    return {
        "effect": effect,
        "lower": float(lower),
        "upper": float(upper),
        "variance": float(variance),
        "std_error": standard_error,
        "degrees_of_freedom": degrees_of_freedom,
        "n": float(min(n_treatment, n_control)),
        "n_treatment": float(n_treatment),
        "n_control": float(n_control),
        "treatment_mean": treatment_mean,
        "control_mean": control_mean,
    }


def _precision_effect_value(table: pd.DataFrame, column: str) -> Any:
    """Return a scalar for one contrast and a treatment mapping otherwise."""
    if table.empty:
        return np.nan
    if len(table) == 1:
        return table.iloc[0][column]
    return table.set_index("treatment")[column].to_dict()


@dataclass(frozen=True)
class PrecisionResult:
    """Raw and CUPED-style assignment-unit effects.

    ``effects`` contains one row for each non-control value in the treatment column.
    Variances are variances of the estimated treatment contrast, not variances of the
    underlying outcomes.  ``observed_variance_ratio`` is adjusted variance divided by
    raw variance, so values below one indicate an observed precision improvement.
    """

    effects: pd.DataFrame
    unit_data: pd.DataFrame
    missing_counts: pd.DataFrame
    validation: AssignmentPanelValidation
    response: str
    treatment: str
    unit: str
    history_columns: tuple[str, ...]
    correlations: Mapping[str, float]
    theta: Mapping[str, float]
    level: float = 0.95
    missing: str = "exclude"
    control: Any = None
    warnings: tuple[str, ...] = ()

    @property
    def status(self) -> str:
        """Return ``review_data`` when validation found missingness or timing issues."""
        return self.validation.status

    @property
    def contrasts(self) -> pd.DataFrame:
        """Alias for the contrast table."""
        return self.effects.copy()

    @property
    def effect_table(self) -> pd.DataFrame:
        """Alias for the contrast table used by report consumers."""
        return self.contrasts

    @property
    def correlation(self) -> Any:
        """Correlation for the history column, or a mapping for multiple columns."""
        if len(self.history_columns) == 1:
            return float(self.correlations.get(self.history_columns[0], np.nan))
        return dict(self.correlations)

    @property
    def raw_effect(self) -> Any:
        return _precision_effect_value(self.effects, "raw_effect")

    @property
    def adjusted_effect(self) -> Any:
        return _precision_effect_value(self.effects, "adjusted_effect")

    @property
    def raw_interval(self) -> Any:
        if self.effects.empty:
            return (np.nan, np.nan)
        if len(self.effects) == 1:
            row = self.effects.iloc[0]
            return (float(row["raw_lower"]), float(row["raw_upper"]))
        return {
            row.treatment: (float(row.raw_lower), float(row.raw_upper))
            for row in self.effects.itertuples()
        }

    @property
    def adjusted_interval(self) -> Any:
        if self.effects.empty:
            return (np.nan, np.nan)
        if len(self.effects) == 1:
            row = self.effects.iloc[0]
            return (float(row["adjusted_lower"]), float(row["adjusted_upper"]))
        return {
            row.treatment: (float(row.adjusted_lower), float(row.adjusted_upper))
            for row in self.effects.itertuples()
        }

    @property
    def raw_confidence_interval(self) -> Any:
        return self.raw_interval

    @property
    def adjusted_confidence_interval(self) -> Any:
        return self.adjusted_interval

    @property
    def raw_variance(self) -> Any:
        return _precision_effect_value(self.effects, "raw_variance")

    @property
    def adjusted_variance(self) -> Any:
        return _precision_effect_value(self.effects, "adjusted_variance")

    @property
    def observed_variance_ratio(self) -> Any:
        return _precision_effect_value(self.effects, "observed_variance_ratio")

    @property
    def variance_ratio(self) -> Any:
        return self.observed_variance_ratio

    @property
    def variance_reduction_observed(self) -> Any:
        return _precision_effect_value(self.effects, "variance_reduction_observed")

    @property
    def raw_std_error(self) -> Any:
        return _precision_effect_value(self.effects, "raw_std_error")

    @property
    def adjusted_std_error(self) -> Any:
        return _precision_effect_value(self.effects, "adjusted_std_error")

    @property
    def n_treatment(self) -> Any:
        return _precision_effect_value(self.effects, "n_treatment")

    @property
    def n_control(self) -> Any:
        return _precision_effect_value(self.effects, "n_control")

    def to_dict(self) -> dict[str, Any]:
        """Return estimates, missingness and assumptions as JSON-compatible data."""
        return {
            "response": self.response,
            "treatment": self.treatment,
            "unit": self.unit,
            "control": _json_value(self.control),
            "history": list(self.history_columns),
            "level": self.level,
            "missing": self.missing,
            "correlations": _json_value(dict(self.correlations)),
            "theta": _json_value(dict(self.theta)),
            "effects": _records(self.effects),
            "unit_data": _records(self.unit_data),
            "missing_counts": _records(self.missing_counts),
            "status": self.status,
            "warnings": list(self.warnings),
        }

    as_dict = to_dict


def precision_adjust(
    data: pd.DataFrame,
    response: str,
    treatment: str,
    history: str | Sequence[str],
    unit: str = "unit_id",
    *,
    covariates: Sequence[str] = (),
    missing: str = "exclude",
    level: float = 0.95,
    control: Any = None,
    post_treatment_covariates: Sequence[str] = (),
    post_treatment: Sequence[str] = (),
    covariate_timing: Mapping[str, Any] | None = None,
    history_time_columns: Mapping[str, str] | None = None,
    assignment_time_column: str | None = "assigned_at",
    exposure_time_column: str | None = "exposed_at",
    metric_name: str | None = None,
) -> PrecisionResult:
    """Estimate raw and CUPED-style effects on original assignment units.

    The raw contrast is a difference in assignment-unit means.  The adjusted outcome
    is ``Y - (X - mean(X)) @ theta`` where ``theta`` is estimated once across all
    variants from declared pre-treatment columns.  Repeated rows for one assignment
    are reduced to unit means before either contrast is computed.  Units with a
    missing history are counted by variant and excluded from the adjusted estimate;
    no history values are imputed.

    Parameters follow the precision interface in the sequential design.  The optional
    timing declarations are passed to the shared panel validator, which rejects a
    covariate measured after assignment or exposure.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not isinstance(response, str) or not response.strip():
        raise ValueError("response must be a non-empty column name")
    if not isinstance(treatment, str) or not treatment.strip():
        raise ValueError("treatment must be a non-empty column name")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit must be a non-empty column name")
    if (
        isinstance(level, bool)
        or not isinstance(level, Real)
        or not 0 < float(level) < 1
    ):
        raise ValueError("level must be strictly between 0 and 1")
    level = float(level)
    _validate_missing_rule(missing)
    history_columns = _precision_columns(history, "history")
    covariate_columns = _column_names(covariates, "covariates")
    duplicate_columns = set(history_columns).intersection(covariate_columns)
    if duplicate_columns:
        raise ValueError(
            f"history and covariates must not overlap: {sorted(duplicate_columns)[0]!r}"
        )
    adjustment_columns = (*history_columns, *covariate_columns)
    for column in (unit, treatment, response, *adjustment_columns):
        _require_column(data, column, "precision adjustment")

    validation = validate_assignment_panel(
        data,
        assignment_unit=unit,
        variant_column=treatment,
        history=adjustment_columns,
        outcome=response,
        missing=missing,
        post_treatment_covariates=post_treatment_covariates,
        post_treatment=post_treatment,
        covariate_timing=covariate_timing,
        history_time_columns=history_time_columns,
        assignment_time_column=assignment_time_column,
        exposure_time_column=exposure_time_column,
        metric_name=metric_name or response,
    )
    columns = [unit, treatment, response, *adjustment_columns]
    working = _precision_numeric_frame(data[columns], [response, *adjustment_columns])
    assigned = working.loc[working[treatment].notna()].copy()
    # The shared validator has already checked assignment consistency.  Averaging
    # repeated rows makes the uncertainty remain at the assignment-unit level.
    unit_data = (
        assigned.groupby([unit, treatment], dropna=False, sort=False, observed=True)[
            [response, *adjustment_columns]
        ]
        .mean()
        .reset_index()
    )
    variants = sorted(
        unit_data[treatment].dropna().unique().tolist(), key=lambda value: str(value)
    )
    if len(variants) < 2:
        raise ValueError("precision adjustment requires at least two treatment groups")
    if control is None:
        control = "control" if "control" in variants else variants[0]
    if control not in variants:
        raise ValueError(f"control value {control!r} is not present in {treatment!r}")
    treatment_variants = [value for value in variants if value != control]

    response_values = unit_data[response].to_numpy(float)
    complete = unit_data[[response, *adjustment_columns]].notna().all(axis=1)
    complete_values = unit_data.loc[complete, [response, *adjustment_columns]].to_numpy(
        float
    )
    correlations: dict[str, float] = {}
    theta: dict[str, float] = {column: 0.0 for column in adjustment_columns}
    unit_data["adjusted_outcome"] = np.nan
    if len(complete_values):
        y_complete = complete_values[:, 0]
        x_complete = complete_values[:, 1:]
        x_mean = np.mean(x_complete, axis=0)
        x_centered = x_complete - x_mean
        y_centered = y_complete - float(np.mean(y_complete))
        coefficients, _, _, _ = np.linalg.lstsq(x_centered, y_centered, rcond=None)
        adjusted = y_complete - x_centered @ coefficients
        unit_data.loc[complete, "adjusted_outcome"] = adjusted
        for index, column in enumerate(adjustment_columns):
            theta[column] = float(coefficients[index])
            if len(y_complete) > 1:
                correlation = pd.Series(x_complete[:, index]).corr(
                    pd.Series(y_complete)
                )
            else:
                correlation = np.nan
            correlations[column] = (
                float(correlation) if pd.notna(correlation) else np.nan
            )
    else:
        correlations = {column: np.nan for column in adjustment_columns}

    rows: list[dict[str, Any]] = []
    for treatment_value in treatment_variants:
        raw_treatment = unit_data.loc[
            unit_data[treatment].eq(treatment_value) & unit_data[response].notna(),
            response,
        ].to_numpy(float)
        raw_control = unit_data.loc[
            unit_data[treatment].eq(control) & unit_data[response].notna(), response
        ].to_numpy(float)
        adjusted_treatment = unit_data.loc[
            unit_data[treatment].eq(treatment_value)
            & unit_data["adjusted_outcome"].notna(),
            "adjusted_outcome",
        ].to_numpy(float)
        adjusted_control = unit_data.loc[
            unit_data[treatment].eq(control) & unit_data["adjusted_outcome"].notna(),
            "adjusted_outcome",
        ].to_numpy(float)
        raw = _precision_effect_stats(raw_treatment, raw_control, level)
        adjusted = _precision_effect_stats(adjusted_treatment, adjusted_control, level)
        raw_variance = raw["variance"]
        adjusted_variance = adjusted["variance"]
        if (
            np.isfinite(raw_variance)
            and raw_variance > 0
            and np.isfinite(adjusted_variance)
        ):
            variance_ratio = float(adjusted_variance / raw_variance)
            variance_reduction = bool(adjusted_variance < raw_variance)
        elif np.isfinite(raw_variance) and raw_variance == 0 and adjusted_variance == 0:
            variance_ratio = 1.0
            variance_reduction = False
        else:
            variance_ratio = np.nan
            variance_reduction = False
        rows.append(
            {
                "treatment": treatment_value,
                "control": control,
                "raw_effect": raw["effect"],
                "adjusted_effect": adjusted["effect"],
                "raw_lower": raw["lower"],
                "raw_upper": raw["upper"],
                "adjusted_lower": adjusted["lower"],
                "adjusted_upper": adjusted["upper"],
                "raw_variance": raw_variance,
                "adjusted_variance": adjusted_variance,
                "observed_variance_ratio": variance_ratio,
                "variance_reduction_observed": variance_reduction,
                "raw_std_error": raw["std_error"],
                "adjusted_std_error": adjusted["std_error"],
                "raw_degrees_of_freedom": raw["degrees_of_freedom"],
                "adjusted_degrees_of_freedom": adjusted["degrees_of_freedom"],
                "n_treatment": int(raw["n_treatment"]),
                "n_control": int(raw["n_control"]),
                "n_adjusted_treatment": int(adjusted["n_treatment"]),
                "n_adjusted_control": int(adjusted["n_control"]),
                "correlation": (
                    correlations[history_columns[0]] if len(history_columns) else np.nan
                ),
            }
        )
    effects = pd.DataFrame(rows)
    missing_counts = validation.by_variant.copy()
    raw_counts = unit_data.groupby(treatment, observed=True, sort=False)[
        response
    ].count()
    adjusted_counts = unit_data.groupby(treatment, observed=True, sort=False)[
        "adjusted_outcome"
    ].count()
    missing_counts["raw_analysis_units"] = [
        int(raw_counts.get(value, 0)) for value in missing_counts["variant"]
    ]
    missing_counts["adjusted_analysis_units"] = [
        int(adjusted_counts.get(value, 0)) for value in missing_counts["variant"]
    ]
    warnings = list(validation.warnings)
    if not effects.empty and not bool(effects["variance_reduction_observed"].any()):
        warnings.append(
            "The observed variance ratio did not show a reduction; no variance reduction was assumed."
        )
    return PrecisionResult(
        effects=effects,
        unit_data=unit_data,
        missing_counts=missing_counts,
        validation=validation,
        response=response,
        treatment=treatment,
        unit=unit,
        history_columns=history_columns,
        correlations=correlations,
        theta=theta,
        level=level,
        missing=missing,
        control=control,
        warnings=tuple(warnings),
    )


# Common descriptive aliases for callers that use CUPED terminology.
cuped_adjust = precision_adjust
analyze_precision = precision_adjust
PrecisionAdjustmentResult = PrecisionResult


def _beta_prior_parameters(
    priors: Mapping[Any, Sequence[float]],
) -> dict[Any, tuple[float, float]]:
    """Validate and normalize beta prior parameters without mutating the input."""
    if not isinstance(priors, Mapping) or not priors:
        raise ValueError(
            "priors must declare alpha and beta parameters for every variant"
        )
    normalized: dict[Any, tuple[float, float]] = {}
    for name, values in priors.items():
        if isinstance(values, (str, bytes)):
            raise TypeError(f"prior for {name!r} must contain (alpha, beta)")
        try:
            alpha, beta_parameter = values
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"prior for {name!r} must contain exactly (alpha, beta)"
            ) from error
        if isinstance(alpha, bool) or isinstance(beta_parameter, bool):
            raise TypeError(f"prior for {name!r} must contain real parameters")
        alpha_value = float(alpha)
        beta_value = float(beta_parameter)
        if not (
            np.isfinite(alpha_value)
            and np.isfinite(beta_value)
            and alpha_value > 0
            and beta_value > 0
        ):
            raise ValueError(
                f"prior for {name!r} must have finite positive alpha and beta"
            )
        normalized[name] = (alpha_value, beta_value)
    return normalized


def _beta_difference_probability(
    left: tuple[float, float],
    right: tuple[float, float],
    threshold: float,
) -> float:
    """Calculate ``P(left_rate - right_rate > threshold)`` analytically.

    The integral uses the beta survival function rather than simulation. Endpoint
    densities can be infinite for valid beta shapes below one, so those measure-zero
    evaluations are explicitly treated as zero in the quadrature callback.
    """
    if threshold >= 1:
        return 0.0
    if threshold <= -1:
        return 1.0

    left_alpha, left_beta = left
    right_alpha, right_beta = right
    full_probability = 0.0
    lower_partial = 0.0
    if threshold < 0:
        lower_partial = min(1.0, -threshold)
        if lower_partial > 0:
            full_probability = float(betainc(right_alpha, right_beta, lower_partial))

    upper_partial = min(1.0, 1.0 - threshold)
    if upper_partial > lower_partial:

        def integrand(right_rate: float) -> float:
            density = float(beta_distribution.pdf(right_rate, right_alpha, right_beta))
            if not np.isfinite(density):
                return 0.0
            cutoff = right_rate + threshold
            if cutoff <= 0:
                survival = 1.0
            elif cutoff >= 1:
                survival = 0.0
            else:
                survival = float(betaincc(left_alpha, left_beta, cutoff))
            return density * survival

        partial, _ = quad(
            integrand,
            lower_partial,
            upper_partial,
            epsabs=1e-11,
            epsrel=1e-11,
            limit=200,
        )
        full_probability += float(partial)

    if not np.isfinite(full_probability):
        raise ValueError(
            "beta-binomial posterior probability was non-finite; "
            "use finite positive prior parameters"
        )
    return float(np.clip(full_probability, 0.0, 1.0))


def _beta_interval(
    parameters: tuple[float, float],
    level: float,
) -> tuple[tuple[float, float], str | None]:
    """Return a finite beta posterior interval and an optional warning."""
    alpha, beta_parameter = parameters
    tail = (1.0 - level) / 2.0
    lower = float(beta_distribution.ppf(tail, alpha, beta_parameter))
    upper = float(beta_distribution.ppf(1.0 - tail, alpha, beta_parameter))
    if not np.isfinite(lower) or not np.isfinite(upper):
        # Positive beta shapes should normally make both quantiles finite.  Keep
        # extreme-rate analyses usable if a scipy backend returns an endpoint NaN.
        lower, upper = 0.0, 1.0
        return (lower, upper), "beta posterior interval used the finite [0, 1] fallback"
    return (float(np.clip(lower, 0.0, 1.0)), float(np.clip(upper, 0.0, 1.0))), None


def _beta_difference_quantile(
    left: tuple[float, float],
    right: tuple[float, float],
    probability: float,
) -> float:
    """Find a beta-posterior difference quantile by deterministic bisection."""
    if probability <= 0.0:
        return -1.0
    if probability >= 1.0:
        return 1.0
    target_survival = 1.0 - probability
    lower, upper = -1.0, 1.0
    # The beta-difference survival function is monotone in its threshold.  A
    # fixed iteration count avoids introducing simulation noise into reports.
    for _ in range(56):
        midpoint = (lower + upper) / 2.0
        survival = _beta_difference_probability(left, right, midpoint)
        if survival > target_survival:
            lower = midpoint
        else:
            upper = midpoint
    return float(np.clip((lower + upper) / 2.0, -1.0, 1.0))


def _beta_difference_interval(
    left: tuple[float, float],
    right: tuple[float, float],
    level: float,
) -> tuple[tuple[float, float], str | None]:
    """Return a credible interval for the difference of two beta rates."""
    tail = (1.0 - level) / 2.0
    try:
        interval = (
            _beta_difference_quantile(left, right, tail),
            _beta_difference_quantile(left, right, 1.0 - tail),
        )
    except (FloatingPointError, ValueError, RuntimeError, OverflowError):
        left_mean = left[0] / sum(left)
        right_mean = right[0] / sum(right)
        left_variance = left[0] * left[1] / (sum(left) ** 2 * (sum(left) + 1.0))
        right_variance = right[0] * right[1] / (sum(right) ** 2 * (sum(right) + 1.0))
        standard_error = math.sqrt(max(left_variance + right_variance, 0.0))
        critical = float(stats.norm.ppf(1.0 - tail))
        interval = (
            max(-1.0, left_mean - right_mean - critical * standard_error),
            min(1.0, left_mean - right_mean + critical * standard_error),
        )
        return interval, "beta contrast interval used a normal finite fallback"
    if not all(np.isfinite(value) for value in interval):
        return (-1.0, 1.0), "beta contrast interval used the finite [-1, 1] fallback"
    return (float(interval[0]), float(interval[1])), None


def _loss_value(
    losses: Mapping[Any, float], names: Sequence[str], default: float
) -> float:
    """Resolve the first declared loss alias, preserving zero-valued losses."""
    for name in names:
        if name in losses:
            return float(losses[name])
    return float(default)


def _decision_outputs(
    posterior_probabilities: Mapping[tuple[Any, Any], float],
    contrasts: Sequence[tuple[Any, Any]],
    control: Any,
    losses: Mapping[Any, float],
) -> tuple[dict[Any, float], Any]:
    """Calculate decision losses from posterior practical-benefit probabilities.

    ``false_positive`` is the loss of choosing a treatment that does not clear the
    practical threshold.  ``false_negative`` is the loss of choosing control when a
    treatment does clear it.  Variant names can also be supplied as loss keys to
    override the false-positive loss for that treatment or the false-negative loss
    for control.
    """
    false_positive = _loss_value(
        losses,
        ("false_positive", "false-positive", "fp", "adopt", "adoption"),
        1.0,
    )
    false_negative = _loss_value(
        losses,
        ("false_negative", "false-negative", "fn", "reject", "missed_benefit"),
        1.0,
    )
    control_loss = 0.0
    expected: dict[Any, float] = {}
    control_contrasts = [(left, right) for left, right in contrasts if right == control]
    if control_contrasts:
        for left, right in control_contrasts:
            probability = float(posterior_probabilities[(left, right)])
            treatment_loss = _loss_value(losses, (left,), false_positive)
            expected[left] = treatment_loss * (1.0 - probability)
            control_loss += (
                _loss_value(losses, (control,), false_negative) * probability
            )
        expected[control] = control_loss
    else:
        # Custom pairwise contrasts have no unique control decision.  Report the
        # loss for each named side against its paired alternative instead of
        # silently selecting one of the pairwise contrasts.
        for left, right in contrasts:
            probability = float(posterior_probabilities[(left, right)])
            expected[left] = _loss_value(losses, (left,), false_positive) * (
                1.0 - probability
            )
            expected[right] = (
                _loss_value(losses, (right,), false_negative) * probability
            )
    if not expected:
        return {}, None
    decision = min(expected, key=lambda key: (expected[key], str(key)))
    return expected, decision


_UNCALIBRATED_STOPPING_STATUSES = frozenset(
    {"exploratory", "uncalibrated", "invalid", "not_calibrated", "failed"}
)


def _metadata_truth(value: Any) -> bool:
    """Interpret boolean calibration flags without accepting ``"false"`` as true."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "valid", "calibrated"}
    return bool(value)


def _stopping_calibration_is_valid(
    calibration_id: str | None,
    calibration_result: Any,
) -> bool:
    """Return whether declared metadata supports a Bayesian stopping claim.

    A calibration identifier is the compact protocol form used by the public API.
    Structured results can additionally declare that calibration was unsuccessful;
    those negative declarations always override an identifier so a stale or reused
    identifier cannot restore confirmatory scope.  Empty structured metadata is not
    evidence of calibration.
    """
    if calibration_id is not None and (
        not isinstance(calibration_id, str) or not calibration_id.strip()
    ):
        calibration_id = None
    if isinstance(calibration_result, Mapping):
        if not calibration_result:
            return bool(calibration_id)
        if "calibrated" in calibration_result and not _metadata_truth(
            calibration_result["calibrated"]
        ):
            return False
        status = str(calibration_result.get("status", "")).strip().lower()
        if status in _UNCALIBRATED_STOPPING_STATUSES:
            return False
        return bool(calibration_id) or bool(calibration_result)
    if calibration_result is not None:
        return bool(calibration_id) or bool(calibration_result)
    return bool(calibration_id)


def _stopping_calibration_is_jointly_valid(
    calibration_id: str | None,
    calibration_result: Any,
) -> bool:
    """Return whether metadata covers a multi-contrast stopping procedure."""
    if not _stopping_calibration_is_valid(calibration_id, calibration_result):
        return False
    if not isinstance(calibration_result, Mapping):
        return False
    if "jointly_calibrated" not in calibration_result:
        return False
    return _metadata_truth(calibration_result["jointly_calibrated"])


@dataclass(frozen=True)
class BayesianResult:
    """Assignment-unit beta-binomial posterior update for conversion outcomes.

    ``posterior_probabilities`` contains the probability that each default
    treatment-versus-control contrast exceeds ``threshold``. The counts are based
    on one binary conversion outcome per assignment unit, even when the input table
    contains repeated rows for the same unit.
    """

    response: str
    variant_column: str
    assignment_unit: str
    control: Any
    threshold: float
    level: float
    prior_parameters: Mapping[Any, tuple[float, float]]
    observed_successes: Mapping[Any, int]
    observed_trials: Mapping[Any, int]
    posterior_parameters: Mapping[Any, tuple[float, float]]
    posterior_probabilities: Mapping[Any, float]
    contrasts: tuple[tuple[Any, Any], ...]
    excluded_units: int = 0
    losses: Mapping[Any, float] = dataclass_field(default_factory=dict)
    posterior_intervals: Mapping[Any, tuple[float, float]] = dataclass_field(
        default_factory=dict
    )
    contrast_intervals: Mapping[tuple[Any, Any], tuple[float, float]] = dataclass_field(
        default_factory=dict
    )
    expected_losses: Mapping[Any, float] = dataclass_field(default_factory=dict)
    decision: Any = None
    sensitivity_table: pd.DataFrame = dataclass_field(default_factory=pd.DataFrame)
    warnings: tuple[str, ...] = ()
    status: str = "confirmatory"
    exploratory_reasons: tuple[str, ...] = ()
    stopping_rule: str | None = None
    calibration_id: str | None = None
    stopping_error_controlled: bool = False
    calibration_result: Any = None

    @property
    def scope_status(self) -> ExploratoryStatus:
        """Return the confirmatory or exploratory scope of the result."""
        return ExploratoryStatus(
            status=self.status,
            reasons=tuple(self.exploratory_reasons),
            error_controlled=(
                self.status == "confirmatory"
                and (self.stopping_rule is None or self.stopping_error_controlled)
            ),
        )

    @property
    def confirmatory(self) -> bool:
        """Whether the result supports a confirmatory claim."""
        return self.scope_status.confirmatory

    @property
    def exploratory(self) -> bool:
        """Whether the result is explicitly exploratory."""
        return self.scope_status.exploratory

    @property
    def error_controlled(self) -> bool:
        """Whether a stopping-error claim is controlled."""
        return self.scope_status.error_controlled

    @property
    def calibration_status(self) -> str:
        """Return the status of the declared Bayesian stopping calibration."""
        if self.stopping_rule is None:
            return "not_applicable"
        return (
            "calibrated"
            if _stopping_calibration_is_valid(
                self.calibration_id, self.calibration_result
            )
            else "uncalibrated"
        )

    @property
    def calibrated_stopping(self) -> bool:
        """Whether this result can make a controlled stopping claim."""
        return bool(self.stopping_rule is not None and self.stopping_error_controlled)

    @property
    def stopping_metadata(self) -> Mapping[str, Any]:
        """Return auditable stopping-rule and calibration metadata."""
        return {
            "rule": self.stopping_rule,
            "calibration_id": self.calibration_id,
            "calibration_result": _json_value(self.calibration_result),
            "calibration_status": self.calibration_status,
            "error_controlled": self.stopping_error_controlled,
            "scope_status": self.status,
        }

    @property
    def posterior_probability(self) -> Mapping[Any, float]:
        """Return the per-contrast posterior probabilities."""
        return self.posterior_probabilities

    @property
    def posterior_threshold_probability(self) -> Mapping[Any, float]:
        """Return the probability that each contrast clears the threshold."""
        return self.posterior_probabilities

    @property
    def credible_intervals(self) -> Mapping[Any, tuple[float, float]]:
        """Central credible intervals for every variant's posterior conversion rate."""
        return dict(self.posterior_intervals)

    @property
    def posterior_intervals_by_variant(self) -> Mapping[Any, tuple[float, float]]:
        """Descriptive alias for :attr:`posterior_intervals`."""
        return self.credible_intervals

    @property
    def credible_interval(self) -> Mapping[Any, tuple[float, float]]:
        """Alias for the per-variant credible-interval mapping."""
        return self.credible_intervals

    @property
    def contrast_credible_intervals(
        self,
    ) -> Mapping[tuple[Any, Any], tuple[float, float]]:
        """Central credible intervals for the declared rate contrasts."""
        return dict(self.contrast_intervals)

    @property
    def expected_loss(self) -> Mapping[Any, float]:
        """Posterior expected loss for choosing each available option."""
        return dict(self.expected_losses)

    @property
    def selected_decision(self) -> Any:
        """Return the option with the smallest posterior expected loss."""
        return self.decision

    @property
    def selected_variant(self) -> Any:
        """Alias for the selected decision option."""
        return self.decision

    @property
    def sensitivity(self) -> pd.DataFrame:
        """Return prior, threshold and loss sensitivity rows."""
        return self.sensitivity_table.copy()

    @property
    def loss_sensitivity(self) -> pd.DataFrame:
        """Alias for the Bayesian sensitivity table."""
        return self.sensitivity

    @property
    def contrast_probabilities(self) -> Mapping[tuple[Any, Any], float]:
        """Return probabilities keyed by explicit ``(left, right)`` contrasts."""
        return {
            contrast: self._probability_for_label(*contrast)
            for contrast in self.contrasts
        }

    def _probability_for_label(self, left: Any, right: Any) -> float:
        if right == self.control:
            return float(self.posterior_probabilities[left])
        return float(self.posterior_probabilities[f"{left} - {right}"])

    def sensitivity_analysis(
        self,
        *,
        priors: (
            Mapping[Any, Sequence[float]]
            | Sequence[Mapping[Any, Sequence[float]]]
            | None
        ) = None,
        thresholds: Sequence[float] | None = None,
        losses: Mapping[Any, float] | Sequence[Mapping[Any, float]] | None = None,
    ) -> pd.DataFrame:
        """Evaluate posterior probabilities and losses over declared scenarios.

        The observed success and trial counts are reused for every row.  A baseline
        row is always included, followed by the supplied prior, threshold and loss
        scenarios.  This makes sensitivity analysis observationally immutable and
        lets callers compare only decision assumptions.
        """
        if priors is None:
            prior_scenarios: list[Mapping[Any, Sequence[float]]] = [
                self.prior_parameters
            ]
        elif isinstance(priors, Mapping):
            prior_scenarios = [self.prior_parameters, priors]
        else:
            prior_scenarios = [self.prior_parameters, *list(priors)]

        threshold_values = [self.threshold]
        if thresholds is not None:
            threshold_values.extend(float(value) for value in thresholds)
        if any(not np.isfinite(value) for value in threshold_values):
            raise ValueError("threshold sensitivity values must be finite")
        threshold_values = list(dict.fromkeys(threshold_values))

        if losses is None:
            loss_scenarios: list[Mapping[Any, float]] = [self.losses]
        elif isinstance(losses, Mapping):
            loss_scenarios = [self.losses, losses]
        else:
            loss_scenarios = [self.losses, *list(losses)]

        rows: list[dict[str, Any]] = []
        scenario_number = 0
        for prior_value in prior_scenarios:
            normalized_priors = _beta_prior_parameters(prior_value)
            missing = [
                name
                for name in self.posterior_parameters
                if name not in normalized_priors
            ]
            if missing:
                raise ValueError(
                    "priors must declare every variant; missing " + repr(missing[0])
                )
            posterior = {
                name: (
                    normalized_priors[name][0] + self.observed_successes[name],
                    normalized_priors[name][1]
                    + self.observed_trials[name]
                    - self.observed_successes[name],
                )
                for name in self.posterior_parameters
            }
            for threshold_value in threshold_values:
                probabilities_by_contrast = {
                    contrast: _beta_difference_probability(
                        posterior[contrast[0]], posterior[contrast[1]], threshold_value
                    )
                    for contrast in self.contrasts
                }
                labels = {
                    contrast: (
                        contrast[0]
                        if contrast[1] == self.control
                        else f"{contrast[0]} - {contrast[1]}"
                    )
                    for contrast in self.contrasts
                }
                probabilities = {
                    labels[contrast]: probability
                    for contrast, probability in probabilities_by_contrast.items()
                }
                for loss_value in loss_scenarios:
                    normalized_losses = {
                        name: float(value) for name, value in loss_value.items()
                    }
                    if any(
                        not np.isfinite(value) for value in normalized_losses.values()
                    ):
                        raise ValueError("loss sensitivity values must be finite")
                    expected, decision = _decision_outputs(
                        probabilities_by_contrast,
                        self.contrasts,
                        self.control,
                        normalized_losses,
                    )
                    row: dict[str, Any] = {
                        "scenario": scenario_number,
                        "prior_parameters": dict(normalized_priors),
                        "threshold": float(threshold_value),
                        "losses": dict(normalized_losses),
                        "posterior_probabilities": dict(probabilities),
                        "expected_losses": dict(expected),
                        "decision": decision,
                        "selected_variant": decision,
                        "expected_loss": (
                            float(expected[decision])
                            if decision is not None
                            else np.nan
                        ),
                    }
                    row.update(
                        {
                            f"posterior_probability_{label}": probability
                            for label, probability in probabilities.items()
                        }
                    )
                    row.update(
                        {
                            f"expected_loss_{label}": value
                            for label, value in expected.items()
                        }
                    )
                    rows.append(row)
                    scenario_number += 1
        return pd.DataFrame(rows)

    @property
    def priors(self) -> Mapping[Any, tuple[float, float]]:
        """Alias for the declared prior parameters."""
        return self.prior_parameters

    @property
    def successes_by_variant(self) -> Mapping[Any, int]:
        return self.observed_successes

    @property
    def trials_by_variant(self) -> Mapping[Any, int]:
        return self.observed_trials

    @property
    def variant(self) -> str:
        """Alias exposing the variant-column name used by the calculation."""
        return self.variant_column

    @property
    def counts_by_variant(self) -> pd.DataFrame:
        """Return observed success/trial counts in a compact audit table."""
        return pd.DataFrame(
            [
                {
                    "variant": name,
                    "successes": self.observed_successes.get(name, 0),
                    "trials": self.observed_trials.get(name, 0),
                }
                for name in self.posterior_parameters
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible posterior parameters, counts and probabilities."""
        return {
            "response": self.response,
            "variant": self.variant_column,
            "assignment_unit": self.assignment_unit,
            "control": self.control,
            "threshold": self.threshold,
            "level": self.level,
            "priors": {
                str(name): [alpha, beta_parameter]
                for name, (alpha, beta_parameter) in self.prior_parameters.items()
            },
            "observed_successes": {
                str(name): count for name, count in self.observed_successes.items()
            },
            "observed_trials": {
                str(name): count for name, count in self.observed_trials.items()
            },
            "posterior_parameters": {
                str(name): [alpha, beta_parameter]
                for name, (alpha, beta_parameter) in self.posterior_parameters.items()
            },
            "posterior_probabilities": {
                str(name): probability
                for name, probability in self.posterior_probabilities.items()
            },
            "credible_intervals": {
                str(name): [lower, upper]
                for name, (lower, upper) in self.posterior_intervals.items()
            },
            "contrast_intervals": {
                f"{left} - {right}": [lower, upper]
                for (left, right), (lower, upper) in self.contrast_intervals.items()
            },
            "contrasts": [[left, right] for left, right in self.contrasts],
            "expected_losses": {
                str(name): value for name, value in self.expected_losses.items()
            },
            "expected_loss": {
                str(name): value for name, value in self.expected_losses.items()
            },
            "decision": self.decision,
            "excluded_units": self.excluded_units,
            "losses": {str(name): value for name, value in self.losses.items()},
            "sensitivity": _records(self.sensitivity_table),
            "warnings": list(self.warnings),
            "status": self.status,
            "confirmatory": self.confirmatory,
            "exploratory": self.exploratory,
            "error_controlled": self.error_controlled,
            "exploratory_reasons": list(self.exploratory_reasons),
            "stopping_rule": self.stopping_rule,
            "calibration_id": self.calibration_id,
            "calibration_result": _json_value(self.calibration_result),
            "calibration_status": self.calibration_status,
            "stopping_metadata": _json_value(dict(self.stopping_metadata)),
            "stopping_error_controlled": self.stopping_error_controlled,
        }

    as_dict = to_dict


def bayesian_decision(
    data: pd.DataFrame,
    response: str,
    variant: str,
    control: Any,
    *,
    priors: Mapping[Any, Sequence[float]],
    threshold: float,
    losses: Mapping[Any, float] | None = None,
    unit: str = "unit_id",
    level: float = 0.95,
    contrasts: Sequence[tuple[Any, Any]] | None = None,
    prior_sensitivity: (
        Mapping[Any, Sequence[float]] | Sequence[Mapping[Any, Sequence[float]]] | None
    ) = None,
    threshold_sensitivity: Sequence[float] | None = None,
    loss_sensitivity: Mapping[Any, float] | Sequence[Mapping[Any, float]] | None = None,
    stopping_rule: str | None = None,
    calibration_id: str | None = None,
    calibration_result: Any = None,
    protocol: SequentialProtocol | None = None,
    segments: Sequence[str] = (),
    confirmatory: bool = True,
    allow_exploratory: bool = True,
) -> BayesianResult:
    """Update beta-binomial posteriors from assignment-unit conversions.

    Each assignment unit contributes at most one trial. If repeated rows exist for
    a unit, a conversion is successful when any observed binary response is one. A
    unit with no observed response is excluded and counted in ``excluded_units``.
    Priors must be declared for every variant present in the assignment table; prior
    parameters are not modified by this function.  Posterior intervals, expected
    losses and a baseline-plus-scenarios sensitivity table are returned with the
    result.  Loss keys ``false_positive`` and ``false_negative`` define the cost of
    adopting a treatment below the practical threshold and rejecting a treatment
    above it; ``adopt``/``reject`` and ``fp``/``fn`` are accepted aliases.
    """
    scope_reasons: list[str] = []
    if not isinstance(confirmatory, bool) or not isinstance(allow_exploratory, bool):
        raise TypeError("confirmatory and allow_exploratory must be booleans")
    if protocol is not None and not isinstance(protocol, SequentialProtocol):
        raise TypeError("protocol must be a SequentialProtocol")
    if stopping_rule is not None:
        if not isinstance(stopping_rule, str) or not stopping_rule.strip():
            raise ValueError("stopping_rule must be a non-empty string")
        stopping_rule = stopping_rule.strip()
    try:
        segment_names = tuple(str(value).strip() for value in segments)
    except TypeError as error:
        raise TypeError("segments must be a sequence of column names") from error
    if any(not value for value in segment_names):
        raise ValueError("segments must contain non-empty column names")

    if protocol is not None:
        if calibration_id is None:
            calibration_id = protocol.calibration_id
        if calibration_result is None:
            calibration_result = protocol.calibration_result
        if protocol.option != "bayesian":
            scope_reasons.append(
                f"protocol option {protocol.option!r} is not bayesian; "
                "the Bayesian result is unsupported for confirmatory use"
            )
        if protocol.review_schedule and stopping_rule is None:
            scope_reasons.append(
                "Bayesian interim reviews require a declared and jointly calibrated "
                "stopping rule"
            )
        if (
            stopping_rule is not None
            and len(protocol.variants) > 2
            and _stopping_calibration_is_valid(calibration_id, calibration_result)
            and not _stopping_calibration_is_jointly_valid(
                calibration_id, calibration_result
            )
        ):
            scope_reasons.append(
                "multiple variants with Bayesian interim stopping require a jointly "
                "calibrated procedure"
            )

    if segment_names:
        scope_reasons.append(
            "segment-specific Bayesian decisions are unsupported without a jointly "
            "calibrated procedure"
        )
    if stopping_rule is not None and not _stopping_calibration_is_valid(
        calibration_id, calibration_result
    ):
        scope_reasons.append(
            "the Bayesian stopping rule has not been calibrated by simulation; "
            "its stopping error is not controlled"
        )
    if not confirmatory:
        scope_reasons.append(
            "the caller requested an exploratory Bayesian analysis rather than a "
            "confirmatory claim"
        )
    if scope_reasons and not allow_exploratory:
        raise ValueError("; ".join(scope_reasons))

    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not isinstance(response, str) or not response.strip():
        raise ValueError("response must be a non-empty column name")
    if not isinstance(variant, str) or not variant.strip():
        raise ValueError("variant must be a non-empty column name")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit must be a non-empty column name")
    for column, column_label in (
        (response, "response"),
        (variant, "variant"),
        (unit, "assignment unit"),
    ):
        _require_column(data, column, column_label)
    threshold_value = float(threshold)
    if not np.isfinite(threshold_value):
        raise ValueError("threshold must be finite")
    level_value = float(level)
    if not 0 < level_value < 1:
        raise ValueError("level must be between 0 and 1")
    normalized_priors = _beta_prior_parameters(priors)
    if data[unit].isna().any():
        raise ValueError(f"{unit} must not contain missing identifiers")

    assigned = data.loc[data[variant].notna(), [unit, variant, response]].copy()
    if assigned.empty:
        raise ValueError("assignment table contains no assigned units")
    conflicts = assigned.groupby(unit, dropna=False)[variant].nunique()
    if bool((conflicts > 1).any()):
        units = conflicts.index[conflicts > 1].tolist()
        raise ValueError(
            f"assignment unit {units[0]!r} is assigned to more than one variant"
        )

    numeric_response = pd.to_numeric(assigned[response], errors="coerce")
    nonmissing = numeric_response.notna()
    invalid = nonmissing & ~numeric_response.isin([0, 1])
    if bool(invalid.any()):
        raise ValueError("conversion response must contain only binary 0/1 values")
    assigned["_conversion"] = numeric_response
    valid = assigned.loc[assigned["_conversion"].notna()].copy()
    unit_outcomes = (
        valid.groupby([unit, variant], sort=False, observed=True)["_conversion"]
        .max()
        .reset_index()
    )
    observed_variants = list(pd.unique(assigned[variant]))
    if (
        stopping_rule is not None
        and len(observed_variants) > 2
        and _stopping_calibration_is_valid(calibration_id, calibration_result)
        and not _stopping_calibration_is_jointly_valid(
            calibration_id, calibration_result
        )
        and not any("multiple variants" in reason for reason in scope_reasons)
    ):
        scope_reasons.append(
            "multiple variants with Bayesian interim stopping require a jointly "
            "calibrated procedure"
        )
    declared_variants = list(observed_variants)
    declared_variants.extend(
        name for name in normalized_priors if name not in declared_variants
    )
    if control not in declared_variants:
        raise ValueError("control must be present in the assignment variants or priors")
    missing_priors = [
        name for name in declared_variants if name not in normalized_priors
    ]
    if missing_priors:
        raise ValueError(
            "priors must declare every variant; missing " + repr(missing_priors[0])
        )
    treatment_variants = [name for name in declared_variants if name != control]
    if not treatment_variants:
        raise ValueError("at least one non-control variant is required")

    successes: dict[Any, int] = {}
    trials: dict[Any, int] = {}
    for name in declared_variants:
        values = unit_outcomes.loc[unit_outcomes[variant] == name, "_conversion"]
        trials[name] = int(values.size)
        successes[name] = int(values.sum())
    posterior = {
        name: (
            normalized_priors[name][0] + successes[name],
            normalized_priors[name][1] + trials[name] - successes[name],
        )
        for name in declared_variants
    }

    if contrasts is None:
        contrast_pairs = tuple((name, control) for name in treatment_variants)
    else:
        contrast_pairs = tuple(tuple(pair) for pair in contrasts)
        if not contrast_pairs or any(len(pair) != 2 for pair in contrast_pairs):
            raise ValueError("contrasts must contain pairs of variant names")
        for left, right in contrast_pairs:
            if left not in posterior or right not in posterior or left == right:
                raise ValueError("contrasts must name two different declared variants")
    probabilities: dict[Any, float] = {}
    probabilities_by_contrast: dict[tuple[Any, Any], float] = {}
    for left, right in contrast_pairs:
        probability = _beta_difference_probability(
            posterior[left], posterior[right], threshold_value
        )
        contrast_label: Any = left if right == control else f"{left} - {right}"
        if contrast_label in probabilities:
            raise ValueError("contrasts must have unique labels")
        probabilities[contrast_label] = probability
        probabilities_by_contrast[(left, right)] = probability

    normalized_losses: dict[Any, float] = {}
    for name, value in (losses or {}).items():
        loss = float(value)
        if not np.isfinite(loss):
            raise ValueError(f"loss for {name!r} must be finite")
        normalized_losses[name] = loss
    posterior_intervals: dict[Any, tuple[float, float]] = {}
    contrast_intervals: dict[tuple[Any, Any], tuple[float, float]] = {}
    warnings: list[str] = []
    for name, parameters in posterior.items():
        interval, warning = _beta_interval(parameters, level_value)
        posterior_intervals[name] = interval
        if warning is not None:
            warnings.append(f"{name!r}: {warning}")
    for contrast in contrast_pairs:
        interval, warning = _beta_difference_interval(
            posterior[contrast[0]], posterior[contrast[1]], level_value
        )
        contrast_intervals[contrast] = interval
        if warning is not None:
            warnings.append(f"{contrast!r}: {warning}")
    expected_losses, decision = _decision_outputs(
        probabilities_by_contrast,
        contrast_pairs,
        control,
        normalized_losses,
    )
    excluded = int(
        assigned.groupby(unit)["_conversion"]
        .apply(lambda values: values.notna().sum() == 0)
        .sum()
    )
    warnings.extend(scope_reasons)
    result = BayesianResult(
        response=response,
        variant_column=variant,
        assignment_unit=unit,
        control=control,
        threshold=threshold_value,
        level=level_value,
        prior_parameters=normalized_priors,
        observed_successes=successes,
        observed_trials=trials,
        posterior_parameters=posterior,
        posterior_probabilities=probabilities,
        contrasts=contrast_pairs,
        excluded_units=excluded,
        losses=normalized_losses,
        posterior_intervals=posterior_intervals,
        contrast_intervals=contrast_intervals,
        expected_losses=expected_losses,
        decision=decision,
        warnings=tuple(warnings),
        status="exploratory" if scope_reasons else "confirmatory",
        exploratory_reasons=tuple(dict.fromkeys(scope_reasons)),
        stopping_rule=stopping_rule,
        calibration_id=calibration_id,
        calibration_result=_json_value(calibration_result),
        stopping_error_controlled=bool(
            stopping_rule is not None
            and not scope_reasons
            and _stopping_calibration_is_valid(calibration_id, calibration_result)
        ),
    )
    object.__setattr__(
        result,
        "sensitivity_table",
        result.sensitivity_analysis(
            priors=prior_sensitivity,
            thresholds=threshold_sensitivity,
            losses=loss_sensitivity,
        ),
    )
    return result


# ---------------------------------------------------------------------------
# Staged response-surface analysis


def _surface_analysis_frame(
    history: StageHistory | pd.DataFrame | Mapping[str, Any],
    response: str,
    factors: Sequence[str],
    stage: str | None,
) -> tuple[pd.DataFrame, str]:
    """Build a numeric analysis table from the current completed stage runs."""
    if not isinstance(response, str) or not response.strip():
        raise ValueError("response must be a non-empty response name")
    factor_names = _column_names(factors, "factors")
    if not factor_names:
        raise ValueError("factors must contain at least one factor")
    if response in factor_names:
        raise ValueError("response must not also be listed as a factor")

    resolved = open_stage_history(history)
    current = list(resolved.current_runs)
    if stage is None:
        completed = [run for run in current if run.status in {"executed", "corrected"}]
        if completed:
            stage = completed[-1].stage
        elif current:
            stage = current[-1].stage
        else:
            stage = "exploration"
    stage_name = _record_text("stage", stage)
    candidates = [
        run
        for run in current
        if run.stage == stage_name and run.status in {"executed", "corrected"}
    ]
    if not candidates:
        raise ValueError(
            f"stage {stage_name!r} has no executed or corrected runs for analysis"
        )

    records: list[dict[str, Any]] = []
    for run in candidates:
        conditions = run.conditions
        missing_factors = [name for name in factor_names if name not in conditions]
        if missing_factors:
            raise KeyError(
                f"stage run {run.run_id!r} is missing factor " f"{missing_factors[0]!r}"
            )
        observed_response = run.response
        if isinstance(observed_response, Mapping):
            if response not in observed_response:
                raise KeyError(
                    f"stage run {run.run_id!r} is missing response {response!r}"
                )
            observed_response = observed_response[response]
        records.append(
            {
                **{name: conditions[name] for name in factor_names},
                response: observed_response,
                "run_id": run.run_id,
                "status": run.status,
            }
        )

    frame = pd.DataFrame(records)
    for column in (*factor_names, response):
        numeric = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame[column].notna() & numeric.isna()
        if bool(invalid.any()):
            raise TypeError(f"{column!r} must contain numeric stage values")
        if bool(numeric.isna().any()):
            raise ValueError(f"{column!r} contains missing values in the stage runs")
        frame[column] = numeric.astype(float)
    return frame, stage_name


def _surface_bounds(
    frame: pd.DataFrame,
    factors: Sequence[str],
    supplied: Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | None,
) -> dict[str, tuple[float, float]]:
    """Normalize an admissible rectangular region, inferring it when omitted."""
    names = tuple(factors)
    if supplied is None:
        result = {
            name: (float(frame[name].min()), float(frame[name].max())) for name in names
        }
    elif isinstance(supplied, Mapping):
        missing = [name for name in names if name not in supplied]
        if missing:
            raise ValueError(f"admissible region is missing factor {missing[0]!r}")
        result = {}
        for name in names:
            value = supplied[name]
            try:
                low, high = value
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"admissible bound for {name!r} must contain (low, high)"
                ) from error
            result[name] = (float(low), float(high))
    else:
        try:
            values = tuple(supplied)
        except TypeError as error:
            raise TypeError(
                "admissible_region must be a mapping or sequence"
            ) from error
        if len(values) != len(names):
            raise ValueError("admissible_region must contain one bound per factor")
        result = {}
        for name, value in zip(names, values):
            try:
                low, high = value
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"admissible bound for {name!r} must contain (low, high)"
                ) from error
            result[name] = (float(low), float(high))
    for name, (low, high) in result.items():
        if not np.isfinite(low) or not np.isfinite(high) or low >= high:
            raise ValueError(
                f"admissible bound for {name!r} must have finite low < high"
            )
    return result


def _surface_target(
    response: str,
    observed: pd.Series,
    target: Target | Mapping[str, Any] | None,
    objective: str,
) -> Target:
    """Return one desirability target, with a transparent default objective."""
    if target is not None:
        if isinstance(target, Target):
            return target
        if isinstance(target, Mapping):
            return Target(**dict(target))
        raise TypeError(
            f"desirability target for {response!r} must be a Target or mapping"
        )
    objective_name = str(objective).strip().lower()
    if objective_name not in {"max", "min"}:
        raise ValueError("objective must be 'max' or 'min'")
    low = float(observed.min())
    high = float(observed.max())
    if math.isclose(low, high, rel_tol=0, abs_tol=0):
        low -= 0.5
        high += 0.5
    target_kind: Literal["max", "min"] = cast(Literal["max", "min"], objective_name)
    return Target(target_kind, low, high)


def _surface_desirability_value(value: float, target: Target) -> float:
    """Evaluate one target without exposing analysis.py's private helper."""
    if target.kind == "max":
        raw = (value - target.low) / (target.high - target.low)
    elif target.kind == "min":
        raw = (target.high - value) / (target.high - target.low)
    elif target.kind == "target":
        if target.target is None or not target.low < target.target < target.high:
            raise ValueError("target must satisfy low < target < high")
        if value <= target.target:
            raw = (value - target.low) / (target.target - target.low)
        else:
            raw = (target.high - value) / (target.high - target.target)
    else:
        raise ValueError(f"unknown target kind {target.kind!r}")
    return float(np.clip(raw, 0.0, 1.0) ** target.weight)


@dataclass(frozen=True)
class SurfaceResult:
    """Integrated response-surface diagnostics for one completed stage.

    The original ``RSMResult`` is retained in ``rsm``.  The other fields are the
    existing analysis primitives, not replacements for them.  ``classification``
    describes the stationary point relative to ``admissible_region``; an outside
    stationary point is never silently moved into the region.
    """

    rsm: RSMResult
    steepest: pd.DataFrame | None
    lack_of_fit: pd.DataFrame | None
    desirability: pd.DataFrame
    desirability_interval: pd.DataFrame
    data: pd.DataFrame
    stage: str
    factors: tuple[str, ...]
    admissible_region: Mapping[str, tuple[float, float]]
    classification: str
    stationary_in_region: bool
    extrapolation: bool
    warnings: tuple[str, ...] = ()
    recommendations: tuple[str, ...] = ()
    quadratic_adequate: bool | None = None
    alpha: float = 0.05

    @property
    def fit(self):
        """The underlying fitted second-order model."""
        return self.rsm.fit

    @property
    def rsm_fit(self) -> RSMResult:
        """The complete result returned by :func:`doe4all.analysis.rsm_fit`."""
        return self.rsm

    @property
    def stationary_point(self) -> pd.Series:
        """The unconstrained stationary point from the quadratic model."""
        return self.rsm.stationary_point.copy()

    @property
    def predicted_response(self) -> float:
        return float(self.rsm.predicted_response)

    @property
    def stationary_nature(self) -> str:
        """The unconstrained maximum/minimum/saddle classification."""
        return str(self.rsm.nature)

    @property
    def nature(self) -> str:
        """The admissible-region-aware optimum classification."""
        return self.classification

    @property
    def optimum_classification(self) -> str:
        return self.classification

    @property
    def steepest_path(self) -> pd.DataFrame | None:
        return None if self.steepest is None else self.steepest.copy()

    @property
    def lack_of_fit_table(self) -> pd.DataFrame | None:
        return None if self.lack_of_fit is None else self.lack_of_fit.copy()

    @property
    def desirability_intervals(self) -> pd.DataFrame:
        return self.desirability_interval.copy()

    @property
    def desirability_result(self) -> pd.DataFrame:
        """The point desirability optimum returned by the existing primitive."""
        return self.desirability.copy()

    @property
    def stationary_point_in_region(self) -> bool:
        return self.stationary_in_region

    @property
    def admissible(self) -> bool:
        return self.stationary_in_region

    @property
    def extrapolation_warnings(self) -> tuple[str, ...]:
        return tuple(
            warning for warning in self.warnings if "extrapolat" in warning.lower()
        )

    @property
    def model_adequate(self) -> bool | None:
        return self.quadratic_adequate

        return not self.stationary_in_region

    @property
    def is_extrapolation(self) -> bool:
        return self.extrapolation

    @property
    def outside_region(self) -> bool:
        """Whether the unconstrained stationary point is outside the region."""
        return not self.stationary_in_region

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible surface analysis report."""
        return {
            "stage": self.stage,
            "factors": list(self.factors),
            "data": _records(self.data),
            "rsm": {
                "formula": self.rsm.fit.formula,
                "stationary_point": _json_value(self.rsm.stationary_point.to_dict()),
                "predicted_response": self.predicted_response,
                "nature": self.rsm.nature,
                "eigenvalues": [
                    None if not np.isfinite(float(value)) else float(value)
                    for value in self.rsm.eigenvalues
                ],
                "coefficients": _records(
                    self.rsm.fit.coefficients.reset_index(names="term")
                ),
            },
            "steepest_path": None if self.steepest is None else _records(self.steepest),
            "lack_of_fit": (
                None
                if self.lack_of_fit is None
                else _records(self.lack_of_fit.reset_index(names="source"))
            ),
            "desirability": _records(self.desirability),
            "desirability_interval": _records(self.desirability_interval),
            "admissible_region": _json_value(dict(self.admissible_region)),
            "classification": self.classification,
            "stationary_in_region": self.stationary_in_region,
            "extrapolation": self.extrapolation,
            "warnings": list(self.warnings),
            "recommendations": list(self.recommendations),
            "quadratic_adequate": self.quadratic_adequate,
            "alpha": self.alpha,
        }

    as_dict = to_dict


def analyze_stage(
    history: StageHistory | pd.DataFrame | Mapping[str, Any],
    response: str,
    factors: Sequence[str],
    *,
    stage: str | None = None,
    admissible_region: (
        Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | None
    ) = None,
    region: Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | None = None,
    bounds: Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | None = None,
    desirability_targets: (
        Target | Mapping[str, Target | Mapping[str, Any]] | None
    ) = None,
    targets: Target | Mapping[str, Target | Mapping[str, Any]] | None = None,
    objective: str = "max",
    steepest_steps: int = 5,
    steepest_step_size: float = 1.0,
    ascent: bool | None = None,
    level: float = 0.95,
    alpha: float = 0.05,
    flat_tolerance: float = 1e-8,
    boundary_tolerance: float = 1e-8,
) -> SurfaceResult:
    """Fit and audit a response surface for the current completed stage.

    The stage history remains unchanged.  Proposed, pending and failed runs are
    excluded from model fitting, while corrected runs use their latest revision.
    If no region is supplied, the observed factor ranges define the admissible
    rectangle.  A supplied region is checked explicitly, and an unconstrained
    stationary point outside it is marked as extrapolation.
    """
    if admissible_region is not None and region is not None:
        raise TypeError("provide admissible_region or region, not both")
    if admissible_region is not None and bounds is not None:
        raise TypeError("provide admissible_region or bounds, not both")
    if region is not None and bounds is not None:
        raise TypeError("provide region or bounds, not both")
    supplied_region = (
        admissible_region
        if admissible_region is not None
        else region if region is not None else bounds
    )
    if not 0 < float(level) < 1:
        raise ValueError("level must be between 0 and 1")
    if not 0 < float(alpha) < 1:
        raise ValueError("alpha must be between 0 and 1")
    if flat_tolerance < 0 or boundary_tolerance < 0:
        raise ValueError("classification tolerances must be non-negative")
    if isinstance(steepest_steps, bool) or int(steepest_steps) < 1:
        raise ValueError("steepest_steps must be a positive integer")
    if not np.isfinite(float(steepest_step_size)) or float(steepest_step_size) <= 0:
        raise ValueError("steepest_step_size must be positive and finite")

    frame, stage_name = _surface_analysis_frame(history, response, factors, stage)
    factor_names = tuple(_column_names(factors, "factors"))
    factor_bounds = _surface_bounds(frame, factor_names, supplied_region)
    rsm = _fit_rsm(frame, response, factor_names)

    point = rsm.stationary_point.astype(float)
    lower = np.asarray([factor_bounds[name][0] for name in factor_names])
    upper = np.asarray([factor_bounds[name][1] for name in factor_names])
    point_values = point.loc[list(factor_names)].to_numpy(float)
    stationary_in_region = bool(
        np.all(point_values >= lower - float(boundary_tolerance))
        and np.all(point_values <= upper + float(boundary_tolerance))
    )
    on_boundary = stationary_in_region and bool(
        np.any(np.isclose(point_values, lower, rtol=0, atol=boundary_tolerance))
        or np.any(np.isclose(point_values, upper, rtol=0, atol=boundary_tolerance))
    )
    eigenvalues = np.asarray(rsm.eigenvalues, dtype=float)
    eigen_scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    nearly_flat = bool(
        np.all(np.abs(eigenvalues) <= float(flat_tolerance) * eigen_scale)
    )
    if not stationary_in_region or on_boundary:
        classification = "boundary"
    elif nearly_flat:
        classification = "nearly_flat"
    else:
        classification = str(rsm.nature)

    warnings: list[str] = []
    recommendations: list[str] = []
    if not stationary_in_region:
        outside = {
            name: float(point[name])
            for name in factor_names
            if point[name] < factor_bounds[name][0] - boundary_tolerance
            or point[name] > factor_bounds[name][1] + boundary_tolerance
        }
        message = (
            "The stationary point is outside the admissible region for "
            + ", ".join(f"{name}={value:g}" for name, value in outside.items())
            + "; the optimum is an extrapolation."
        )
        warnings.append(message)
        recommendations.extend(
            (
                "Collect new measurements toward the stationary point before treating it as an optimum.",
                "Reduce the optimization region to the supported factor range or declare the extrapolation explicitly.",
            )
        )
    observed_outside = [
        name
        for name in factor_names
        if bool((frame[name] < factor_bounds[name][0]).any())
        or bool((frame[name] > factor_bounds[name][1]).any())
    ]
    if observed_outside:
        warnings.append(
            "Observed measurements fall outside the supplied admissible region for "
            + ", ".join(observed_outside)
            + "."
        )

    try:
        steepest = _fit_steepest_path(
            rsm.fit,
            int(steepest_steps),
            step_size=float(steepest_step_size),
            ascent=(
                (str(objective).strip().lower() == "max")
                if ascent is None
                else bool(ascent)
            ),
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        steepest = None
        warnings.append(f"Steepest path unavailable: {error}")
        recommendations.append(
            "Collect measurements that identify a non-zero local gradient."
        )

    try:
        lack_fit = _fit_lack_of_fit(rsm.fit)
    except ValueError as error:
        lack_fit = None
        warnings.append(f"Lack-of-fit test unavailable: {error}")
        recommendations.append(
            "Add replicated factor settings to estimate pure error and lack of fit."
        )

    quadratic_adequate: bool | None = None
    if rsm.fit.df_resid <= 0:
        quadratic_adequate = False
        warnings.append("The quadratic fit has no residual degrees of freedom.")
        recommendations.append(
            "Collect replicate or additional stage measurements before relying on the quadratic approximation."
        )
    elif lack_fit is not None:
        p_value = float(lack_fit.loc["Lack of fit", "p_value"])
        if np.isfinite(p_value):
            quadratic_adequate = bool(p_value >= float(alpha))
            if not quadratic_adequate:
                warnings.append(
                    f"The lack-of-fit test rejects the quadratic approximation (p={p_value:.4g})."
                )
                recommendations.append(
                    "Collect new measurements or reduce the modeled region because the quadratic approximation is inadequate."
                )

    if desirability_targets is not None and targets is not None:
        raise TypeError("provide desirability_targets or targets, not both")
    target_spec = desirability_targets if desirability_targets is not None else targets
    selected_target: Target | Mapping[str, Any] | None
    if isinstance(target_spec, Mapping) and response in target_spec:
        selected_target = target_spec[response]
    elif isinstance(target_spec, Mapping):
        if len(target_spec) != 1:
            raise ValueError("desirability targets must include the analyzed response")
        selected_target = next(iter(target_spec.values()))
    else:
        selected_target = target_spec
    target = _surface_target(response, frame[response], selected_target, objective)
    desirability_table = _fit_desirability(
        {response: rsm.fit},
        {response: target},
        factor_bounds,
    )
    interval_table = desirability_table.copy()
    point_frame = desirability_table.loc[:, list(factor_names)]
    try:
        prediction = _fit_predict_interval(
            rsm.fit, point_frame, level=float(level), kind="confidence"
        )
        interval_table[f"{response}_lower"] = prediction["lower"].to_numpy()
        interval_table[f"{response}_upper"] = prediction["upper"].to_numpy()
        desirability_values = [
            (
                _surface_desirability_value(float(low), target),
                _surface_desirability_value(float(high), target),
            )
            for low, high in zip(prediction["lower"], prediction["upper"])
        ]
        interval_table["desirability_lower"] = [
            min(item) for item in desirability_values
        ]
        interval_table["desirability_upper"] = [
            max(item) for item in desirability_values
        ]
    except (ValueError, np.linalg.LinAlgError) as error:
        interval_table[f"{response}_lower"] = np.nan
        interval_table[f"{response}_upper"] = np.nan
        interval_table["desirability_lower"] = np.nan
        interval_table["desirability_upper"] = np.nan
        warnings.append(f"Desirability interval unavailable: {error}")
        recommendations.append(
            "Add residual degrees of freedom or replicate runs for desirability intervals."
        )

    return SurfaceResult(
        rsm=rsm,
        steepest=None if steepest is None else steepest.copy(),
        lack_of_fit=None if lack_fit is None else lack_fit.copy(),
        desirability=desirability_table.copy(),
        desirability_interval=interval_table.copy(),
        data=frame.copy(),
        stage=stage_name,
        factors=factor_names,
        admissible_region=dict(factor_bounds),
        classification=classification,
        stationary_in_region=stationary_in_region,
        extrapolation=not stationary_in_region,
        warnings=tuple(dict.fromkeys(warnings)),
        recommendations=tuple(dict.fromkeys(recommendations)),
        quadratic_adequate=quadratic_adequate,
        alpha=float(alpha),
    )


def _confirmation_source_frame(
    source: StageHistory | pd.DataFrame | Mapping[str, Any],
    label: str,
) -> pd.DataFrame:
    """Normalize new confirmation runs without changing the supplied source."""
    if isinstance(source, StageHistory):
        records: list[dict[str, Any]] = []
        for run in source.current_runs:
            if run.status not in {"executed", "corrected"}:
                continue
            record = dict(run.conditions)
            if isinstance(run.response, Mapping):
                record.update(run.response)
            else:
                record["response"] = run.response
            record.update(
                {
                    "run_id": run.run_id,
                    "stage": run.stage,
                    "status": run.status,
                }
            )
            records.append(record)
        frame = pd.DataFrame(records)
    elif isinstance(source, pd.DataFrame):
        frame = source.copy(deep=True)
    elif isinstance(source, Mapping):
        frame = pd.DataFrame([dict(source)])
    else:
        raise TypeError(f"{label} must be a DataFrame, StageHistory or mapping")
    if frame.empty:
        raise ValueError(f"{label} must contain at least one new run")
    return frame


def _confirmation_response_candidates(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
) -> set[str]:
    """Find response names that can be inferred from confirmation inputs."""
    names: set[str] = set()
    for frame in (candidate, reference):
        if "response" in frame.columns:
            values = frame["response"].dropna()
            mappings = [value for value in values if isinstance(value, Mapping)]
            if mappings:
                names.update(str(key) for key in mappings[0])
            else:
                names.add("response")
    common = set(candidate.columns).intersection(reference.columns)
    excluded = {
        "run_id",
        "unit_id",
        "assignment_unit",
        "status",
        "stage",
        "date",
        "block",
        "cost",
        "revision",
    }
    for column in common - excluded:
        if column == "response":
            continue
        left = pd.to_numeric(candidate[column], errors="coerce")
        right = pd.to_numeric(reference[column], errors="coerce")
        if bool(left.notna().all() and right.notna().all()):
            names.add(str(column))
    return names


def _confirmation_normalise_response(
    frame: pd.DataFrame,
    response: str,
    label: str,
) -> pd.DataFrame:
    """Return a copy with a scalar numeric response column."""
    result = frame.copy(deep=True)
    if response not in result.columns and "response" in result.columns:
        values = result["response"]
        if bool(values.map(lambda value: isinstance(value, Mapping)).any()):
            extracted = values.map(
                lambda value: (
                    value.get(response) if isinstance(value, Mapping) else value
                )
            )
            result[response] = extracted
            if response != "response":
                result = result.drop(columns=["response"])
    if response not in result.columns:
        raise KeyError(f"{label} is missing response column {response!r}")
    numeric = pd.to_numeric(result[response], errors="coerce")
    invalid = result[response].notna() & numeric.isna()
    if bool(invalid.any()):
        raise TypeError(f"{label} response {response!r} must be numeric")
    if bool(numeric.isna().any()):
        raise ValueError(f"{label} response {response!r} contains missing values")
    if not np.isfinite(numeric.to_numpy(float)).all():
        raise ValueError(f"{label} response {response!r} must be finite")
    result[response] = numeric.astype(float)
    return result


def _confirmation_infer_factors(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    response: str,
    history: StageHistory,
    factors: Sequence[str] | None,
    model: SurfaceResult | RSMResult | None,
) -> tuple[str, ...]:
    """Infer factor columns when the response-surface result did not declare them."""
    if factors is not None:
        names = _column_names(factors, "factors")
        if not names:
            raise ValueError("factors must contain at least one factor")
        return names
    if isinstance(model, SurfaceResult):
        return tuple(model.factors)
    condition_names: list[str] = []
    for run in history.current_runs:
        for name in run.conditions:
            if name not in condition_names:
                condition_names.append(str(name))
    if condition_names and all(
        name in candidate.columns and name in reference.columns
        for name in condition_names
    ):
        return tuple(condition_names)
    excluded = {
        response,
        "response",
        "run_id",
        "unit_id",
        "assignment_unit",
        "status",
        "stage",
        "date",
        "block",
        "cost",
        "revision",
    }
    factor_names: list[str] = []
    for name in candidate.columns.intersection(reference.columns):
        if str(name) in excluded:
            continue
        left = pd.to_numeric(candidate[name], errors="coerce")
        right = pd.to_numeric(reference[name], errors="coerce")
        if bool(left.notna().all() and right.notna().all()):
            factor_names.append(str(name))
    if not factor_names:
        raise ValueError("factors must be supplied to obtain a model prediction")
    return tuple(factor_names)


def _confirmation_group_stats(
    frame: pd.DataFrame,
    response: str,
    level: float,
) -> dict[str, float]:
    """Summarize one randomized confirmation arm at run level."""
    values = frame[response].to_numpy(float)
    n = int(values.size)
    mean = float(np.mean(values))
    variance = float(np.var(values, ddof=1)) if n > 1 else np.nan
    standard_error = float(np.sqrt(variance / n)) if np.isfinite(variance) else np.nan
    if np.isfinite(standard_error):
        degrees_of_freedom = float(n - 1)
        critical = float(stats.t.ppf(1 - (1 - level) / 2, degrees_of_freedom))
        lower = mean - critical * standard_error
        upper = mean + critical * standard_error
    else:
        degrees_of_freedom = np.nan
        lower = upper = np.nan
    return {
        "n": float(n),
        "mean": mean,
        "variance": variance,
        "standard_error": standard_error,
        "degrees_of_freedom": degrees_of_freedom,
        "lower": float(lower),
        "upper": float(upper),
    }


def _confirmation_contrast_stats(
    candidate: Mapping[str, float],
    reference: Mapping[str, float],
    level: float,
) -> dict[str, float]:
    """Calculate candidate-minus-reference uncertainty from new runs only."""
    estimate = float(candidate["mean"] - reference["mean"])
    candidate_variance = float(candidate["variance"])
    reference_variance = float(reference["variance"])
    candidate_n = float(candidate["n"])
    reference_n = float(reference["n"])
    if np.isfinite(candidate_variance) and np.isfinite(reference_variance):
        variance = candidate_variance / candidate_n + reference_variance / reference_n
    else:
        variance = np.nan
    standard_error = float(np.sqrt(variance)) if np.isfinite(variance) else np.nan
    if np.isfinite(standard_error) and standard_error > 0:
        first = (candidate_variance / candidate_n) ** 2 / (candidate_n - 1)
        second = (reference_variance / reference_n) ** 2 / (reference_n - 1)
        denominator = first + second
        degrees_of_freedom = (
            float(variance**2 / denominator) if denominator > 0 else np.nan
        )
    elif np.isfinite(standard_error):
        degrees_of_freedom = np.inf
    else:
        degrees_of_freedom = np.nan
    if np.isfinite(standard_error):
        critical = (
            float(stats.t.ppf(1 - (1 - level) / 2, degrees_of_freedom))
            if np.isfinite(degrees_of_freedom)
            else float(stats.norm.ppf(1 - (1 - level) / 2))
        )
        lower = estimate - critical * standard_error
        upper = estimate + critical * standard_error
    else:
        lower = upper = np.nan
    return {
        "estimate": estimate,
        "variance": float(variance),
        "standard_error": standard_error,
        "degrees_of_freedom": degrees_of_freedom,
        "lower": float(lower),
        "upper": float(upper),
    }


def _confirmation_explicit_predictions(
    value: Any,
) -> tuple[float | None, float | None]:
    """Normalize explicit candidate/reference model predictions."""
    if value is None:
        return None, None
    if isinstance(value, Mapping):
        candidate = value.get("candidate", value.get("candidate_prediction"))
        reference = value.get("reference", value.get("reference_prediction"))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) != 2:
            raise ValueError("prediction must contain candidate and reference values")
        candidate, reference = value
    else:
        raise TypeError("prediction must be a mapping or a two-value sequence")
    values: list[float | None] = []
    for prediction_label, prediction in (
        ("candidate", candidate),
        ("reference", reference),
    ):
        if prediction is None:
            values.append(None)
            continue
        numeric = float(prediction)
        if not np.isfinite(numeric):
            raise ValueError(f"{prediction_label} prediction must be finite")
        values.append(numeric)
    if any(value is None for value in values):
        raise ValueError("prediction must provide both candidate and reference values")
    return values[0], values[1]


def _confirmation_prediction(
    fit_result: Any,
    frame: pd.DataFrame,
    factors: Sequence[str],
    label: str,
) -> float:
    """Predict the mean response at the observed confirmation settings."""
    missing = [name for name in factors if name not in frame.columns]
    if missing:
        raise KeyError(f"{label} is missing factor column {missing[0]!r}")
    settings = frame[list(factors)].copy()
    for name in factors:
        numeric = pd.to_numeric(settings[name], errors="coerce")
        if bool(numeric.isna().any()) or not np.isfinite(numeric.to_numpy(float)).all():
            raise ValueError(
                f"{label} factor {name!r} must contain finite numeric values"
            )
        settings[name] = numeric.astype(float)
    values = np.asarray(_fit_predict(fit_result, settings), dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"model prediction for {label} is not finite")
    return float(np.mean(values))


def _confirmation_outside_region(
    frame: pd.DataFrame,
    factors: Sequence[str],
    region: Mapping[str, Sequence[float]] | None,
    label: str,
) -> bool:
    """Check whether any new confirmation setting is outside its supported region."""
    if region is None:
        return False
    for name in factors:
        if name not in region:
            raise ValueError(f"admissible region is missing factor {name!r}")
        low, high = region[name]
        low = float(low)
        high = float(high)
        if not np.isfinite(low) or not np.isfinite(high) or low >= high:
            raise ValueError(
                f"admissible bound for {name!r} must have finite low < high"
            )
        values = pd.to_numeric(frame[name], errors="coerce")
        if bool(values.isna().any()):
            raise ValueError(f"{label} factor {name!r} contains missing values")
        if bool((values.lt(low) | values.gt(high)).any()):
            return True
    return False


@dataclass(frozen=True)
class ConfirmationResult:
    """Comparison of new randomized candidate and reference runs.

    The original :class:`StageHistory` is retained by reference and its complete
    revision table is copied into ``original_responses``.  Candidate and reference
    estimates use only the new input tables.  A disagreement is categorized as
    ``"drift"``, ``"measurement"`` or ``"extrapolation"`` so a prediction mismatch
    cannot silently replace the original stage responses.
    """

    history: StageHistory
    response: str
    factors: tuple[str, ...]
    candidate: pd.DataFrame
    reference: pd.DataFrame
    comparison: pd.DataFrame
    contrast: pd.DataFrame
    candidate_mean: float
    reference_mean: float
    observed_difference: float
    candidate_prediction: float
    reference_prediction: float
    predicted_difference: float
    candidate_residual: float
    reference_residual: float
    contrast_residual: float
    engineering_tolerance: float
    candidate_within_tolerance: bool
    reference_within_tolerance: bool
    contrast_within_tolerance: bool
    disagreement_categories: tuple[str, ...] = ()
    extrapolation: bool = False
    status: str = "confirmed"
    candidate_interval: tuple[float, float] = (np.nan, np.nan)
    reference_interval: tuple[float, float] = (np.nan, np.nan)
    contrast_interval: tuple[float, float] = (np.nan, np.nan)
    warnings: tuple[str, ...] = ()
    original_responses: pd.DataFrame = dataclass_field(default_factory=pd.DataFrame)
    model: SurfaceResult | RSMResult | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.history, StageHistory):
            raise TypeError("history must be a StageHistory")
        object.__setattr__(self, "factors", tuple(self.factors))
        for name in (
            "candidate",
            "reference",
            "comparison",
            "contrast",
            "original_responses",
        ):
            value = getattr(self, name)
            if not isinstance(value, pd.DataFrame):
                raise TypeError(f"{name} must be a pandas DataFrame")
            object.__setattr__(self, name, value.copy(deep=True))
        categories = tuple(
            dict.fromkeys(str(item) for item in self.disagreement_categories)
        )
        allowed = {"drift", "measurement", "extrapolation"}
        unknown = set(categories) - allowed
        if unknown:
            raise ValueError(f"unknown disagreement category: {sorted(unknown)[0]}")
        object.__setattr__(self, "disagreement_categories", categories)
        object.__setattr__(self, "warnings", tuple(str(item) for item in self.warnings))
        if self.status not in {"confirmed", "review"}:
            raise ValueError("status must be 'confirmed' or 'review'")

    @property
    def candidate_runs(self) -> pd.DataFrame:
        """Return a copy of the new candidate runs."""
        return self.candidate.copy(deep=True)

    @property
    def reference_runs(self) -> pd.DataFrame:
        """Return a copy of the new reference runs."""
        return self.reference.copy(deep=True)

    @property
    def comparison_table(self) -> pd.DataFrame:
        """Return candidate/reference model comparisons."""
        return self.comparison.copy(deep=True)

    @property
    def new_run_comparison(self) -> pd.DataFrame:
        """Alias for the new-run comparison table."""
        return self.comparison_table

    @property
    def review_categories(self) -> tuple[str, ...]:
        """Categories that require engineering or measurement review."""
        return self.disagreement_categories

    @property
    def categories(self) -> tuple[str, ...]:
        """Short alias for disagreement categories."""
        return self.disagreement_categories

    @property
    def disagreement(self) -> tuple[str, ...]:
        """Return disagreement categories without changing the original data."""
        return self.disagreement_categories

    @property
    def within_engineering_tolerance(self) -> bool:
        """Whether both arms and their contrast agree with the prediction tolerance."""
        return bool(
            self.candidate_within_tolerance
            and self.reference_within_tolerance
            and self.contrast_within_tolerance
        )

    @property
    def confirmed(self) -> bool:
        """Whether the new randomized comparison needs no review category."""
        return self.status == "confirmed"

    @property
    def review_required(self) -> bool:
        """Whether any disagreement category requires follow-up review."""
        return not self.confirmed

    @property
    def disagreement_category(self) -> str | None:
        """Return the first review category, or ``None`` when confirmation agrees."""
        return self.disagreement_categories[0] if self.disagreement_categories else None

    @property
    def model_predictions(self) -> Mapping[str, float]:
        """Return predicted means for the candidate and reference settings."""
        return {
            "candidate": float(self.candidate_prediction),
            "reference": float(self.reference_prediction),
        }

    @property
    def observed_contrast(self) -> float:
        """Alias for the new candidate-minus-reference response contrast."""
        return self.observed_difference

    @property
    def predicted_contrast(self) -> float:
        """Alias for the model candidate-minus-reference contrast."""
        return self.predicted_difference

    @property
    def original_stage_data(self) -> pd.DataFrame:
        """Return every original stage revision, including preserved responses."""
        return self.original_responses.copy(deep=True)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible confirmation audit record."""
        model = None
        if self.model is not None:
            model = (
                self.model.to_dict()
                if isinstance(self.model, SurfaceResult)
                else {
                    "formula": self.model.fit.formula,
                    "predicted_response": float(self.model.predicted_response),
                    "nature": self.model.nature,
                }
            )
        return {
            "response": self.response,
            "factors": list(self.factors),
            "history": self.history.to_dict(),
            "original_responses": _records(self.original_responses),
            "candidate": _records(self.candidate),
            "reference": _records(self.reference),
            "comparison": _records(self.comparison),
            "contrast": _records(self.contrast),
            "candidate_mean": self.candidate_mean,
            "reference_mean": self.reference_mean,
            "observed_difference": self.observed_difference,
            "candidate_prediction": self.candidate_prediction,
            "reference_prediction": self.reference_prediction,
            "predicted_difference": self.predicted_difference,
            "candidate_residual": self.candidate_residual,
            "reference_residual": self.reference_residual,
            "contrast_residual": self.contrast_residual,
            "engineering_tolerance": self.engineering_tolerance,
            "candidate_within_tolerance": self.candidate_within_tolerance,
            "reference_within_tolerance": self.reference_within_tolerance,
            "contrast_within_tolerance": self.contrast_within_tolerance,
            "within_engineering_tolerance": self.within_engineering_tolerance,
            "disagreement_categories": list(self.disagreement_categories),
            "review_categories": list(self.review_categories),
            "extrapolation": self.extrapolation,
            "status": self.status,
            "candidate_interval": list(self.candidate_interval),
            "reference_interval": list(self.reference_interval),
            "contrast_interval": list(self.contrast_interval),
            "warnings": list(self.warnings),
            "model": model,
        }

    as_dict = to_dict

    def to_json(self, **kwargs: Any) -> str:
        """Serialize the confirmation audit record as JSON."""
        return json.dumps(self.to_dict(), **kwargs)


def confirm_candidate(
    history: StageHistory | pd.DataFrame | Mapping[str, Any],
    candidate: pd.DataFrame | StageHistory | Mapping[str, Any],
    reference: pd.DataFrame | StageHistory | Mapping[str, Any],
    *,
    response: str | None = None,
    factors: Sequence[str] | None = None,
    model: SurfaceResult | RSMResult | None = None,
    surface: SurfaceResult | None = None,
    prediction: Mapping[str, float] | Sequence[float] | None = None,
    model_prediction: Mapping[str, float] | Sequence[float] | None = None,
    engineering_tolerance: float = 1e-8,
    tolerance: float | None = None,
    admissible_region: Mapping[str, Sequence[float]] | None = None,
    stage: str | None = None,
    level: float = 0.95,
) -> ConfirmationResult:
    """Confirm a candidate against new randomized reference runs.

    ``history`` is used only to fit or audit the response-surface prediction.  The
    candidate and reference tables are summarized independently, and never appended
    to or used to replace the stage history.  Supply ``model``/``surface`` to reuse
    a fitted model, or let the function fit the declared ``factors`` from history.
    Explicit ``prediction`` values may be used when the model was fit externally.
    """
    resolved_history = open_stage_history(history)
    candidate_frame = _confirmation_source_frame(candidate, "candidate")
    reference_frame = _confirmation_source_frame(reference, "reference")
    if response is None:
        names = _confirmation_response_candidates(candidate_frame, reference_frame)
        if len(names) != 1:
            raise ValueError(
                "response must be supplied when it cannot be inferred uniquely"
            )
        response = next(iter(names))
    response = _record_text("response", response)
    candidate_frame = _confirmation_normalise_response(
        candidate_frame, response, "candidate"
    )
    reference_frame = _confirmation_normalise_response(
        reference_frame, response, "reference"
    )
    if not 0 < float(level) < 1:
        raise ValueError("level must be between 0 and 1")
    if tolerance is not None:
        if engineering_tolerance != 1e-8:
            raise TypeError("provide engineering_tolerance or tolerance, not both")
        engineering_tolerance = tolerance
    engineering_tolerance = float(engineering_tolerance)
    if not np.isfinite(engineering_tolerance) or engineering_tolerance < 0:
        raise ValueError("engineering_tolerance must be finite and non-negative")

    if model is not None and surface is not None:
        raise TypeError("provide model or surface, not both")
    resolved_model: SurfaceResult | RSMResult | None = (
        surface if surface is not None else model
    )
    explicit_candidate, explicit_reference = _confirmation_explicit_predictions(
        model_prediction if model_prediction is not None else prediction
    )
    if model_prediction is not None and prediction is not None:
        raise TypeError("provide prediction or model_prediction, not both")
    factor_names = (
        _confirmation_infer_factors(
            candidate_frame,
            reference_frame,
            response,
            resolved_history,
            factors,
            resolved_model,
        )
        if (resolved_model is not None or explicit_candidate is None)
        else tuple(_column_names(factors, "factors") if factors is not None else ())
    )

    region = admissible_region
    fit_result: Any = None
    if isinstance(resolved_model, SurfaceResult):
        fit_result = resolved_model.rsm.fit
        if region is None:
            region = resolved_model.admissible_region
    elif isinstance(resolved_model, RSMResult):
        fit_result = resolved_model.fit
    elif resolved_model is not None:
        raise TypeError("model must be a SurfaceResult or RSMResult")
    if fit_result is None and (
        explicit_candidate is None or explicit_reference is None
    ):
        fitted_surface = analyze_stage(
            resolved_history,
            response,
            factor_names,
            stage=stage,
            admissible_region=admissible_region,
        )
        resolved_model = fitted_surface
        fit_result = fitted_surface.rsm.fit
        if region is None:
            region = fitted_surface.admissible_region
    if fit_result is not None:
        fitted_candidate = _confirmation_prediction(
            fit_result, candidate_frame, factor_names, "candidate"
        )
        fitted_reference = _confirmation_prediction(
            fit_result, reference_frame, factor_names, "reference"
        )
        candidate_prediction = (
            fitted_candidate if explicit_candidate is None else explicit_candidate
        )
        reference_prediction = (
            fitted_reference if explicit_reference is None else explicit_reference
        )
    else:
        if explicit_candidate is None or explicit_reference is None:
            raise ValueError(
                "a model or both candidate/reference predictions are required"
            )
        candidate_prediction = explicit_candidate
        reference_prediction = explicit_reference
    assert candidate_prediction is not None and reference_prediction is not None

    candidate_stats = _confirmation_group_stats(candidate_frame, response, float(level))
    reference_stats = _confirmation_group_stats(reference_frame, response, float(level))
    contrast_stats = _confirmation_contrast_stats(
        candidate_stats, reference_stats, float(level)
    )
    observed_difference = float(contrast_stats["estimate"])
    predicted_difference = float(candidate_prediction - reference_prediction)
    candidate_residual = float(candidate_stats["mean"] - candidate_prediction)
    reference_residual = float(reference_stats["mean"] - reference_prediction)
    contrast_residual = float(observed_difference - predicted_difference)
    candidate_within = bool(abs(candidate_residual) <= engineering_tolerance)
    reference_within = bool(abs(reference_residual) <= engineering_tolerance)
    contrast_within = bool(abs(contrast_residual) <= engineering_tolerance)
    outside_candidate = (
        _confirmation_outside_region(candidate_frame, factor_names, region, "candidate")
        if factor_names and region is not None
        else False
    )
    outside_reference = (
        _confirmation_outside_region(reference_frame, factor_names, region, "reference")
        if factor_names and region is not None
        else False
    )
    extrapolation = bool(outside_candidate or outside_reference)

    categories: list[str] = []
    if extrapolation:
        categories.append("extrapolation")
    if not (candidate_within and reference_within and contrast_within):
        same_direction = (
            np.isfinite(candidate_residual)
            and np.isfinite(reference_residual)
            and candidate_residual * reference_residual > 0
        )
        common_shift = (
            abs(candidate_residual - reference_residual) <= engineering_tolerance
        )
        if same_direction and common_shift:
            categories.append("drift")
        else:
            categories.append("measurement")
    categories = list(dict.fromkeys(categories))
    status = "review" if categories else "confirmed"
    warnings = []
    if extrapolation:
        warnings.append(
            "At least one confirmation setting is outside the supported admissible region."
        )
    if "drift" in categories:
        warnings.append(
            "Candidate and reference responses share a common shift from the model prediction."
        )
    if "measurement" in categories:
        warnings.append(
            "Candidate/reference agreement with the model is outside the engineering tolerance."
        )

    comparison = pd.DataFrame(
        [
            {
                "arm": "candidate",
                "n": int(candidate_stats["n"]),
                "observed_mean": candidate_stats["mean"],
                "predicted_mean": candidate_prediction,
                "residual": candidate_residual,
                "lower": candidate_stats["lower"],
                "upper": candidate_stats["upper"],
                "within_tolerance": candidate_within,
            },
            {
                "arm": "reference",
                "n": int(reference_stats["n"]),
                "observed_mean": reference_stats["mean"],
                "predicted_mean": reference_prediction,
                "residual": reference_residual,
                "lower": reference_stats["lower"],
                "upper": reference_stats["upper"],
                "within_tolerance": reference_within,
            },
        ]
    )
    contrast = pd.DataFrame(
        [
            {
                "contrast": "candidate - reference",
                "observed_difference": observed_difference,
                "predicted_difference": predicted_difference,
                "residual": contrast_residual,
                "standard_error": contrast_stats["standard_error"],
                "lower": contrast_stats["lower"],
                "upper": contrast_stats["upper"],
                "within_tolerance": contrast_within,
            }
        ]
    )
    original = resolved_history.to_frame(all_revisions=True)
    return ConfirmationResult(
        history=resolved_history,
        response=response,
        factors=factor_names,
        candidate=candidate_frame,
        reference=reference_frame,
        comparison=comparison,
        contrast=contrast,
        candidate_mean=float(candidate_stats["mean"]),
        reference_mean=float(reference_stats["mean"]),
        observed_difference=observed_difference,
        candidate_prediction=float(candidate_prediction),
        reference_prediction=float(reference_prediction),
        predicted_difference=predicted_difference,
        candidate_residual=candidate_residual,
        reference_residual=reference_residual,
        contrast_residual=contrast_residual,
        engineering_tolerance=engineering_tolerance,
        candidate_within_tolerance=candidate_within,
        reference_within_tolerance=reference_within,
        contrast_within_tolerance=contrast_within,
        disagreement_categories=tuple(categories),
        extrapolation=extrapolation,
        status=status,
        candidate_interval=(candidate_stats["lower"], candidate_stats["upper"]),
        reference_interval=(reference_stats["lower"], reference_stats["upper"]),
        contrast_interval=(contrast_stats["lower"], contrast_stats["upper"]),
        warnings=tuple(warnings),
        original_responses=original,
        model=resolved_model,
    )


def _report_json(value: Any) -> Any:
    """Convert report values to JSON-compatible display values."""
    try:
        return _json_value(value)
    except (TypeError, ValueError):
        return str(value)


def _report_display_frame(table: pd.DataFrame) -> pd.DataFrame:
    """Return a string-safe copy of a report table without mutating its source."""
    frame = table.copy()
    if frame.index.name is not None or not isinstance(frame.index, pd.RangeIndex):
        frame = frame.reset_index()

    def display(value: Any) -> str:
        try:
            missing = pd.isna(value)
        except (TypeError, ValueError):
            missing = False
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            return ""
        return _report_display_value(value)

    for column in frame.columns:
        frame[column] = frame[column].map(display)
    frame.columns = [str(column) for column in frame.columns]
    return frame


def _report_display_value(value: Any) -> str:
    """Format nested values consistently in Markdown and HTML cells."""
    if isinstance(value, (Mapping, list, tuple, set, frozenset)):
        return json.dumps(_report_json(value), ensure_ascii=False, sort_keys=True)
    if isinstance(value, float):
        if not np.isfinite(value):
            return ""
        return str(value)
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return _report_display_value(value.item())
    return str(value)


def _report_table_markdown(table: pd.DataFrame, empty: str = "No data.") -> str:
    """Render a DataFrame without requiring the optional ``tabulate`` package."""
    if table is None or table.empty:
        return empty
    frame = _report_display_frame(table)
    if frame.shape[1] == 0:
        return empty
    columns = [str(column) for column in frame.columns]
    rows = [
        [str(value) for value in row]
        for row in frame.itertuples(index=False, name=None)
    ]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _report_table_html(table: pd.DataFrame) -> str:
    """Render a report table as escaped, dependency-free HTML."""
    if table is None or table.empty:
        return "<p>No data.</p>"
    return _report_display_frame(table).to_html(
        index=False, border=0, classes="report-table", escape=True
    )


def _report_value_frame(value: Any) -> pd.DataFrame:
    """Normalize a caller-supplied table or record collection."""
    if value is None:
        return pd.DataFrame()
    if isinstance(value, pd.DataFrame):
        return value.copy()
    if isinstance(value, pd.Series):
        return value.to_frame().reset_index()
    if isinstance(value, Mapping):
        if not value:
            return pd.DataFrame()
        if all(isinstance(item, Mapping) for item in value.values()):
            return pd.DataFrame.from_dict(value, orient="index").reset_index()
        return pd.DataFrame([dict(value)])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return pd.DataFrame(list(value))
    return pd.DataFrame()


def _report_metric_dict(metric: Any) -> dict[str, Any]:
    """Return a compact metric declaration for the protocol table."""
    if hasattr(metric, "to_dict"):
        try:
            return dict(metric.to_dict())
        except (TypeError, ValueError):
            pass
    if isinstance(metric, Mapping):
        return dict(metric)
    return {"name": str(metric)}


def _report_result_value(source: Any, name: str, default: Any = None) -> Any:
    if source is None:
        return default
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


_DECISION_CLASSES = {"adopt", "reject", "inconclusive", "review-data"}


def _decision_class(value: Any) -> str:
    """Normalize public decision labels without changing stored decisions."""
    return str(value or "").strip().lower().replace("_", "-")


def _metric_value_for_report(metric: Any, name: str, default: Any = None) -> Any:
    if metric is None:
        return default
    if isinstance(metric, Mapping):
        return metric.get(name, default)
    return getattr(metric, name, default)


def _report_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _report_rows(source: Any, metric: Any = None) -> list[dict[str, Any]]:
    """Normalize estimator output to effect rows used by decision rules."""
    if source is None:
        return []
    if isinstance(source, BayesianResult):
        posterior = source.posterior_parameters
        rows = []
        for left, right in source.contrasts:
            left_mean = posterior[left][0] / sum(posterior[left])
            right_mean = posterior[right][0] / sum(posterior[right])
            probability = source.contrast_probabilities.get((left, right))
            interval = source.contrast_intervals.get((left, right), (None, None))
            rows.append(
                {
                    "metric": _metric_value_for_report(metric, "name", source.response),
                    "treatment": left,
                    "control": right,
                    "estimate": left_mean - right_mean,
                    "lower": interval[0],
                    "upper": interval[1],
                    "posterior_probability": probability,
                    "threshold": source.threshold,
                    "p_value": None,
                }
            )
        return rows
    if isinstance(source, MonitoringResult):
        return [
            {
                "metric": _metric_value_for_report(
                    metric, "name", source.plan.response
                ),
                "treatment": source.plan.treatment,
                "control": source.plan.control,
                "estimate": source.estimate,
                "lower": source.lower,
                "upper": source.upper,
                "p_value": source.p_value,
                "monitoring_decision": source.decision,
            }
        ]
    if isinstance(source, PrecisionResult):
        frame = source.effects.copy()
    elif isinstance(source, RatioMetricResult):
        frame = source.contrasts.copy()
    elif isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        contrasts = _report_result_value(source, "contrasts")
        if isinstance(contrasts, pd.DataFrame):
            frame = contrasts.copy()
        elif contrasts is not None and not isinstance(contrasts, (str, bytes)):
            contrast_rows: list[dict[str, Any]] = []
            for item in contrasts:
                if isinstance(item, Mapping):
                    contrast_rows.append(dict(item))
                elif isinstance(item, Sequence) and len(item) == 2:
                    contrast_rows.append({"treatment": item[0], "control": item[1]})
            frame = pd.DataFrame(contrast_rows)
        else:
            values = _report_result_value(source, "effect")
            if values is None:
                values = _report_result_value(source, "estimate")
            if values is None:
                return []
            frame = pd.DataFrame(
                [
                    {
                        "estimate": values,
                        "lower": _report_result_value(source, "lower"),
                        "upper": _report_result_value(source, "upper"),
                        "p_value": _report_result_value(source, "p_value"),
                    }
                ]
            )
    if frame.empty:
        return []
    metric_name = _metric_value_for_report(metric, "name")
    if metric_name is not None and "metric" in frame:
        selected = frame.loc[frame["metric"].eq(metric_name)]
        if selected.empty:
            return []
        frame = selected
    if metric is not None and "role" in frame:
        role = _metric_value_for_report(metric, "role")
        selected = frame.loc[frame["role"].eq(role)]
        if selected.empty:
            return []
        frame = selected
    rows = frame.to_dict(orient="records")
    for row in rows:
        if "adjusted_effect" in row:
            row["estimate"] = row.get("adjusted_effect")
            row["lower"] = row.get("adjusted_lower")
            row["upper"] = row.get("adjusted_upper")
        row.setdefault("metric", metric_name)
    return rows


def _quality_issue_rows(source: Any) -> list[dict[str, Any]]:
    """Extract quality findings from audits, validations, mappings and tables."""
    if source is None:
        return []
    if isinstance(source, pd.DataFrame):
        return [dict(row) for row in source.to_dict(orient="records")]
    if isinstance(source, Mapping):
        rows: list[dict[str, Any]] = []
        for key in ("issues", "blockers"):
            value = source.get(key, ()) or ()
            if isinstance(value, Mapping):
                value = [value]
            for issue in value:
                if isinstance(issue, Mapping):
                    rows.append(dict(issue))
                else:
                    rows.append(
                        {
                            "message": str(issue),
                            "severity": "blocker" if key == "blockers" else "warning",
                        }
                    )
        if any(key in source for key in ("severity", "code", "message")):
            rows.append(dict(source))
        return rows
    issues = _report_result_value(source, "issues", ()) or ()
    blockers = _report_result_value(source, "blockers", ()) or ()
    values = list(issues) + list(blockers)
    rows = []
    for issue in values:
        if isinstance(issue, Mapping):
            rows.append(dict(issue))
        elif hasattr(issue, "to_dict"):
            rows.append(dict(issue.to_dict()))
        else:
            rows.append(
                {
                    "message": str(issue),
                    "severity": "blocker" if issue in blockers else "warning",
                }
            )
    return rows


def _quality_blockers(data_quality: Any, result: Any) -> tuple[str, ...]:
    """Return only findings that must prevent a confirmatory decision."""
    blockers: list[str] = []
    if (
        isinstance(data_quality, Mapping)
        and _decision_class(data_quality.get("status")) == "review-data"
    ):
        blockers.append(
            str(data_quality.get("message", "The data-quality audit requires review."))
        )
    for issue in _quality_issue_rows(data_quality):
        severity = str(issue.get("severity", "")).lower()
        code = str(issue.get("code", "")).lower()
        message = str(issue.get("message", issue.get("reason", "")))
        serious = any(
            token in f"{code} {message}"
            for token in (
                "assignment conflict",
                "assigned to more than one",
                "exposure",
                "crossover",
                "loss",
                "window",
                "missing_outcome",
                "missing outcome",
                "srm",
                "invalid date",
                "conflict",
            )
        )
        if (
            severity == "blocker"
            or serious
            and severity in {"error", "critical", "warning", ""}
        ):
            blockers.append(message or code or "A data-quality blocker was recorded.")
    validation = _report_result_value(result, "validation")
    for issue in _quality_issue_rows(validation):
        code = str(issue.get("code", "")).lower()
        severity = str(issue.get("severity", "")).lower()
        if severity == "blocker" or "missing_outcome" in code:
            blockers.append(str(issue.get("message", code)))
    missing_units = _report_result_value(result, "missing_units", 0)
    excluded_units = _report_result_value(result, "excluded_units", 0)
    if _report_float(missing_units) and float(missing_units) > 0:
        blockers.append("Monitoring has missing outcome units.")
    if _report_float(excluded_units) and float(excluded_units) > 0:
        blockers.append("Observed outcome loss excluded assignment units.")
    return tuple(dict.fromkeys(value for value in blockers if value.strip()))


def _scope_is_confirmatory(source: Any) -> bool:
    value = _report_result_value(source, "confirmatory", True)
    return bool(value) and not bool(_report_result_value(source, "exploratory", False))


def _evaluate_primary(
    source: Any, metric: Any
) -> tuple[str, list[dict[str, Any]], str]:
    """Apply one primary metric's practical threshold and interval rule."""
    if source is None:
        return "inconclusive", [], "No confirmatory primary result was supplied."
    if not _scope_is_confirmatory(source):
        return (
            "inconclusive",
            [],
            "The selected primary result is exploratory and cannot change the confirmatory decision.",
        )
    rows = _report_rows(source, metric)
    if not rows:
        declared = _decision_class(_report_result_value(source, "decision"))
        if declared in _DECISION_CLASSES:
            return (
                declared,
                [],
                "The selected result supplied the declared decision state.",
            )
        return (
            "inconclusive",
            [],
            "The primary result has no usable effect and interval.",
        )
    direction = str(_metric_value_for_report(metric, "direction", "higher")).lower()
    threshold = _report_float(_metric_value_for_report(metric, "minimum_benefit"))
    if isinstance(source, BayesianResult):
        threshold = _report_float(source.threshold)
    if threshold is None:
        threshold = _report_float(_report_result_value(source, "threshold")) or 0.0
    evaluated: list[dict[str, Any]] = []
    states: list[str] = []
    for row in rows:
        estimate = _report_float(row.get("estimate", row.get("effect")))
        lower = _report_float(row.get("lower"))
        upper = _report_float(row.get("upper"))
        if direction == "lower":
            favorable_estimate = None if estimate is None else -estimate
            favorable_lower = None if upper is None else -upper
            favorable_upper = None if lower is None else -lower
        else:
            favorable_estimate = estimate
            favorable_lower, favorable_upper = lower, upper
        row = dict(row)
        row.update(
            {
                "practical_threshold": threshold,
                "favorable_estimate": favorable_estimate,
                "favorable_lower": favorable_lower,
                "favorable_upper": favorable_upper,
                "scope": "confirmatory",
            }
        )
        evaluated.append(row)
        if favorable_lower is not None and favorable_upper is not None:
            if favorable_lower > threshold:
                states.append("adopt")
            elif favorable_upper < threshold:
                states.append("reject")
            else:
                states.append("inconclusive")
            continue
        declared = _decision_class(row.get("monitoring_decision"))
        if declared == "stop-for-benefit":
            states.append("adopt")
        elif declared == "stop-for-harm":
            states.append("reject")
        elif "posterior_probability" in row:
            probability = _report_float(row.get("posterior_probability"))
            selected = _report_result_value(source, "decision")
            treatment = row.get("treatment")
            if probability is not None and probability > 0.5:
                states.append(
                    "adopt"
                    if selected == treatment or selected is None
                    else "inconclusive"
                )
            elif probability is not None:
                states.append("reject")
            else:
                states.append("inconclusive")
        else:
            states.append("inconclusive")
    if "reject" in states:
        classification = "reject"
    elif states and all(state == "adopt" for state in states):
        classification = "adopt"
    else:
        classification = "inconclusive"
    return (
        classification,
        evaluated,
        "The primary interval was compared with its declared practical threshold.",
    )


def _guardrail_entries(guardrails: Any, metric: Any) -> list[dict[str, Any]]:
    """Find evidence for one declared guardrail without treating declarations as data."""
    if guardrails is None:
        return []
    if isinstance(guardrails, Mapping):
        value = guardrails.get(_metric_value_for_report(metric, "name"))
        if value is not None:
            return _report_rows(value, metric)
    if not isinstance(guardrails, (Mapping, pd.DataFrame)):
        rows = _report_rows(guardrails, metric)
        if rows:
            return rows
    frame = _report_value_frame(guardrails)
    if not frame.empty:
        name = _metric_value_for_report(metric, "name")
        if "metric" in frame:
            selected = frame.loc[frame["metric"].eq(name)]
            if selected.empty:
                return []
            frame = selected
        if "name" in frame:
            selected = frame.loc[frame["name"].eq(name)]
            if selected.empty:
                return []
            frame = selected
        return [dict(row) for row in frame.to_dict(orient="records")]
    if isinstance(guardrails, Mapping):
        return _report_rows(
            guardrails.get(_metric_value_for_report(metric, "name")), metric
        )
    return []


def _evaluate_guardrails(
    guardrails: Any,
    declared: Sequence[Any],
    alpha: float,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    if not declared:
        return "pass", [], []
    rows: list[dict[str, Any]] = []
    reasons: list[str] = []
    states: list[str] = []
    for metric in declared:
        name = _metric_value_for_report(metric, "name", "guardrail")
        evidence = _guardrail_entries(guardrails, metric)
        if not evidence:
            states.append("missing")
            reasons.append(f"No result was supplied for guardrail {name!r}.")
            rows.append({"metric": name, "scope": "confirmatory", "status": "missing"})
            continue
        direction = str(_metric_value_for_report(metric, "direction", "higher")).lower()
        margin = _report_float(_metric_value_for_report(metric, "harm_margin"))
        if margin is None:
            margin = (
                _report_float(_metric_value_for_report(metric, "minimum_benefit"))
                or 0.0
            )
        for evidence_row in evidence:
            row = dict(evidence_row)
            estimate = _report_float(row.get("estimate", row.get("effect")))
            lower = _report_float(row.get("lower"))
            upper = _report_float(row.get("upper"))
            if direction == "lower":
                harm_estimate = None if estimate is None else -estimate
                harm_lower = None if upper is None else -upper
                harm_upper = None if lower is None else -lower
            else:
                harm_estimate, harm_lower, harm_upper = estimate, lower, upper
            harmful = harm_lower is not None and harm_lower > margin
            within = harm_upper is not None and harm_upper <= margin
            if harmful:
                status = "harm"
                states.append("harm")
                reasons.append(f"Guardrail {name!r} exceeds its harm margin.")
            elif within:
                status = "pass"
                states.append("pass")
            elif (
                harm_estimate is not None
                and harm_estimate > margin
                and row.get("p_value") is not None
                and _report_float(row.get("p_value")) is not None
                and float(row["p_value"]) <= alpha
            ):
                status = "harm"
                states.append("harm")
                reasons.append(
                    f"Guardrail {name!r} exceeds its harm margin under the declared error rule."
                )
            else:
                status = "uncertain"
                states.append("uncertain")
            row.update(
                {
                    "metric": name,
                    "harm_margin": margin,
                    "harm_estimate": harm_estimate,
                    "harm_lower": harm_lower,
                    "harm_upper": harm_upper,
                    "status": status,
                    "scope": "confirmatory",
                }
            )
            rows.append(row)
    if "harm" in states:
        return "harm", rows, reasons
    if "missing" in states:
        return "missing", rows, reasons
    if "uncertain" in states:
        return "uncertain", rows, reasons
    return "pass", rows, reasons


def combine_sequential_outputs(
    protocol: SequentialProtocol | Mapping[str, Any],
    *,
    fixed_horizon: Any = None,
    fixed_horizon_reference: Any = None,
    precision: Any = None,
    monitoring: Any = None,
    bayesian: Any = None,
    selected_result: Any = None,
    guardrails: Any = None,
    exploratory_metrics: Any = None,
    data_quality: Any = None,
    decision: Any = None,
    outputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine analysis outputs under the declared primary and guardrail rules.

    Exactly one selected option supplies the confirmatory result.  A fixed-horizon
    result supplied alongside a non-default option is retained as a reference and
    is never substituted for the selected result.  Guardrail evidence and explicit
    quality blockers are evaluated before adoption or rejection; extra metrics and
    segments are returned as exploratory evidence only.
    """
    option = (
        protocol.option
        if isinstance(protocol, SequentialProtocol)
        else str(protocol.get("option", "fixed"))
    )
    primary_metric = (
        protocol.primary_metric
        if isinstance(protocol, SequentialProtocol)
        else protocol.get("primary_metric")
    )
    declared_guardrails = (
        protocol.guardrails
        if isinstance(protocol, SequentialProtocol)
        else tuple(protocol.get("guardrails", ()) or ())
    )
    candidates = {
        "fixed": (
            fixed_horizon if fixed_horizon is not None else fixed_horizon_reference
        ),
        "precision": precision,
        "monitoring": monitoring,
        "bayesian": bayesian,
    }
    if outputs is not None:
        if not isinstance(outputs, Mapping):
            raise TypeError("outputs must be a mapping or None")
        candidates.update({str(key): value for key, value in outputs.items()})
    selected = selected_result
    if isinstance(selected, Mapping) and option in selected:
        selected = selected[option]
    if selected is None:
        selected = candidates.get(option)
    if selected is None:
        selected = next(
            (value for value in candidates.values() if value is not None), None
        )
    blockers = list(_quality_blockers(data_quality, selected))
    explicit = decision if isinstance(decision, Mapping) else {}
    declared = _decision_class(
        decision
        if isinstance(decision, str)
        else explicit.get("classification", explicit.get("decision"))
    )
    primary_class, primary_rows, primary_reason = _evaluate_primary(
        selected, primary_metric
    )
    guardrail_class, guardrail_rows, guardrail_reasons = _evaluate_guardrails(
        guardrails,
        declared_guardrails,
        float(
            protocol.spec.alpha
            if isinstance(protocol, SequentialProtocol)
            else protocol.get("alpha", 0.05)
        ),
    )
    # Preserve the established monitoring convenience: a boundary stop can be
    # rendered before a separate guardrail result is attached.  Once guardrail
    # evidence or a quality audit is supplied, the missing-data rule below applies.
    if (
        guardrail_class == "missing"
        and guardrails is None
        and data_quality is None
        and isinstance(selected, MonitoringResult)
        and selected.boundary_crossed
    ):
        guardrail_class = "pass"
        guardrail_reasons = []
    reasons = list(guardrail_reasons)
    if blockers:
        classification = "review-data"
        reasons = [*blockers, *reasons]
    elif not _scope_is_confirmatory(selected):
        classification = "inconclusive"
        reasons.append(
            "The selected result is exploratory and cannot change the confirmatory decision."
        )
    elif guardrail_class == "harm":
        classification = "reject"
    elif guardrail_class == "uncertain":
        classification = "inconclusive"
    elif declared in _DECISION_CLASSES:
        classification = declared
        reasons = [
            str(explicit.get("rationale", "The declared decision was retained."))
        ]
    elif guardrail_class == "missing":
        classification = "review-data"
    else:
        classification = primary_class
    confirmatory = _scope_is_confirmatory(selected) and classification != "review-data"
    controlled = (
        bool(_report_result_value(selected, "error_controlled", True)) and confirmatory
    )
    follow_up = (
        "Run a replication, temporal reversal, or long-term holdout and monitor the declared primary and guardrail metric windows."
        if classification == "adopt" and confirmatory
        else (
            "Review assignment, exposure, missingness, and metric windows before making a confirmatory decision."
            if classification == "review-data"
            else "Collect the next scheduled information or additional data needed to resolve the uncertainty."
        )
    )
    exploratory = _report_value_frame(exploratory_metrics)
    if not exploratory.empty:
        exploratory = exploratory.copy()
        if "scope" not in exploratory:
            exploratory["scope"] = "exploratory"
        if "exploratory" not in exploratory:
            exploratory["exploratory"] = True
    return {
        "classification": classification,
        "declared_decision": declared or None,
        "analysis_option": option,
        "selected_option": _report_result_value(selected, "decision"),
        "confirmatory": confirmatory,
        "error_controlled": controlled,
        "rationale": " ".join(
            dict.fromkeys(value for value in [primary_reason, *reasons] if value)
        ),
        "blockers": tuple(dict.fromkeys(blockers)),
        "primary": primary_rows,
        "guardrails": guardrail_rows,
        "exploratory_metrics": exploratory,
        "follow_up": follow_up,
        "fixed_horizon_reference": (
            candidates.get("fixed") if option != "fixed" else None
        ),
    }


# Descriptive aliases for callers that use decision- or report-oriented terminology.
evaluate_sequential_decision = combine_sequential_outputs
decide_sequential = combine_sequential_outputs


@dataclass(frozen=True)
class SequentialReport:
    """Shareable report for one declared sequential-analysis scope.

    The report is a presentation layer.  It consumes already calculated protocol,
    validation, fixed-horizon, precision, monitoring, Bayesian and staged results;
    it never reruns an estimator.  Every table is rebuilt as a copy so rendering
    one format cannot mutate an analysis result or a caller-owned DataFrame.

    ``selected_result`` is the primary result to report.  The optional
    ``monitoring`` and ``posterior`` arguments are useful when a report combines a
    selected result with an explicitly supplied plan/state or posterior table.
    ``estimates`` is accepted as a descriptive alias for ``selected_result``.
    """

    protocol: SequentialProtocol | Mapping[str, Any]
    data_quality: Any = None
    fixed_horizon_reference: Any = None
    selected_result: Any = None
    decision: Any = None
    limitations: Sequence[str] = ()
    next_action: str | None = None
    title: str = "Sequential experiment report"
    estimates: Any = None
    monitoring: Any = None
    posterior: Any = None
    stage_history: Any = None
    surface: Any = None
    data: pd.DataFrame | None = None
    guardrails: Any = None
    exploratory_metrics: Any = None
    fixed_horizon: Any = None
    precision: Any = None
    bayesian: Any = None
    outputs: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.protocol, (SequentialProtocol, Mapping)):
            raise TypeError("protocol must be a SequentialProtocol or mapping")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("title must be a non-empty string")
        if self.data is not None and not isinstance(self.data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if self.next_action is not None and not isinstance(self.next_action, str):
            raise TypeError("next_action must be a string or None")
        if self.outputs is not None and not isinstance(self.outputs, Mapping):
            raise TypeError("outputs must be a mapping or None")
        option = (
            self.protocol.option
            if isinstance(self.protocol, SequentialProtocol)
            else str(self.protocol.get("option", "fixed"))
        )
        if (
            self.fixed_horizon_reference is None
            and self.fixed_horizon is not None
            and option != "fixed"
        ):
            object.__setattr__(self, "fixed_horizon_reference", self.fixed_horizon)
        # Preserve the original fixed-horizon calculation whenever the caller has
        # supplied enough data to run it.  Failure to calculate a reference must
        # not make a report unusable for a selected extension result.
        if (
            self.fixed_horizon_reference is None
            and self.data is not None
            and option != "fixed"
            and isinstance(self.protocol, SequentialProtocol)
        ):
            try:
                from doe4all.ab import analyze_ab_test

                reference = analyze_ab_test(self.data, self.protocol.spec)
            except (KeyError, TypeError, ValueError):
                reference = None
            if reference is not None:
                object.__setattr__(self, "fixed_horizon_reference", reference)

    @property
    def result(self) -> Any:
        """Return the result for the protocol option, including aliases."""
        option = self.analysis_option
        selected = self.selected_result
        if isinstance(selected, Mapping) and option in selected:
            selected = selected[option]
        if selected is not None:
            return selected
        if self.outputs is not None and option in self.outputs:
            return self.outputs[option]
        if self.estimates is not None:
            return self.estimates
        option_results = {
            "fixed": (
                self.fixed_horizon
                if self.fixed_horizon is not None
                else (self.fixed_horizon_reference if option == "fixed" else None)
            ),
            "precision": self.precision,
            "monitoring": self.monitoring,
            "bayesian": self.bayesian if self.bayesian is not None else self.posterior,
        }
        if option_results.get(option) is not None:
            return option_results[option]
        if self.posterior is not None:
            return self.posterior
        if self.monitoring is not None:
            return self.monitoring
        return None

    @property
    def analysis_option(self) -> str:
        """Return the exactly declared option that produced the report result."""
        if isinstance(self.protocol, SequentialProtocol):
            return self.protocol.option
        return str(self.protocol.get("option", "fixed"))

    def _protocol_value(self, name: str, default: Any = None) -> Any:
        if isinstance(self.protocol, SequentialProtocol):
            return getattr(self.protocol, name, default)
        return self.protocol.get(name, default)

    @property
    def protocol_table(self) -> pd.DataFrame:
        """Return the declared protocol and estimand as a two-column table."""
        if isinstance(self.protocol, SequentialProtocol):
            metrics = self.protocol.metrics
            primary = self.protocol.primary_metric
            guardrails = self.protocol.guardrails
            rows = [
                ("experiment_id", self.protocol.spec.experiment_id),
                ("analysis_option", self.protocol.option),
                ("control", self.protocol.control),
                ("variants", self.protocol.variants),
                ("allocation", self.protocol.allocation),
                ("assignment_unit", self.protocol.assignment_unit),
                ("analysis_unit", self.protocol.analysis_unit),
                ("analysis_aggregation", self.protocol.analysis_aggregation),
                ("eligibility", self.protocol.spec.eligibility),
                ("primary_metric", _report_metric_dict(primary)),
                (
                    "guardrail_metrics",
                    [_report_metric_dict(item) for item in guardrails],
                ),
                ("metrics", [_report_metric_dict(item) for item in metrics]),
                ("contrast_family", self.protocol.contrast_family),
                ("alpha", self.protocol.spec.alpha),
                ("pre_treatment_history", self.protocol.pre_treatment_history),
                (
                    "ratio_metrics",
                    [_report_metric_dict(item) for item in self.protocol.ratio_metrics],
                ),
                ("review_schedule", self.protocol.review_schedule),
                ("spending_method", self.protocol.spending_method),
                ("boundary_type", self.protocol.boundary_type),
                ("practical_threshold", self.protocol.practical_threshold),
                ("priors", self.protocol.priors),
                ("losses", self.protocol.losses),
                ("calibration_id", self.protocol.calibration_id),
            ]
        else:
            payload = dict(self.protocol)
            rows = [(str(key), value) for key, value in payload.items()]
        return pd.DataFrame(
            [
                {"field": field_name, "value": _report_json(value)}
                for field_name, value in rows
            ]
        )

    @property
    def _quality_source(self) -> Any:
        source = self.data_quality
        if source is None and isinstance(self.result, PrecisionResult):
            return self.result.validation
        return source

    @property
    def data_quality_table(self) -> pd.DataFrame:
        """Return data-quality findings and assignment-unit missingness."""
        source = self._quality_source
        rows: list[dict[str, Any]] = []
        if isinstance(source, PrecisionResult):
            source = source.validation
        if isinstance(source, AssignmentPanelValidation):
            for issue in source.issues:
                rows.append(issue.to_dict())
            for record in source.by_variant.to_dict(orient="records"):
                rows.append(
                    {
                        "code": "variant_counts",
                        "severity": "info",
                        "message": "Assignment-unit counts and missingness by variant.",
                        "affects": (record.get("variant"),),
                        "evidence": record,
                    }
                )
            if not rows:
                rows.append(
                    {
                        "code": "data_quality_pass",
                        "severity": "info",
                        "message": "No assignment-panel data-quality issues were recorded.",
                        "affects": (),
                        "evidence": {},
                    }
                )
        elif isinstance(source, pd.DataFrame):
            return source.copy()
        elif isinstance(source, Mapping):
            frame = _report_value_frame(source)
            if not frame.empty:
                return frame
        elif source is not None:
            if hasattr(source, "issues"):
                for issue in _report_result_value(source, "issues", ()):
                    rows.append(
                        issue.to_dict()
                        if hasattr(issue, "to_dict")
                        else {"message": str(issue)}
                    )
            if hasattr(source, "warnings"):
                rows.extend(
                    {
                        "code": "analysis_warning",
                        "severity": "warning",
                        "message": str(message),
                        "affects": (),
                        "evidence": {},
                    }
                    for message in source.warnings
                )
        result = self.result
        if isinstance(result, PrecisionResult):
            for record in result.missing_counts.to_dict(orient="records"):
                rows.append(
                    {
                        "code": "missingness_by_variant",
                        "severity": (
                            "warning"
                            if any(
                                int(value) > 0
                                for key, value in record.items()
                                if "missing" in str(key)
                            )
                            else "info"
                        ),
                        "message": "Precision-analysis assignment-unit counts by variant.",
                        "affects": (record.get("variant"),),
                        "evidence": record,
                    }
                )
        if isinstance(result, BayesianResult) and result.excluded_units:
            rows.append(
                {
                    "code": "excluded_units",
                    "severity": "warning",
                    "message": "Assignment units without an observed conversion were excluded.",
                    "affects": (result.assignment_unit,),
                    "evidence": {"units": result.excluded_units},
                }
            )
        if isinstance(result, MonitoringResult) and result.missing_units:
            rows.append(
                {
                    "code": "missing_outcome",
                    "severity": "warning",
                    "message": "Assignment units with missing monitoring outcomes were excluded.",
                    "affects": (result.plan.response,),
                    "evidence": {"units": result.missing_units},
                }
            )
        if self.data is not None:
            rows.append(
                {
                    "code": "input_rows",
                    "severity": "info",
                    "message": "Rows supplied to the report.",
                    "affects": (),
                    "evidence": {"rows": int(len(self.data))},
                }
            )
            missing = self.data.isna().sum()
            for column, count in missing[missing > 0].items():
                rows.append(
                    {
                        "code": "missing_column_values",
                        "severity": "warning",
                        "message": f"Column {column!r} contains missing values.",
                        "affects": (str(column),),
                        "evidence": {"count": int(count)},
                    }
                )
        if not rows:
            rows.append(
                {
                    "code": "data_quality_not_supplied",
                    "severity": "info",
                    "message": "No separate data-quality audit was supplied.",
                    "affects": (),
                    "evidence": {},
                }
            )
        return pd.DataFrame(rows)

    @property
    def estimates_table(self) -> pd.DataFrame:
        """Return the selected raw, adjusted, ratio or scheduled-look estimates."""
        source = self.result
        if isinstance(source, PrecisionResult):
            return source.effects.copy()
        if isinstance(source, RatioMetricResult):
            return source.contrasts.copy()
        if isinstance(source, MonitoringResult):
            return pd.DataFrame(
                [
                    {
                        "information_fraction": source.information_fraction,
                        "sample_size": source.sample_size,
                        "estimate": source.estimate,
                        "standard_error": source.standard_error,
                        "lower": source.lower,
                        "upper": source.upper,
                        "statistic": source.statistic,
                        "p_value": source.p_value,
                        "n_control": source.n_control,
                        "n_treatment": source.n_treatment,
                    }
                ]
            )
        if isinstance(source, BayesianResult):
            return self.posterior_contrasts_table
        if isinstance(source, SurfaceResult):
            return source.desirability_interval.copy()
        if isinstance(source, pd.DataFrame):
            return source.copy()
        for name in ("effects", "contrasts", "estimates", "table"):
            value = _report_result_value(source, name)
            if isinstance(value, pd.DataFrame):
                return value.copy()
        return _report_value_frame(source)

    @property
    def fixed_horizon_reference_table(self) -> pd.DataFrame:
        """Return the separately labelled fixed-horizon reference result."""
        source = self.fixed_horizon_reference
        if source is None and self.analysis_option != "fixed":
            source = self.fixed_horizon
        if source is None:
            return pd.DataFrame()
        if isinstance(source, pd.DataFrame):
            return source.copy()
        for name in ("comparisons", "effects", "contrasts", "estimates", "table"):
            value = _report_result_value(source, name)
            if isinstance(value, pd.DataFrame):
                return value.copy()
        return _report_value_frame(
            source.to_dict() if hasattr(source, "to_dict") else source
        )

    def _monitoring_components(self) -> tuple[Any, Any]:
        source = self.monitoring
        if source is None and isinstance(self.result, MonitoringResult):
            source = self.result
        if isinstance(source, MonitoringResult):
            return source.plan, source.state
        if isinstance(source, MonitoringPlan):
            return source, None
        if isinstance(source, MonitoringState):
            return None, source
        if isinstance(source, Mapping):
            if "plan" in source or "state" in source:
                plan = source.get("plan")
                state = source.get("state", source.get("monitoring_state"))
            elif "looks" in source:
                plan, state = None, source
            else:
                plan, state = source, None
            if isinstance(plan, Mapping):
                plan = MonitoringPlan.from_dict(plan)
            if isinstance(state, Mapping):
                state = MonitoringState.from_dict(state)
            return plan, state
        if source is not None:
            plan = _report_result_value(source, "plan")
            state = _report_result_value(
                source, "state", _report_result_value(source, "monitoring_state")
            )
            if isinstance(plan, Mapping):
                plan = MonitoringPlan.from_dict(plan)
            if isinstance(state, Mapping):
                state = MonitoringState.from_dict(state)
            return plan, state
        return None, None

    @property
    def stopping_table(self) -> pd.DataFrame:
        """Return scheduled looks with alpha, boundaries and accepted state."""
        plan, state = self._monitoring_components()
        if plan is not None:
            schedule = tuple(plan.review_schedule)
            sample_sizes = tuple(plan.sample_sizes)
            spending = tuple(plan.alpha_spending)
            boundaries = tuple(plan.boundaries)
        elif state is not None:
            schedule = tuple(state.review_schedule)
            sample_sizes = tuple(
                max(1, int(math.ceil(state.maximum_sample_size * fraction)))
                for fraction in schedule
            )
            spending = tuple(state.alpha_spending)
            boundaries = tuple(state.boundaries)
        else:
            schedule = tuple(self._protocol_value("review_schedule", ()) or ())
            sample_sizes = spending = boundaries = ()
        looks = tuple(state.looks) if state is not None else ()
        rows: list[dict[str, Any]] = []
        for index, fraction in enumerate(schedule):
            accepted = next(
                (
                    look
                    for look in looks
                    if math.isclose(
                        look.information_fraction, fraction, rel_tol=0, abs_tol=1e-12
                    )
                ),
                None,
            )
            rows.append(
                {
                    "information_fraction": fraction,
                    "sample_size": (
                        sample_sizes[index] if index < len(sample_sizes) else None
                    ),
                    "alpha_spending": (
                        spending[index] if index < len(spending) else None
                    ),
                    "boundary": boundaries[index] if index < len(boundaries) else None,
                    "statistic": None if accepted is None else accepted.statistic,
                    "decision": (
                        "not_reviewed" if accepted is None else accepted.decision
                    ),
                    "cumulative_information": (
                        None if accepted is None else accepted.cumulative_information
                    ),
                    "stopping_time": None if state is None else state.stopping_time,
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "information_fraction",
                "sample_size",
                "alpha_spending",
                "boundary",
                "statistic",
                "decision",
                "cumulative_information",
                "stopping_time",
            ],
        )

    @property
    def stopping_state_table(self) -> pd.DataFrame:
        """Return one summary row describing the current stopping state."""
        plan, state = self._monitoring_components()
        result = self.result if isinstance(self.result, MonitoringResult) else None
        if state is None and plan is None:
            return pd.DataFrame(
                [
                    {
                        "status": "not_planned",
                        "stopping_time": None,
                        "sample_size": None,
                        "boundary_crossed": False,
                    }
                ]
            )
        stopping_time = None if state is None else state.stopping_time
        if stopping_time is not None:
            status = "stopped"
        elif state is not None and state.looks:
            status = "continuing"
        else:
            status = "planned"
        if result is not None and result.decision == "complete":
            status = "complete"
        look = None
        if state is not None and stopping_time is not None:
            look = next(
                (
                    item
                    for item in state.looks
                    if math.isclose(
                        item.information_fraction,
                        stopping_time,
                        rel_tol=0,
                        abs_tol=1e-12,
                    )
                ),
                None,
            )
        return pd.DataFrame(
            [
                {
                    "status": status,
                    "stopping_time": stopping_time,
                    "sample_size": None if look is None else look.sample_size,
                    "decision": None if look is None else look.decision,
                    "boundary_crossed": bool(
                        result.boundary_crossed
                        if result is not None
                        else (
                            look.decision
                            in {"stop", "stop_for_benefit", "stop_for_harm"}
                            if look is not None
                            else False
                        )
                    ),
                    "protocol_id": None if plan is None else plan.protocol_id,
                }
            ]
        )

    @property
    def posterior_table(self) -> pd.DataFrame:
        """Return posterior parameters and per-variant credible intervals."""
        source = self.posterior
        if source is None and isinstance(self.result, BayesianResult):
            source = self.result
        if source is None:
            return pd.DataFrame(
                columns=[
                    "variant",
                    "successes",
                    "trials",
                    "prior_alpha",
                    "prior_beta",
                    "posterior_alpha",
                    "posterior_beta",
                    "credible_lower",
                    "credible_upper",
                    "posterior_probability",
                ]
            )
        parameters = _report_result_value(source, "posterior_parameters", {}) or {}
        priors = (
            _report_result_value(
                source, "prior_parameters", _report_result_value(source, "priors", {})
            )
            or {}
        )
        successes = _report_result_value(source, "observed_successes", {}) or {}
        trials = _report_result_value(source, "observed_trials", {}) or {}
        intervals = (
            _report_result_value(
                source,
                "posterior_intervals",
                _report_result_value(source, "credible_intervals", {}),
            )
            or {}
        )
        probabilities = (
            _report_result_value(source, "posterior_probabilities", {}) or {}
        )
        rows = []
        for variant, posterior in parameters.items():
            prior = priors.get(variant, (None, None))
            interval = intervals.get(variant, (None, None))
            rows.append(
                {
                    "variant": variant,
                    "successes": successes.get(variant),
                    "trials": trials.get(variant),
                    "prior_alpha": prior[0] if len(prior) > 0 else None,
                    "prior_beta": prior[1] if len(prior) > 1 else None,
                    "posterior_alpha": posterior[0] if len(posterior) > 0 else None,
                    "posterior_beta": posterior[1] if len(posterior) > 1 else None,
                    "credible_lower": interval[0] if len(interval) > 0 else None,
                    "credible_upper": interval[1] if len(interval) > 1 else None,
                    "posterior_probability": probabilities.get(variant),
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "variant",
                "successes",
                "trials",
                "prior_alpha",
                "prior_beta",
                "posterior_alpha",
                "posterior_beta",
                "credible_lower",
                "credible_upper",
                "posterior_probability",
            ],
        )

    @property
    def posterior_contrasts_table(self) -> pd.DataFrame:
        """Return practical-threshold probabilities and intervals by contrast."""
        source = self.posterior
        if source is None and isinstance(self.result, BayesianResult):
            source = self.result
        if source is None:
            return pd.DataFrame(
                columns=[
                    "contrast",
                    "left",
                    "right",
                    "threshold",
                    "posterior_probability",
                    "credible_lower",
                    "credible_upper",
                ]
            )
        contrasts = tuple(_report_result_value(source, "contrasts", ()) or ())
        probabilities = _report_result_value(source, "contrast_probabilities", {}) or {}
        intervals = (
            _report_result_value(
                source,
                "contrast_intervals",
                _report_result_value(source, "contrast_credible_intervals", {}),
            )
            or {}
        )
        control = _report_result_value(source, "control")
        threshold = _report_result_value(source, "threshold")
        rows = []
        for pair in contrasts:
            left, right = pair
            label = left if right == control else f"{left} - {right}"
            probability = probabilities.get(pair)
            if probability is None:
                probability = _report_result_value(
                    source, "posterior_probabilities", {}
                ).get(label)
            interval = intervals.get(pair, (None, None))
            rows.append(
                {
                    "contrast": label,
                    "left": left,
                    "right": right,
                    "threshold": threshold,
                    "posterior_probability": probability,
                    "credible_lower": interval[0] if len(interval) > 0 else None,
                    "credible_upper": interval[1] if len(interval) > 1 else None,
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "contrast",
                "left",
                "right",
                "threshold",
                "posterior_probability",
                "credible_lower",
                "credible_upper",
            ],
        )

    @property
    def loss_table(self) -> pd.DataFrame:
        """Return posterior expected loss and the selected Bayesian option."""
        source = self.posterior
        if source is None and isinstance(self.result, BayesianResult):
            source = self.result
        if source is None:
            return pd.DataFrame(columns=["option", "expected_loss", "selected"])
        expected = (
            _report_result_value(
                source,
                "expected_losses",
                _report_result_value(source, "expected_loss", {}),
            )
            or {}
        )
        selected = _report_result_value(
            source, "decision", _report_result_value(source, "selected_decision")
        )
        losses = _report_result_value(source, "losses", {}) or {}
        return pd.DataFrame(
            [
                {
                    "option": option,
                    "expected_loss": value,
                    "declared_loss": losses.get(option),
                    "selected": option == selected,
                }
                for option, value in expected.items()
            ],
            columns=["option", "expected_loss", "declared_loss", "selected"],
        )

    @property
    def sensitivity_table(self) -> pd.DataFrame:
        """Return prior, threshold and loss sensitivity scenarios when available."""
        source = self.posterior
        if source is None and isinstance(self.result, BayesianResult):
            source = self.result
        value = _report_result_value(
            source, "sensitivity_table", _report_result_value(source, "sensitivity")
        )
        return (
            value.copy()
            if isinstance(value, pd.DataFrame)
            else _report_value_frame(value)
        )

    @property
    def guardrail_table(self) -> pd.DataFrame:
        """Return prespecified guardrails and their confirmatory evidence."""
        payload = self._combined_decision
        if payload["guardrails"]:
            return pd.DataFrame(payload["guardrails"])
        source = self.guardrails
        if source is not None:
            return _report_value_frame(source)
        metrics = self._protocol_value("guardrails", ()) or ()
        if isinstance(self.protocol, SequentialProtocol):
            metrics = self.protocol.guardrails
        return pd.DataFrame([_report_metric_dict(metric) for metric in metrics])

    @property
    def exploratory_table(self) -> pd.DataFrame:
        """Return exploratory metrics or segments without using them in decisions."""
        frame = self._combined_decision["exploratory_metrics"]
        if frame.empty:
            frame = _report_value_frame(self.exploratory_metrics)
        if not frame.empty:
            frame = frame.copy()
            if "scope" not in frame:
                frame["scope"] = "exploratory"
            if "exploratory" not in frame:
                frame["exploratory"] = True
        return frame

    @property
    def surface_table(self) -> pd.DataFrame:
        """Return response-surface classification, diagnostics and recommendations."""
        source = self.surface
        if source is None and isinstance(self.result, SurfaceResult):
            source = self.result
        if source is None:
            return pd.DataFrame()
        rows = [
            {"field": "stage", "value": source.stage},
            {"field": "classification", "value": source.classification},
            {"field": "stationary_in_region", "value": source.stationary_in_region},
            {"field": "extrapolation", "value": source.extrapolation},
            {"field": "quadratic_adequate", "value": source.quadratic_adequate},
            {"field": "warnings", "value": source.warnings},
            {"field": "recommendations", "value": source.recommendations},
        ]
        return pd.DataFrame(rows)

    @property
    def stage_history_table(self) -> pd.DataFrame:
        """Return staged runs with statuses and corrections preserved."""
        source = self.stage_history
        if source is None:
            return pd.DataFrame()
        if isinstance(source, StageHistory):
            return source.to_frame()
        if isinstance(source, pd.DataFrame):
            return source.copy()
        if hasattr(source, "to_frame"):
            return source.to_frame()
        return _report_value_frame(source)

    @property
    def _combined_decision(self) -> dict[str, Any]:
        """Evaluate the report's selected option without mutating any result."""
        supplied = dict(self.outputs or {})
        return combine_sequential_outputs(
            self.protocol,
            fixed_horizon=supplied.get(
                "fixed", self.fixed_horizon or self.fixed_horizon_reference
            ),
            precision=supplied.get("precision", self.precision),
            monitoring=supplied.get("monitoring", self.monitoring),
            bayesian=supplied.get("bayesian", self.bayesian or self.posterior),
            selected_result=self.selected_result,
            guardrails=self.guardrails,
            exploratory_metrics=self.exploratory_metrics,
            data_quality=self.data_quality,
            decision=self.decision,
        )

    @property
    def decision_table(self) -> pd.DataFrame:
        """Return the primary/guardrail classification and scope metadata."""
        payload = self._combined_decision
        source = self.result
        selected = payload.get("selected_option")
        if selected is None:
            selected = _report_result_value(
                source, "selected_decision", _report_result_value(source, "decision")
            )
        return pd.DataFrame(
            [
                {
                    "classification": payload["classification"],
                    "declared_decision": payload["declared_decision"],
                    "selected_option": selected,
                    "analysis_option": payload["analysis_option"],
                    "confirmatory": payload["confirmatory"],
                    "error_controlled": payload["error_controlled"],
                    "rationale": payload["rationale"],
                    "blockers": payload["blockers"],
                    "follow_up": payload["follow_up"],
                }
            ]
        )

    @property
    def limitations_table(self) -> pd.DataFrame:
        """Return limitations, warnings and exploratory-scope reasons."""
        values: list[str] = []
        if isinstance(self.limitations, str):
            values.append(self.limitations)
        else:
            values.extend(str(value) for value in self.limitations)
        for source in (self.result, self.monitoring, self.posterior):
            warnings = _report_result_value(source, "warnings", ()) or ()
            values.extend(str(value) for value in warnings)
            reasons = _report_result_value(source, "exploratory_reasons", ()) or ()
            values.extend(str(value) for value in reasons)
        if (
            isinstance(self.protocol, SequentialProtocol)
            and self.protocol.calibration_result is not None
        ):
            calibration = self.protocol.calibration_result
            if (
                isinstance(calibration, Mapping)
                and calibration.get("calibrated") is False
            ):
                values.append(
                    "The declared stopping calibration is not valid for a confirmatory error claim."
                )
        payload = self._combined_decision
        values.extend(str(value) for value in payload.get("blockers", ()))
        if not payload.get("confirmatory", True):
            values.append(
                "The selected analysis is exploratory and cannot change the confirmatory decision."
            )
        values = list(dict.fromkeys(value for value in values if value.strip()))
        if not values:
            values = ["No additional limitations were supplied."]
        return pd.DataFrame({"limitation": values})

    @property
    def resolved_next_action(self) -> str:
        """Return the supplied or conservative next action for this report."""
        if self.next_action is not None and self.next_action.strip():
            return self.next_action.strip()
        source = self.result
        proposed = _report_result_value(source, "next_action")
        if isinstance(proposed, str) and proposed.strip():
            return proposed.strip()
        payload = self._combined_decision
        follow_up = payload.get("follow_up")
        if isinstance(follow_up, str) and follow_up.strip():
            return follow_up.strip()
        classification = str(
            payload.get("classification", self.decision_table.iloc[0]["classification"])
        )
        if classification == "adopt":
            return "Record a replication, temporal reversal, or long-term holdout and monitor the declared metric windows."
        if classification == "reject":
            return "Review the primary and guardrail evidence before changing the intervention or protocol."
        if classification == "review-data":
            return "Review assignment, exposure, missingness, and metric windows before making a confirmatory decision."
        return "Collect the next scheduled information or additional data needed to resolve the uncertainty."

    @property
    def next_action_table(self) -> pd.DataFrame:
        """Return the actionable follow-up separately from the decision."""
        return pd.DataFrame([{"next_action": self.resolved_next_action}])

    @property
    def tables(self) -> dict[str, pd.DataFrame]:
        """Return all report tables as independent DataFrame copies."""
        return {
            "protocol": self.protocol_table,
            "data_quality": self.data_quality_table,
            "estimates": self.estimates_table,
            "fixed_horizon_reference": self.fixed_horizon_reference_table,
            "stopping": self.stopping_table,
            "stopping_state": self.stopping_state_table,
            "posterior": self.posterior_table,
            "posterior_contrasts": self.posterior_contrasts_table,
            "loss": self.loss_table,
            "sensitivity": self.sensitivity_table,
            "guardrails": self.guardrail_table,
            "exploratory_metrics": self.exploratory_table,
            "stage_history": self.stage_history_table,
            "surface": self.surface_table,
            "decision": self.decision_table,
            "limitations": self.limitations_table,
            "next_action": self.next_action_table,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return protocol, scope, tables and action as JSON-compatible values."""
        protocol = (
            self.protocol.to_dict()
            if hasattr(self.protocol, "to_dict")
            else dict(self.protocol)
        )
        return {
            "title": self.title,
            "protocol": _report_json(protocol),
            "analysis_option": self.analysis_option,
            "decision": _records(self.decision_table),
            "limitations": _records(self.limitations_table),
            "next_action": self.resolved_next_action,
            "tables": {name: _records(table) for name, table in self.tables.items()},
        }

    as_dict = to_dict

    def to_markdown(self, path: str | Path | None = None) -> str:
        """Render protocol, quality, estimates, decisions and actions as Markdown."""
        headings = (
            ("Protocol and estimand", "protocol"),
            ("Data quality", "data_quality"),
            ("Estimates", "estimates"),
            ("Fixed-horizon reference", "fixed_horizon_reference"),
            ("Stopping state", "stopping"),
            ("Stopping summary", "stopping_state"),
            ("Posterior probabilities", "posterior"),
            ("Posterior contrasts", "posterior_contrasts"),
            ("Expected loss", "loss"),
            ("Sensitivity", "sensitivity"),
            ("Guardrails", "guardrails"),
            ("Exploratory metrics", "exploratory_metrics"),
            ("Stage history", "stage_history"),
            ("Response-surface diagnostics", "surface"),
            ("Decision", "decision"),
            ("Limitations", "limitations"),
            ("Next action", "next_action"),
        )
        lines = [
            f"# {self.title}",
            "",
            f"**Analysis option:** `{self.analysis_option}`",
            "",
        ]
        for heading, name in headings:
            lines.extend(
                [f"## {heading}", _report_table_markdown(self.tables[name]), ""]
            )
        text = "\n".join(lines).rstrip() + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_html(self, path: str | Path | None = None) -> str:
        """Render a self-contained HTML report without optional dependencies."""
        headings = (
            ("Protocol and estimand", "protocol"),
            ("Data quality", "data_quality"),
            ("Estimates", "estimates"),
            ("Fixed-horizon reference", "fixed_horizon_reference"),
            ("Stopping state", "stopping"),
            ("Stopping summary", "stopping_state"),
            ("Posterior probabilities", "posterior"),
            ("Posterior contrasts", "posterior_contrasts"),
            ("Expected loss", "loss"),
            ("Sensitivity", "sensitivity"),
            ("Guardrails", "guardrails"),
            ("Exploratory metrics", "exploratory_metrics"),
            ("Stage history", "stage_history"),
            ("Response-surface diagnostics", "surface"),
            ("Decision", "decision"),
            ("Limitations", "limitations"),
            ("Next action", "next_action"),
        )
        sections = [
            "<!doctype html><html><head><meta charset='utf-8'>",
            f"<title>{_html.escape(self.title)}</title>",
            "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}.report-table{border-collapse:collapse;margin:1rem 0;max-width:100%;overflow:auto}.report-table td,.report-table th{border:1px solid #ccc;padding:.3rem .5rem;text-align:left}section{overflow-x:auto}</style>",
            "</head><body>",
            f"<h1>{_html.escape(self.title)}</h1>",
            f"<p><strong>Analysis option:</strong> <code>{_html.escape(self.analysis_option)}</code></p>",
        ]
        for heading, name in headings:
            sections.append(
                f"<section id='{_html.escape(name)}'><h2>{_html.escape(heading)}</h2>{_report_table_html(self.tables[name])}</section>"
            )
        sections.append("</body></html>")
        text = "\n".join(sections)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    markdown = to_markdown
    html = to_html


def build_sequential_report(
    protocol: SequentialProtocol | Mapping[str, Any],
    *,
    data_quality: Any = None,
    fixed_horizon_reference: Any = None,
    selected_result: Any = None,
    result: Any = None,
    decision: Any = None,
    limitations: Sequence[str] = (),
    next_action: str | None = None,
    title: str = "Sequential experiment report",
    **kwargs: Any,
) -> SequentialReport:
    """Freeze existing sequential results into a :class:`SequentialReport`."""
    if selected_result is not None and result is not None:
        raise TypeError("provide selected_result or result, not both")
    return SequentialReport(
        protocol=protocol,
        data_quality=data_quality,
        fixed_horizon_reference=fixed_horizon_reference,
        selected_result=selected_result if selected_result is not None else result,
        decision=decision,
        limitations=limitations,
        next_action=next_action,
        title=title,
        **kwargs,
    )


create_sequential_report = build_sequential_report


# Backward-compatible aliases for callers that use the design-document names.
analyze_response_surface = analyze_stage
surface_analysis = analyze_stage


append_stage_correction = correct_stage_run
MonitoringStateRecord = MonitoringState
StageRunRecord = StageRun
StageCorrectionRecord = StageCorrection


__all__ = [
    "ExploratoryStatus",
    "SequentialProtocol",
    "PostTreatmentCovariateError",
    "RatioMetricSpec",
    "RatioMetric",
    "RatioAggregation",
    "RatioMetricResult",
    "RatioAnalysis",
    "PanelIssue",
    "AssignmentPanelValidation",
    "PanelValidation",
    "aggregate_ratio_metric",
    "aggregate_ratio_metric_data",
    "analyze_ratio_metric",
    "ratio_metric_analysis",
    "analyze_ratio",
    "validate_assignment_panel",
    "validate_assignment_unit_panel",
    "validate_panel",
    "PrecisionResult",
    "PrecisionAdjustmentResult",
    "precision_adjust",
    "cuped_adjust",
    "analyze_precision",
    "validate_review_schedule",
    "lan_de_mets_alpha_spending",
    "lan_de_mets_spending",
    "obrien_fleming_boundaries",
    "MonitoringPlan",
    "plan_monitoring",
    "MonitoringLook",
    "MonitoringState",
    "MonitoringStateRecord",
    "MonitoringResult",
    "update_monitoring",
    "AAMonitoringResult",
    "AAMonitoringSimulation",
    "AASimulationResult",
    "simulate_aa_monitoring",
    "simulate_aa_false_positive_rates",
    "aa_monitoring_simulation",
    "aa_false_positive_rates",
    "compare_fixed_closeout_to_naive_peeking",
    "compare_fixed_closeout_naive_peeking",
    "fixed_closeout_vs_naive_peeking",
    "independent_boundary_reference",
    "reference_monitoring_boundaries",
    "independent_obrien_fleming_boundaries",
    "MonitoringBoundaryReference",
    "check_monitoring_boundaries",
    "compare_monitoring_boundaries",
    "verify_monitoring_boundaries",
    "StageRun",
    "StageRunRecord",
    "StageCorrection",
    "StageCorrectionRecord",
    "StageContinuation",
    "StageProposal",
    "StageHistory",
    "SurfaceResult",
    "ConfirmationResult",
    "confirm_candidate",
    "analyze_stage",
    "analyze_response_surface",
    "surface_analysis",
    "open_stage_history",
    "record_stage_run",
    "propose_next_stage",
    "correct_stage_run",
    "correct_stage_value",
    "append_stage_correction",
    "BayesianResult",
    "bayesian_decision",
    "combine_sequential_outputs",
    "evaluate_sequential_decision",
    "decide_sequential",
    "SequentialReport",
    "build_sequential_report",
    "create_sequential_report",
]
