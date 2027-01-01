"""Staggered-adoption difference-in-differences for panel experiments.

This module starts with permanent treatment and panel data. It reports group-time
ATT estimates rather than hiding them inside one two-way fixed-effects coefficient,
so the comparison units, cohort composition and periods without valid controls stay
visible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from doe4all._validate import check_open_unit, require_columns


@dataclass(frozen=True)
class PanelAudit:
    """Validation result for one-row-per-unit-period panel data."""

    data: pd.DataFrame
    periods: tuple[Any, ...]
    first_adoption: pd.DataFrame
    issues: tuple[str, ...] = ()
    missing_periods: pd.DataFrame = field(default_factory=pd.DataFrame)
    duplicate_rows: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def valid(self) -> bool:
        return not self.issues

    @property
    def blockers(self) -> tuple[str, ...]:
        return self.issues

    def summary(self) -> str:
        if not self.issues:
            return f"Panel audit passed: {len(self.data)} rows and {self.data.iloc[:, 0].nunique()} units."
        return "\n".join(self.issues)

    def __str__(self) -> str:
        return self.summary()


@dataclass(frozen=True)
class StaggeredDIDResult:
    """Group-time and event-time effects from a staggered-adoption panel."""

    att_gt: pd.DataFrame
    event_study: pd.DataFrame
    cohort_effects: pd.DataFrame
    audit: PanelAudit
    comparison: str
    unit: str
    time: str
    outcome: str
    cluster: str
    alpha: float
    warnings: tuple[str, ...] = ()

    @property
    def estimates(self) -> pd.DataFrame:
        """Alias for the group-time table."""
        return self.att_gt

    @property
    def valid(self) -> bool:
        return not self.att_gt.empty and self.att_gt["estimate"].notna().any()

    def summary(self) -> str:
        estimated = (
            int(self.att_gt["estimate"].notna().sum()) if not self.att_gt.empty else 0
        )
        text = f"Staggered DiD: {estimated} group-time effects estimated using {self.comparison} controls."
        if self.warnings:
            text += "\n" + "\n".join(f"- {warning}" for warning in self.warnings)
        return text

    def __str__(self) -> str:
        return self.summary()


DIDResult = StaggeredDIDResult


def _period_index(values: pd.Series) -> tuple[pd.Series, tuple[Any, ...]]:
    unique = list(pd.unique(values.dropna()))
    try:
        ordered = tuple(sorted(unique))
    except TypeError:
        ordered = tuple(unique)
    mapping = {value: index for index, value in enumerate(ordered)}
    return values.map(mapping), ordered


def _first_adoption(
    frame: pd.DataFrame,
    unit: str,
    time: str,
    treatment: str,
    adoption: str | None,
    time_index: pd.Series,
) -> tuple[pd.DataFrame, list[str]]:
    issues: list[str] = []
    rows = []
    for unit_value, group in frame.groupby(unit, sort=False, dropna=False):
        group = group.sort_values("_time_index")
        treated = group[treatment].astype(bool).to_numpy()
        if adoption is not None:
            adoption_values = group[adoption].dropna().unique()
            if len(adoption_values) > 1:
                issues.append(f"unit {unit_value!r} has multiple adoption dates")
            first = adoption_values[0] if len(adoption_values) else pd.NA
            if pd.notna(first):
                matching = group.loc[group[time].eq(first), "_time_index"]
                first_index = int(matching.iloc[0]) if len(matching) else np.nan
            else:
                first_index = np.nan
        else:
            indices = group.loc[group[treatment].astype(bool), "_time_index"]
            first_index = float(indices.min()) if len(indices) else np.nan
        if treated.any() and not np.all(np.diff(treated.astype(int)) >= 0):
            issues.append(
                f"unit {unit_value!r} switches treatment off; reversible treatment is outside this first delivery"
            )
        rows.append(
            {
                unit: unit_value,
                "first_adoption": first_index,
                "ever_treated": bool(np.isfinite(first_index)),
            }
        )
    return pd.DataFrame(rows), issues


def validate_panel(
    data: pd.DataFrame,
    *,
    unit: str,
    time: str,
    outcome: str,
    treatment: str = "treated",
    adoption: str | None = None,
    anticipation_periods: int = 0,
) -> PanelAudit:
    """Validate unit-period uniqueness, periods, adoption and permanent treatment.

    ``adoption`` may name a first-adoption-period column. Otherwise it is derived
    from a time-varying binary ``treatment`` column. A constant treatment column
    without an adoption column cannot identify staggered cohorts and is rejected.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    required = [unit, time, outcome]
    if treatment not in data and adoption is None:
        required.append(treatment)
    if adoption is not None:
        required.append(adoption)
    require_columns(data, required)
    frame = data.copy()
    if treatment not in frame:
        frame[treatment] = frame[time].ge(frame[adoption])
    if frame[[unit, time]].isna().any().any():
        raise ValueError("unit and time identifiers cannot be missing")
    frame["_time_index"], periods = _period_index(frame[time])
    duplicates = frame.loc[frame.duplicated([unit, time], keep=False)].copy()
    issues: list[str] = []
    if not duplicates.empty:
        issues.append("there must be one row per unit and period")
    missing_rows = []
    expected = set(range(len(periods)))
    for unit_value, group in frame.groupby(unit, sort=False):
        observed = set(group["_time_index"].dropna().astype(int))
        for missing in sorted(expected - observed):
            missing_rows.append({unit: unit_value, time: periods[missing]})
    missing_periods = pd.DataFrame(missing_rows)
    if not missing_periods.empty:
        issues.append("some units have missing periods")
    if (frame[outcome].isna()).any():
        issues.append("outcomes are missing for some unit-period rows")
    first, treatment_issues = _first_adoption(
        frame, unit, time, treatment, adoption, frame["_time_index"]
    )
    issues.extend(treatment_issues)
    if (
        adoption is None
        and frame.groupby(unit, observed=True)[treatment].nunique().max() <= 1
        and frame[treatment].astype(bool).any()
    ):
        issues.append(
            "constant treatment requires an adoption column for staggered cohorts"
        )
    if anticipation_periods < 0:
        raise ValueError("anticipation_periods must be non-negative")
    if anticipation_periods:
        issues.append(
            f"exclude the {anticipation_periods} period(s) before adoption from anticipation-sensitive comparisons"
        )
    return PanelAudit(
        frame, periods, first, tuple(dict.fromkeys(issues)), missing_periods, duplicates
    )


def _cluster_difference(
    treated: pd.Series,
    control: pd.Series,
    alpha: float,
    cluster_t: pd.Series,
    cluster_c: pd.Series,
) -> tuple[float, float, float, float, int, int]:
    t = (
        pd.DataFrame(
            {"value": treated.to_numpy(float), "cluster": cluster_t.to_numpy()}
        )
        .groupby("cluster", observed=True)["value"]
        .mean()
    )
    c = (
        pd.DataFrame(
            {"value": control.to_numpy(float), "cluster": cluster_c.to_numpy()}
        )
        .groupby("cluster", observed=True)["value"]
        .mean()
    )
    estimate = float(t.mean() - c.mean())
    if len(t) < 2 or len(c) < 2:
        return estimate, np.nan, np.nan, np.nan, len(t), len(c)
    se = math.sqrt(float(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))
    df_num = (t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)) ** 2
    df_den = (t.var(ddof=1) ** 2 / (len(t) ** 2 * (len(t) - 1))) + (
        c.var(ddof=1) ** 2 / (len(c) ** 2 * (len(c) - 1))
    )
    df = df_num / df_den if df_den else np.inf
    critical = float(stats.t.ppf(1 - alpha / 2, df))
    return (
        estimate,
        se,
        estimate - critical * se,
        estimate + critical * se,
        len(t),
        len(c),
    )


def staggered_did(
    data: pd.DataFrame,
    *,
    unit: str,
    time: str,
    outcome: str,
    treatment: str = "treated",
    adoption: str | None = None,
    cluster: str | None = None,
    comparison: str = "not_yet_treated",
    anticipation_periods: int = 0,
    alpha: float = 0.05,
    min_clusters: int = 5,
) -> StaggeredDIDResult:
    """Estimate group-time ATT for permanent staggered adoption.

    ``comparison`` is ``"never_treated"`` or ``"not_yet_treated"``. Each effect
    compares changes from the last valid pre-adoption period to period ``t``.
    Periods with no valid control group remain in ``att_gt`` with a reason and a
    missing estimate rather than being silently dropped.
    """
    if comparison not in {"never_treated", "not_yet_treated"}:
        raise ValueError("comparison must be 'never_treated' or 'not_yet_treated'")
    check_open_unit("alpha", alpha)
    audit = validate_panel(
        data,
        unit=unit,
        time=time,
        outcome=outcome,
        treatment=treatment,
        adoption=adoption,
        anticipation_periods=anticipation_periods,
    )
    frame = audit.data.drop(columns=["first_adoption"], errors="ignore").copy()
    frame = frame.merge(
        audit.first_adoption[[unit, "first_adoption", "ever_treated"]],
        on=unit,
        how="left",
    )
    cluster = cluster or unit
    if cluster not in frame:
        raise KeyError(cluster)
    if audit.issues and any(
        "one row per" in issue or "switches treatment off" in issue
        for issue in audit.issues
    ):
        warnings = list(audit.issues)
    else:
        warnings = [
            issue for issue in audit.issues if not issue.startswith("exclude the")
        ]
    periods = audit.periods
    rows: list[dict[str, Any]] = []
    for cohort in sorted(
        frame.loc[frame["ever_treated"], "first_adoption"].dropna().unique()
    ):
        cohort_units = frame.loc[
            frame["first_adoption"].eq(cohort), unit
        ].drop_duplicates()
        pre_candidates = [
            index
            for index in range(int(cohort) - 1, -1, -1)
            if index >= anticipation_periods
        ]
        if not pre_candidates:
            for period_index in range(int(cohort), len(periods)):
                rows.append(
                    {
                        "cohort": periods[int(cohort)],
                        "period": periods[period_index],
                        "event_time": period_index - int(cohort),
                        "estimate": np.nan,
                        "lower": np.nan,
                        "upper": np.nan,
                        "se": np.nan,
                        "n_treated": len(cohort_units),
                        "n_control": 0,
                        "n_treated_clusters": 0,
                        "n_control_clusters": 0,
                        "comparison": comparison,
                        "reason": "no_pre_period",
                    }
                )
            continue
        baseline_index = pre_candidates[0]
        for period_index in range(int(cohort), len(periods)):
            treated_now = frame.loc[
                frame[unit].isin(cohort_units) & frame["_time_index"].eq(period_index)
            ]
            treated_base = frame.loc[
                frame[unit].isin(cohort_units) & frame["_time_index"].eq(baseline_index)
            ]
            if comparison == "never_treated":
                control_units = frame.loc[
                    ~frame["ever_treated"], unit
                ].drop_duplicates()
            else:
                control_units = frame.loc[
                    frame["first_adoption"].isna()
                    | frame["first_adoption"].gt(period_index),
                    unit,
                ].drop_duplicates()
            control_now = frame.loc[
                frame[unit].isin(control_units) & frame["_time_index"].eq(period_index)
            ]
            control_base = frame.loc[
                frame[unit].isin(control_units)
                & frame["_time_index"].eq(baseline_index)
            ]
            common_t = set(treated_now[unit]) & set(treated_base[unit])
            common_c = set(control_now[unit]) & set(control_base[unit])
            treated_delta = (
                treated_now[treated_now[unit].isin(common_t)].set_index(unit)[outcome]
                - treated_base[treated_base[unit].isin(common_t)].set_index(unit)[
                    outcome
                ]
            )
            control_delta = (
                control_now[control_now[unit].isin(common_c)].set_index(unit)[outcome]
                - control_base[control_base[unit].isin(common_c)].set_index(unit)[
                    outcome
                ]
            )
            treated_selected = (
                treated_now[treated_now[unit].isin(common_t)]
                .set_index(unit)
                .loc[treated_delta.index]
            )
            treated_cluster = (
                pd.Series(treated_selected.index, index=treated_selected.index)
                if cluster == unit
                else treated_selected[cluster]
            )
            control_selected = (
                control_now[control_now[unit].isin(common_c)]
                .set_index(unit)
                .loc[control_delta.index]
            )
            control_cluster = (
                pd.Series(control_selected.index, index=control_selected.index)
                if cluster == unit
                else control_selected[cluster]
            )
            reason = ""
            if not len(treated_delta) or not len(control_delta):
                reason = (
                    "no_valid_control"
                    if not len(control_delta)
                    else "missing_treated_period"
                )
                estimate = lower = upper = se = np.nan
                ntc = ncc = 0
            else:
                estimate, se, lower, upper, ntc, ncc = _cluster_difference(
                    treated_delta,
                    control_delta,
                    alpha,
                    treated_cluster,
                    control_cluster,
                )
                if ntc < min_clusters or ncc < min_clusters:
                    warnings.append(
                        f"cohort {periods[int(cohort)]!r}, period {periods[period_index]!r} has few assignment clusters ({ntc} treated, {ncc} control)"
                    )
            rows.append(
                {
                    "cohort": periods[int(cohort)],
                    "period": periods[period_index],
                    "event_time": period_index - int(cohort),
                    "estimate": estimate,
                    "lower": lower,
                    "upper": upper,
                    "se": se,
                    "n_treated": len(common_t),
                    "n_control": len(common_c),
                    "n_treated_clusters": ntc,
                    "n_control_clusters": ncc,
                    "comparison": comparison,
                    "reason": reason,
                }
            )
    att_gt = pd.DataFrame(rows)
    event_rows = []
    if not att_gt.empty:
        for event_time, group in att_gt.dropna(subset=["estimate"]).groupby(
            "event_time", sort=True
        ):
            weights = group["n_treated"].to_numpy(float)
            estimates = group["estimate"].to_numpy(float)
            estimate = (
                float(np.average(estimates, weights=weights))
                if weights.sum()
                else np.nan
            )
            event_rows.append(
                {
                    "event_time": event_time,
                    "estimate": estimate,
                    "n_cohorts": len(group),
                    "n_units": int(group["n_treated"].sum()),
                    "weight": float(weights.sum()),
                    "composition": "; ".join(sorted(group["comparison"].unique())),
                }
            )
    event_study = pd.DataFrame(event_rows)
    cohort_effects = (
        att_gt.groupby("cohort", observed=True, dropna=False)
        .agg(
            estimate=("estimate", "mean"),
            n_periods=("estimate", "count"),
            n_units=("n_treated", "max"),
        )
        .reset_index()
        if not att_gt.empty
        else pd.DataFrame()
    )
    return StaggeredDIDResult(
        att_gt,
        event_study,
        cohort_effects,
        audit,
        comparison,
        unit,
        time,
        outcome,
        cluster,
        alpha,
        tuple(dict.fromkeys(warnings)),
    )


analyze_staggered_did = staggered_did
did_staggered = staggered_did


def placebo_test(
    data: pd.DataFrame,
    *,
    placebo_periods: Sequence[Any],
    unit: str,
    time: str,
    outcome: str,
    treatment: str = "treated",
    adoption: str | None = None,
    cluster: str | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run placebo adoption dates on pre-treatment periods."""
    require_columns(data, [unit, time, outcome, treatment])
    rows = []
    original = data.copy()
    for placebo in placebo_periods:
        fake = original.copy()
        treated_units = fake.loc[fake[treatment].astype(bool), unit].drop_duplicates()
        fake[treatment] = fake[unit].isin(treated_units) & fake[time].ge(placebo)
        result = staggered_did(
            fake,
            unit=unit,
            time=time,
            outcome=outcome,
            treatment=treatment,
            cluster=cluster,
            comparison="not_yet_treated",
            alpha=alpha,
        )
        estimate = (
            result.event_study.loc[result.event_study["event_time"].eq(0), "estimate"]
            if "event_time" in result.event_study
            else pd.Series(dtype=float)
        )
        rows.append(
            {
                "placebo_period": placebo,
                "estimate": float(estimate.iloc[0]) if len(estimate) else np.nan,
                "valid": bool(len(estimate)),
                "warnings": "; ".join(result.warnings),
            }
        )
    return pd.DataFrame(rows)


def plot_staggered_did(result: StaggeredDIDResult, ax: Any = None) -> Any:
    """Plot event-time effects and mark the adoption period."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "plotting requires matplotlib; install doe4all[plots]"
        ) from exc
    if not isinstance(result, StaggeredDIDResult):
        raise TypeError("result must be a StaggeredDIDResult")
    if ax is None:
        ax = plt.subplots()[1]
    table = result.event_study
    ax.axvline(0, color="gray", linestyle="--")
    if not table.empty:
        ax.plot(table["event_time"], table["estimate"], marker="o")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Periods since adoption")
    ax.set_ylabel("ATT")
    ax.set_title("Staggered-adoption event study")
    return ax


plot_event_study = plot_staggered_did
validate_did_panel = validate_panel

__all__ = [
    "PanelAudit",
    "StaggeredDIDResult",
    "DIDResult",
    "validate_panel",
    "validate_did_panel",
    "staggered_did",
    "analyze_staggered_did",
    "did_staggered",
    "placebo_test",
    "plot_staggered_did",
    "plot_event_study",
]
