"""Planned comparisons and practical-effect summaries for experiments."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from doe4all import _linmodel
from doe4all._formula import ModelSpec
from doe4all._validate import check_dataframe, check_open_unit, require_columns
from doe4all.analysis import (
    FitResult,
    anova,
    effect_sizes,
)
from doe4all.analysis import fit as _fit
from doe4all.analysis import predict as _predict
from doe4all.ancova import adjusted_means, ancova
from doe4all.mixed import MixedResult, mixed_model
from doe4all.posthoc import adjust_pvalues

_EMPTY_RANDOMIZATION = [
    "factor",
    "randomized_by",
    "n_units",
    "units_with_multiple_levels",
    "max_observations_per_unit",
    "constant_within_unit",
]


def press(fit_result: FitResult) -> pd.DataFrame:
    """Return PRESS residuals and influence diagnostics for a fitted model."""
    if not isinstance(fit_result, FitResult):
        raise TypeError("fit_result must be a FitResult")
    residual = np.asarray(fit_result.residuals, dtype=float)
    leverage = np.asarray(fit_result.leverage, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        press_residual = residual / (1.0 - leverage)
    response = fit_result.data[fit_result.response].to_numpy(float)
    return pd.DataFrame(
        {
            "observed": response,
            "fitted": fit_result.fitted,
            "residual": residual,
            "leverage": leverage,
            "press_residual": press_residual,
            "squared_press_residual": press_residual**2,
        },
        index=(
            fit_result.row_index
            if fit_result.row_index is not None
            else fit_result.data.index
        ),
    )


def cross_validate_by_unit(
    data: pd.DataFrame, response: str, formula: str, unit: str
) -> pd.DataFrame:
    """Leave one independent unit out at a time and score its predictions."""
    check_dataframe("data", data)
    require_columns(data, [response, unit])
    df = data.dropna(subset=[response, unit]).reset_index(drop=False)
    units = list(df[unit].drop_duplicates())
    if len(units) < 2:
        raise ValueError("cross-validation needs at least two independent units")
    rows = []
    for value in units:
        test = df[df[unit] == value]
        train = df[df[unit] != value]
        try:
            fitted = _fit(train, response, formula)
            predicted = _predict(fitted, test)
        except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"could not validate unit {value!r}: {exc}") from exc
        for original, observed, estimate in zip(
            test["index"], test[response], predicted
        ):
            error = float(observed - estimate)
            rows.append(
                {
                    "unit": value,
                    "row": original,
                    "observed": float(observed),
                    "predicted": float(estimate),
                    "error": error,
                    "squared_error": error**2,
                }
            )
    return pd.DataFrame(rows)


def contrast_table(
    data: pd.DataFrame,
    response: str,
    factor: str,
    contrasts: Mapping[str, Mapping[Any, float]],
    covariates: Sequence[str] = (),
    alpha: float = 0.05,
    adjustment: str = "bonferroni",
) -> pd.DataFrame:
    """Estimate user-supplied linear contrasts between factor levels."""
    check_dataframe("data", data)
    check_open_unit("alpha", alpha)
    if adjustment not in {"none", "bonferroni", "holm"}:
        raise ValueError("adjustment must be none, bonferroni or holm")
    covariates = list(covariates)
    require_columns(data, [response, factor, *covariates])
    df = data[[response, factor, *covariates]].dropna().reset_index(drop=True)
    for name in covariates:
        if not pd.api.types.is_numeric_dtype(df[name]):
            raise ValueError(f"covariate {name!r} must be numeric")
    formula = " + ".join([factor, *covariates])
    spec, coef, covariance, df_resid, _ = _fit_comparison_model(
        df, response, formula, categorical={factor}
    )
    levels = list(df[factor].drop_duplicates())
    grid = pd.DataFrame({factor: levels})
    for name in covariates:
        grid[name] = float(df[name].mean())
    X = spec.matrix(grid)[0].to_numpy(float)
    rows = []
    for label, weights in contrasts.items():
        if not weights or abs(sum(weights.values())) > 1e-10:
            raise ValueError(f"contrast {label!r} weights must sum to zero")
        unknown = set(weights) - set(levels)
        if unknown:
            raise KeyError(sorted(unknown, key=str)[0])
        vector = np.zeros(X.shape[1], dtype=float)
        for level, weight in weights.items():
            vector += float(weight) * X[levels.index(level)]
        estimate = float(vector @ coef)
        se = float(np.sqrt(max(vector @ covariance @ vector, 0.0)))
        statistic = (
            estimate / se
            if se
            else (0.0 if estimate == 0 else np.sign(estimate) * np.inf)
        )
        p_value = (
            float(2 * stats.t.sf(abs(statistic), df_resid))
            if se
            else (1.0 if estimate == 0 else 0.0)
        )
        rows.append(
            {
                "contrast": label,
                "estimate": estimate,
                "std_error": se,
                "df": df_resid,
                "t": statistic,
                "p_value": p_value,
            }
        )
    out = pd.DataFrame(rows)
    p = out["p_value"].to_numpy(float)
    out["p_adjusted"] = p if adjustment == "none" else adjust_pvalues(p, adjustment)
    critical = float(
        stats.t.ppf(
            1 - (alpha if adjustment == "none" else alpha / len(out)) / 2, df_resid
        )
    )
    half = critical * out["std_error"]
    out["lower"], out["upper"] = out["estimate"] - half, out["estimate"] + half
    out["interval_method"] = "none" if adjustment == "none" else "bonferroni"
    return out


@dataclass(frozen=True, eq=False)
class AnalysisResult:
    """Results from :func:`analyze_experiment`.

    ``anova`` describes model terms, ``effects`` adds effect-size summaries,
    and ``comparisons`` contains model-based simple effects with simultaneous
    intervals. ``warnings`` records design limitations that the calculations
    cannot resolve, such as a factor varying within its declared randomization
    unit.
    """

    anova: pd.DataFrame
    effects: pd.DataFrame
    comparisons: pd.DataFrame
    randomization: pd.DataFrame
    warnings: tuple[str, ...]
    estimability: Mapping[str, Any] = field(default_factory=dict)
    assumptions: pd.DataFrame = field(default_factory=pd.DataFrame)
    diagnostics: pd.DataFrame = field(default_factory=pd.DataFrame)
    lack_of_fit: pd.DataFrame | None = None
    trends: pd.DataFrame = field(default_factory=pd.DataFrame)
    adjusted_means: pd.DataFrame = field(default_factory=pd.DataFrame)
    mixed: MixedResult | None = None

    def summary(self) -> str:
        """Return a compact report with the main analysis tables."""
        sections = [
            "ANOVA",
            self.anova.to_string(),
            "Effects",
            self.effects.to_string(),
        ]
        sections += ["Comparisons", self.comparisons.to_string()]
        if self.warnings:
            sections += ["Warnings", "\n".join(f"- {x}" for x in self.warnings)]
        return "\n\n".join(sections)

    def __str__(self) -> str:
        return self.summary()


def _as_factors(factors: Sequence[str]) -> list[str]:
    names = list(factors)
    if not names or len(set(names)) != len(names):
        raise ValueError("factors must contain at least one unique name")
    return names


def _thresholds(
    factors: Sequence[str], practical_difference: float | Mapping[str, float] | None
) -> dict[str, float | None]:
    if practical_difference is None:
        return {factor: None for factor in factors}
    if isinstance(practical_difference, Mapping):
        unknown = set(practical_difference) - set(factors)
        if unknown:
            raise KeyError(sorted(unknown)[0])
        values = {factor: practical_difference.get(factor) for factor in factors}
    else:
        values = {factor: practical_difference for factor in factors}
    for factor, value in values.items():
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(
                f"practical_difference for {factor!r} must be finite and positive"
            )
    return values


def _factor_kinds(
    factors: Sequence[str], factor_types: Mapping[str, str] | None
) -> dict[str, str]:
    values = {} if factor_types is None else dict(factor_types)
    unknown = set(values) - set(factors)
    if unknown:
        raise KeyError(sorted(unknown)[0])
    out = {factor: values.get(factor, "categorical") for factor in factors}
    if any(kind not in {"categorical", "continuous"} for kind in out.values()):
        raise ValueError("factor types must be categorical or continuous")
    return out


def _comparison_formula(
    factor: str,
    by: Sequence[str],
    covariates: Sequence[str] = (),
    block: str | None = None,
    whole_plot: str | None = None,
) -> str:
    interaction = " * ".join([factor, *by])
    extras = [*covariates]
    if block is not None:
        extras.append(block)
    if whole_plot is not None and whole_plot not in extras:
        extras.append(whole_plot)
    return " + ".join([interaction, *extras])


def _fit_comparison_model(
    data: pd.DataFrame,
    response: str,
    formula: str,
    categorical: set[str],
) -> tuple[ModelSpec, np.ndarray, np.ndarray, int, float]:
    spec = ModelSpec.from_data(data, formula, categorical=categorical)
    matrix, _ = spec.matrix(data)
    X = matrix.to_numpy(float)
    y = data[response].to_numpy(float)
    fit = _linmodel.ols(X, y, list(matrix.columns))
    if fit.df_resid <= 0 or not np.isfinite(fit.sigma2):
        raise ValueError("comparisons require positive residual degrees of freedom")
    covariance = fit.sigma2 * np.linalg.inv(X.T @ X)
    return spec, fit.coef, covariance, fit.df_resid, fit.sigma2


def simple_effects(
    data: pd.DataFrame,
    response: str,
    factor: str,
    by: Sequence[str] | str = (),
    alpha: float = 0.05,
    adjustment: str = "bonferroni",
    practical_difference: float | None = None,
    covariates: Sequence[str] = (),
    factor_types: Mapping[str, str] | None = None,
    error_unit: str | None = None,
    block: str | None = None,
    whole_plot: str | None = None,
) -> pd.DataFrame:
    """Compare levels of one factor, optionally within levels of other factors.

    The function fits the factorial model containing all interactions among
    ``factor`` and ``by``. Each row is a model-based difference ``level1 -
    level2``. Intervals use a Bonferroni critical value by default, so the
    reported family of intervals has at least the requested coverage under the
    model. ``by`` values come from observed combinations only.
    """
    check_dataframe("data", data)
    check_open_unit("alpha", alpha)
    if adjustment not in {"none", "bonferroni", "holm"}:
        raise ValueError("adjustment must be none, bonferroni or holm")
    by_names = [by] if isinstance(by, str) else list(by)
    covariate_names = list(covariates)
    if factor in by_names or factor in covariate_names:
        raise ValueError("by and covariates must be distinct from factor")
    if set(by_names) & set(covariate_names):
        raise ValueError("by and covariates must be distinct")
    factor_kinds = _factor_kinds([factor, *by_names], factor_types)
    variables = [factor, *by_names]
    required = [response, *variables, *covariate_names]
    for name in (error_unit, block, whole_plot):
        if name is not None:
            required.append(name)
    require_columns(data, required)
    df = data[required].dropna().reset_index(drop=True)
    if df.empty:
        raise ValueError("data has no complete observations")
    if df[factor].nunique() < 2:
        raise ValueError(f"factor {factor!r} needs at least 2 levels")
    for covariate in covariate_names:
        if not pd.api.types.is_numeric_dtype(df[covariate]):
            raise ValueError(f"covariate {covariate!r} must be numeric")
    if practical_difference is not None and (
        not np.isfinite(practical_difference) or practical_difference <= 0
    ):
        raise ValueError("practical_difference must be finite and positive")
    if error_unit is not None:
        group_columns = [error_unit, *by_names, factor]
        aggregations: dict[str, str] = {response: "mean"}
        aggregations.update({name: "mean" for name in covariate_names})
        df = (
            df.groupby(group_columns, observed=True, sort=False)
            .agg(aggregations)
            .reset_index()
        )
    formula = _comparison_formula(
        factor, by_names, covariate_names, block=block, whole_plot=whole_plot
    )
    categorical = {name for name, kind in factor_kinds.items() if kind == "categorical"}
    categorical.update(name for name in (block, whole_plot) if name is not None)
    spec, coef, covariance, df_resid, _ = _fit_comparison_model(
        df, response, formula, categorical
    )
    if by_names:
        grouped = df.groupby(by_names, observed=True, sort=False, dropna=False)
        groups = list(grouped)
    else:
        groups = [(None, df)]
    rows: list[dict[str, Any]] = []
    for key, group in groups:
        key_values: tuple[Any, ...]
        if key is None:
            key_values = ()
        elif len(by_names) == 1:
            key_values = (key[0],) if isinstance(key, tuple) else (key,)
        else:
            key_values = tuple(key)
        levels = list(group[factor].drop_duplicates())
        if len(levels) < 2:
            continue
        grid = []
        strata_names = [
            name
            for name in (block, whole_plot)
            if name is not None and name != error_unit
        ]
        strata = [()]
        for name in strata_names:
            strata = [
                (*values, level)
                for values in strata
                for level in df[name].drop_duplicates()
            ]
        for level in levels:
            for stratum in strata:
                row = {factor: level}
                row.update(dict(zip(by_names, key_values)))
                row.update(dict(zip(strata_names, stratum)))
                row.update({name: float(df[name].mean()) for name in covariate_names})
                grid.append(row)
        X_grid = spec.matrix(pd.DataFrame(grid))[0].to_numpy(float)
        X_grid = X_grid.reshape(len(levels), len(strata), -1).mean(axis=1)
        for i in range(len(levels)):
            for j in range(i + 1, len(levels)):
                contrast = X_grid[i] - X_grid[j]
                estimate = float(contrast @ coef)
                variance = float(contrast @ covariance @ contrast)
                se = float(np.sqrt(max(variance, 0.0)))
                if se == 0:
                    statistic = 0.0 if estimate == 0 else np.sign(estimate) * np.inf
                    p_value = 1.0 if estimate == 0 else 0.0
                else:
                    statistic = estimate / se
                    p_value = float(2 * stats.t.sf(abs(statistic), df_resid))
                row = dict(zip([f"by_{name}" for name in by_names], key_values))
                row.update(
                    {
                        "factor": factor,
                        "level1": levels[i],
                        "level2": levels[j],
                        "estimate": estimate,
                        "std_error": se,
                        "df": df_resid,
                        "t": statistic,
                        "p_value": p_value,
                    }
                )
                rows.append(row)
    if not rows:
        raise ValueError("no factor-level comparisons can be formed")

    out = pd.DataFrame(rows)
    p = out["p_value"].to_numpy(float)
    out["p_adjusted"] = p if adjustment == "none" else adjust_pvalues(p, adjustment)
    m = len(out)
    interval_alpha = alpha if adjustment == "none" else alpha / m
    critical = float(stats.t.ppf(1 - interval_alpha / 2, df_resid))
    half = critical * out["std_error"]
    out["lower"] = out["estimate"] - half
    out["upper"] = out["estimate"] + half
    out["practical_difference"] = practical_difference
    out["practically_relevant"] = (
        out["estimate"].abs() >= practical_difference
        if practical_difference is not None
        else pd.Series(pd.NA, index=out.index, dtype="boolean")
    )
    out["interval_method"] = "none" if adjustment == "none" else "bonferroni"
    return out


def _randomization_report(
    data: pd.DataFrame,
    factors: Sequence[str],
    randomized_by: Mapping[str, str] | None,
) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    warnings: list[str] = []
    randomized_by = {} if randomized_by is None else dict(randomized_by)
    unknown = set(randomized_by) - set(factors)
    if unknown:
        raise KeyError(sorted(unknown)[0])
    for factor in factors:
        unit = randomized_by.get(factor)
        if unit is None:
            rows.append(
                {
                    "factor": factor,
                    "randomized_by": None,
                    "n_units": None,
                    "units_with_multiple_levels": None,
                    "max_observations_per_unit": None,
                    "constant_within_unit": pd.NA,
                }
            )
            warnings.append(f"no randomization unit was declared for {factor!r}")
            continue
        require_columns(data, [factor, unit])
        complete = data[[factor, unit]].dropna()
        counts = complete.groupby(unit, observed=True, dropna=False)[factor].nunique()
        observations = complete.groupby(unit, observed=True, dropna=False).size()
        varying = int((counts > 1).sum())
        max_observations = int(observations.max()) if len(observations) else 0
        constant = varying == 0
        rows.append(
            {
                "factor": factor,
                "randomized_by": unit,
                "n_units": int(len(counts)),
                "units_with_multiple_levels": varying,
                "max_observations_per_unit": max_observations,
                "constant_within_unit": constant,
            }
        )
        if max_observations > 1:
            warnings.append(
                f"randomization unit {unit!r} has repeated observations for {factor!r}; "
                "verify whether they are technical repeats"
            )
        if not constant:
            warnings.append(
                f"{factor!r} varies within declared randomization unit {unit!r}; "
                "the independence assumption needs review"
            )
    return pd.DataFrame(rows, columns=_EMPTY_RANDOMIZATION), warnings


def _estimability_report(
    data: pd.DataFrame,
    response: str,
    factors: Sequence[str],
    covariates: Sequence[str],
    factor_types: Mapping[str, str],
    block: str | None,
    whole_plot: str | None,
) -> dict[str, Any]:
    columns = [response, *factors, *covariates]
    for name in (block, whole_plot):
        if name is not None:
            columns.append(name)
    df = data[columns].dropna().reset_index(drop=True)
    levels = [list(df[name].drop_duplicates()) for name in factors]
    expected = list(itertools.product(*levels)) if levels else []
    observed = set(map(tuple, df[factors].drop_duplicates().to_numpy()))
    missing = [cell for cell in expected if cell not in observed]
    connected_rows = []
    disconnected = []
    for left, right in itertools.combinations(factors, 2):
        edges = list(
            df[[left, right]].drop_duplicates().itertuples(index=False, name=None)
        )
        nodes = {(left, value) for value in df[left].unique()} | {
            (right, value) for value in df[right].unique()
        }
        components = []
        while nodes:
            pending = [nodes.pop()]
            component = set(pending)
            while pending:
                node = pending.pop()
                for edge in edges:
                    if node == (left, edge[0]):
                        other = (right, edge[1])
                    elif node == (right, edge[1]):
                        other = (left, edge[0])
                    else:
                        continue
                    if other in nodes:
                        nodes.remove(other)
                        component.add(other)
                        pending.append(other)
            components.append(component)
        connected = len(components) <= 1
        row = {
            "factor1": left,
            "factor2": right,
            "connected": connected,
            "components": len(components),
        }
        connected_rows.append(row)
        if not connected:
            disconnected.append(
                f"{left}:{right} has {len(components)} disconnected components"
            )
    formula = (
        _comparison_formula(
            factors[0], [], covariates, block=block, whole_plot=whole_plot
        )
        if len(factors) == 1
        else " * ".join(factors)
    )
    if covariates:
        formula += " + " + " + ".join(covariates)
    if block is not None:
        formula += " + " + block
    if whole_plot is not None:
        formula += " + " + whole_plot
    categorical = {name for name, kind in factor_types.items() if kind == "categorical"}
    categorical.update(name for name in (block, whole_plot) if name is not None)
    matrix, _ = ModelSpec.from_data(df, formula, categorical=categorical).matrix(df)
    rank, dropped = _linmodel.rank_info(matrix.to_numpy(float))
    non_estimable = [matrix.columns[i] for i in dropped]
    warnings = list(disconnected)
    if missing:
        warnings.append(f"missing cells: {missing!r}")
    if non_estimable:
        warnings.append(f"non-estimable model columns: {non_estimable!r}")
    return {
        "observed_cells": int(len(observed)),
        "expected_cells": int(len(expected)),
        "missing_cells": missing,
        "connected": pd.DataFrame(connected_rows),
        "rank": rank,
        "model_parameters": int(matrix.shape[1]),
        "residual_df": int(len(df) - rank),
        "non_estimable_terms": non_estimable,
        "warnings": warnings,
    }


def _select_planned(
    comparisons: pd.DataFrame, planned: Sequence[Mapping[str, Any]]
) -> pd.DataFrame:
    selected: list[pd.Series] = []
    for item in planned:
        if not {"factor", "level1", "level2"} <= set(item):
            raise ValueError("planned contrasts need factor, level1 and level2")
        mask = comparisons["factor"].eq(item["factor"])
        by_values = item.get("by", {})
        if not isinstance(by_values, Mapping):
            raise TypeError("planned contrast 'by' must be a mapping")
        for name, value in by_values.items():
            column = f"by_{name}"
            if column not in comparisons:
                raise KeyError(name)
            mask &= comparisons[column].eq(value)
        direct = (
            mask
            & comparisons["level1"].eq(item["level1"])
            & comparisons["level2"].eq(item["level2"])
        )
        reverse = (
            mask
            & comparisons["level1"].eq(item["level2"])
            & comparisons["level2"].eq(item["level1"])
        )
        matches = comparisons[direct | reverse]
        if matches.empty:
            raise ValueError(f"planned contrast was not observed: {dict(item)!r}")
        row = matches.iloc[0].copy()
        if bool(reverse.loc[row.name]):
            row["level1"], row["level2"] = item["level1"], item["level2"]
            row["estimate"] = -row["estimate"]
            row["t"] = -row["t"]
            lower, upper = row["lower"], row["upper"]
            row["lower"], row["upper"] = -upper, -lower
        row["planned"] = True
        row["contrast_label"] = item.get(
            "label", f"{item['factor']}: {item['level1']} - {item['level2']}"
        )
        selected.append(row)
    return pd.DataFrame(selected).reset_index(drop=True)


def _apply_family(
    comparisons: pd.DataFrame,
    alpha: float,
    adjustment: str,
    family: str,
    thresholds: Mapping[str, float | None],
) -> pd.DataFrame:
    if adjustment not in {"none", "bonferroni", "holm"}:
        raise ValueError("adjustment must be none, bonferroni or holm")
    if family not in {"per_factor", "all_comparisons", "all_planned_comparisons"}:
        raise ValueError(
            "family must be per_factor, all_comparisons or all_planned_comparisons"
        )
    out = comparisons.copy()
    out["p_adjusted"] = np.nan
    out["lower"] = np.nan
    out["upper"] = np.nan
    groups = (
        [out.index] if family != "per_factor" else out.groupby("factor").groups.values()
    )
    for index in groups:
        index = list(index)
        p = out.loc[index, "p_value"].to_numpy(float)
        out.loc[index, "p_adjusted"] = (
            p if adjustment == "none" else adjust_pvalues(p, adjustment)
        )
        m = len(index)
        interval_alpha = alpha if adjustment == "none" else alpha / m
        critical = float(
            stats.t.ppf(1 - interval_alpha / 2, out.loc[index, "df"].iloc[0])
        )
        half = critical * out.loc[index, "std_error"]
        out.loc[index, "lower"] = out.loc[index, "estimate"] - half
        out.loc[index, "upper"] = out.loc[index, "estimate"] + half
    out["interval_method"] = "none" if adjustment == "none" else "bonferroni"
    out["practical_difference"] = out["factor"].map(thresholds)
    labels = []
    for _, row in out.iterrows():
        threshold = row["practical_difference"]
        if pd.isna(threshold):
            labels.append("not_assessed")
            continue
        clear = row["lower"] > 0 or row["upper"] < 0
        large = abs(row["estimate"]) >= threshold
        labels.append(
            "clear_practical_effect"
            if clear and large
            else (
                "statistically_clear_but_small"
                if clear
                else (
                    "practically_large_but_inconclusive" if large else "no_clear_effect"
                )
            )
        )
    out["interpretation"] = labels
    return out


def _analysis_diagnostics(
    data: pd.DataFrame,
    response: str,
    factors: Sequence[str],
    covariates: Sequence[str],
    factor_types: Mapping[str, str],
    block: str | None,
    whole_plot: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[str]]:
    columns = [response, *factors, *covariates]
    for name in (block, whole_plot):
        if name is not None:
            columns.append(name)
    df = data[columns].dropna().reset_index(drop=True)
    formula = " * ".join(factors)
    extras = [*covariates]
    if block is not None:
        extras.append(block)
    if whole_plot is not None:
        extras.append(whole_plot)
    if extras:
        formula += " + " + " + ".join(extras)
    categorical = {name for name, kind in factor_types.items() if kind == "categorical"}
    categorical.update(name for name in (block, whole_plot) if name is not None)
    warnings: list[str] = []
    try:
        spec = ModelSpec.from_data(df, formula, categorical=categorical)
        matrix, _ = spec.matrix(df)
        X = matrix.to_numpy(float)
        fit = _linmodel.ols(X, df[response].to_numpy(float), list(matrix.columns))
    except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
        return pd.DataFrame(), pd.DataFrame(), None, [f"diagnostics unavailable: {exc}"]
    residual = fit.resid
    with np.errstate(divide="ignore", invalid="ignore"):
        standardized = residual / np.sqrt(fit.sigma2 * (1 - fit.leverage))
        cooks = standardized**2 * fit.leverage / (X.shape[1] * (1 - fit.leverage))
    diagnostics = pd.DataFrame(
        {
            "fitted": fit.fitted,
            "residual": residual,
            "standardized_residual": standardized,
            "leverage": fit.leverage,
            "cooks_distance": cooks,
        }
    )
    assumption_rows = []
    if len(residual) >= 3:
        shapiro = stats.shapiro(residual)
        assumption_rows.append(
            ("shapiro_wilk", float(shapiro.statistic), float(shapiro.pvalue))
        )
    if factors:
        groups = [
            residual[df[factors[0]].eq(level).to_numpy()]
            for level in df[factors[0]].drop_duplicates()
        ]
        if len(groups) >= 2 and all(len(group) >= 2 for group in groups):
            levene = stats.levene(*groups)
            assumption_rows.append(
                ("levene", float(levene.statistic), float(levene.pvalue))
            )
    assumptions = pd.DataFrame(
        assumption_rows, columns=["test", "statistic", "p_value"]
    )
    lack = None
    keys = matrix.round(10).apply(tuple, axis=1)
    grouped = pd.Series(df[response].to_numpy(float)).groupby(keys.to_numpy())
    pure_error_df = len(df) - grouped.ngroups
    if pure_error_df > 0:
        ss_pe = float(grouped.var(ddof=0).dot(grouped.size()))
        df_lof = fit.df_resid - pure_error_df
        ms_pe = ss_pe / pure_error_df
        sse = float(residual @ residual)
        ss_lof = max(sse - ss_pe, 0.0)
        if df_lof > 0:
            ms_lof = ss_lof / df_lof
            f_value = ms_lof / ms_pe if ms_pe > 0 else np.nan
            p_value = (
                float(stats.f.sf(f_value, df_lof, pure_error_df))
                if np.isfinite(f_value)
                else np.nan
            )
        else:
            ms_lof = f_value = p_value = np.nan
        lack = pd.DataFrame(
            {
                "sum_sq": [ss_lof, ss_pe, sse],
                "df": [df_lof, pure_error_df, fit.df_resid],
                "mean_sq": [ms_lof, ms_pe, sse / fit.df_resid],
                "F": [f_value, np.nan, np.nan],
                "p_value": [p_value, np.nan, np.nan],
            },
            index=["Lack of fit", "Pure error", "Residual"],
        )
    return assumptions, diagnostics, lack, warnings


def _trend_table(
    data: pd.DataFrame,
    response: str,
    factors: Sequence[str],
    factor_types: Mapping[str, str],
    alpha: float,
) -> pd.DataFrame:
    rows = []
    for factor in factors:
        if factor_types[factor] != "continuous":
            continue
        df = data[[factor, response]].dropna()
        if not pd.api.types.is_numeric_dtype(df[factor]) or len(df) < 3:
            continue
        result = stats.linregress(
            df[factor].to_numpy(float), df[response].to_numpy(float)
        )
        df_resid = len(df) - 2
        critical = float(stats.t.ppf(1 - alpha / 2, df_resid))
        rows.append(
            {
                "factor": factor,
                "slope": float(result.slope),
                "std_error": float(result.stderr),
                "df": df_resid,
                "p_value": float(result.pvalue),
                "lower": float(result.slope - critical * result.stderr),
                "upper": float(result.slope + critical * result.stderr),
            }
        )
    return pd.DataFrame(rows)


def analyze_experiment(
    data: pd.DataFrame,
    response: str,
    factors: Sequence[str],
    randomized_by: Mapping[str, str] | None = None,
    practical_difference: float | Mapping[str, float] | None = None,
    alpha: float = 0.05,
    adjustment: str = "bonferroni",
    typ: int = 3,
    max_order: int = 2,
    block: str | None = None,
    whole_plot: str | None = None,
    factor_types: Mapping[str, str] | None = None,
    planned_contrasts: Sequence[Mapping[str, Any]] | None = None,
    family: str = "per_factor",
    covariates: Sequence[str] = (),
    random_effects: Sequence[str] | str | None = None,
) -> AnalysisResult:
    """Analyze an imported experiment and return effects plus comparisons.

    The data may come from any design source. ``randomized_by`` maps each factor
    to the column identifying the unit at which it was assigned. The mapping is
    audited and any factor that varies within its declared unit is reported in
    ``warnings``. ``practical_difference`` can be one threshold for every
    factor or a mapping with factor-specific thresholds.
    """
    check_dataframe("data", data)
    check_open_unit("alpha", alpha)
    factors = _as_factors(factors)
    kinds = _factor_kinds(factors, factor_types)
    covariate_names = list(covariates)
    require_columns(data, [response, *factors, *covariate_names])
    thresholds = _thresholds(factors, practical_difference)
    if covariate_names:
        if typ == 1:
            raise ValueError("covariates require typ=2 or typ=3")
        anova_table = ancova(
            data,
            response,
            factors,
            covariate_names,
            typ=typ,
            max_order=max_order,
        )
    else:
        anova_table = anova(
            data,
            response,
            factors,
            block=block,
            max_order=max_order,
            whole_plot=whole_plot,
            typ=typ,
        )
    sizes = effect_sizes(anova_table)
    effects = anova_table.join(sizes, how="left")
    effect_thresholds = [
        thresholds.get(term) if term in thresholds else np.nan for term in effects.index
    ]
    effects["practical_difference"] = effect_thresholds

    comparisons = []
    comparison_warnings: list[str] = []
    for factor in factors:
        by = [other for other in factors if other != factor]
        unit = None if randomized_by is None else randomized_by.get(factor)
        try:
            comparisons.append(
                simple_effects(
                    data,
                    response,
                    factor,
                    by=by,
                    alpha=alpha,
                    adjustment="none",
                    practical_difference=thresholds[factor],
                    covariates=covariate_names,
                    factor_types=kinds,
                    error_unit=unit,
                    block=block,
                    whole_plot=whole_plot,
                )
            )
        except ValueError as exc:
            comparison_warnings.append(f"{factor!r} comparisons unavailable: {exc}")
    if comparisons:
        comparison_table = pd.concat(comparisons, ignore_index=True)
    else:
        comparison_table = pd.DataFrame(
            columns=["factor", "p_value", "df", "std_error", "estimate"]
        )
    if not comparison_table.empty:
        if planned_contrasts is not None:
            comparison_table = _select_planned(comparison_table, planned_contrasts)
        else:
            comparison_table["planned"] = False
            comparison_table["contrast_label"] = pd.NA
        comparison_table = _apply_family(
            comparison_table, alpha, adjustment, family, thresholds
        )
    randomization, warnings = _randomization_report(data, factors, randomized_by)
    warnings.extend(comparison_warnings)
    estimability = _estimability_report(
        data,
        response,
        factors,
        covariate_names,
        kinds,
        block,
        whole_plot,
    )
    warnings.extend(estimability["warnings"])
    assumptions, diagnostics, lack_of_fit, diagnostic_warnings = _analysis_diagnostics(
        data,
        response,
        factors,
        covariate_names,
        kinds,
        block,
        whole_plot,
    )
    warnings.extend(diagnostic_warnings)
    trends = _trend_table(data, response, factors, kinds, alpha)
    adjusted_tables = []
    for factor in factors:
        if covariate_names:
            try:
                adjusted = adjusted_means(data, response, factor, covariate_names)
                adjusted = adjusted.rename(columns={factor: "level"})
                adjusted.insert(0, "factor", factor)
                adjusted_tables.append(adjusted)
            except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
                warnings.append(f"adjusted means unavailable for {factor!r}: {exc}")
    adjusted_table = (
        pd.concat(adjusted_tables, ignore_index=True)
        if adjusted_tables
        else pd.DataFrame()
    )
    mixed = None
    if random_effects is not None:
        random_names = (
            [random_effects]
            if isinstance(random_effects, str)
            else list(random_effects)
        )
        try:
            fixed_formula = " * ".join(factors)
            mixed = mixed_model(data, response, fixed_formula, random_names)
        except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
            warnings.append(f"mixed-model analysis unavailable: {exc}")
    return AnalysisResult(
        anova=anova_table,
        effects=effects,
        comparisons=comparison_table,
        randomization=randomization,
        warnings=tuple(dict.fromkeys(warnings)),
        estimability=estimability,
        assumptions=assumptions,
        diagnostics=diagnostics,
        lack_of_fit=lack_of_fit,
        trends=trends,
        adjusted_means=adjusted_table,
        mixed=mixed,
    )
