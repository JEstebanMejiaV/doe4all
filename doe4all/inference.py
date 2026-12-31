"""Planned comparisons and practical-effect summaries for experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from doe4all import _linmodel
from doe4all._formula import ModelSpec
from doe4all._validate import check_dataframe, check_open_unit, require_columns
from doe4all.analysis import anova, effect_sizes
from doe4all.posthoc import adjust_pvalues

_EMPTY_RANDOMIZATION = [
    "factor",
    "randomized_by",
    "n_units",
    "units_with_multiple_levels",
    "constant_within_unit",
]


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


def _comparison_formula(variables: Sequence[str]) -> str:
    return " * ".join(variables)


def _fit_comparison_model(
    data: pd.DataFrame, response: str, variables: Sequence[str]
) -> tuple[ModelSpec, np.ndarray, np.ndarray, int, float]:
    formula = _comparison_formula(variables)
    spec = ModelSpec.from_data(data, formula, categorical=set(variables))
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
    if factor in by_names or len(set(by_names)) != len(by_names):
        raise ValueError("by must contain factor names distinct from factor")
    variables = [factor, *by_names]
    require_columns(data, [response, *variables])
    df = data[[response, *variables]].dropna().reset_index(drop=True)
    if df.empty:
        raise ValueError("data has no complete observations")
    if df[factor].nunique() < 2:
        raise ValueError(f"factor {factor!r} needs at least 2 levels")
    if practical_difference is not None and (
        not np.isfinite(practical_difference) or practical_difference <= 0
    ):
        raise ValueError("practical_difference must be finite and positive")

    spec, coef, covariance, df_resid, _ = _fit_comparison_model(df, response, variables)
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
        for level in levels:
            row = {factor: level}
            row.update(dict(zip(by_names, key_values)))
            grid.append(row)
        X_grid = spec.matrix(pd.DataFrame(grid))[0].to_numpy(float)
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
                    "constant_within_unit": pd.NA,
                }
            )
            warnings.append(f"no randomization unit was declared for {factor!r}")
            continue
        require_columns(data, [factor, unit])
        complete = data[[factor, unit]].dropna()
        counts = complete.groupby(unit, observed=True, dropna=False)[factor].nunique()
        varying = int((counts > 1).sum())
        constant = varying == 0
        rows.append(
            {
                "factor": factor,
                "randomized_by": unit,
                "n_units": int(len(counts)),
                "units_with_multiple_levels": varying,
                "constant_within_unit": constant,
            }
        )
        if not constant:
            warnings.append(
                f"{factor!r} varies within declared randomization unit {unit!r}; "
                "the independence assumption needs review"
            )
    return pd.DataFrame(rows, columns=_EMPTY_RANDOMIZATION), warnings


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
    require_columns(data, [response, *factors])
    thresholds = _thresholds(factors, practical_difference)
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
    for factor in factors:
        by = [other for other in factors if other != factor]
        comparisons.append(
            simple_effects(
                data,
                response,
                factor,
                by=by,
                alpha=alpha,
                adjustment=adjustment,
                practical_difference=thresholds[factor],
            )
        )
    comparison_table = pd.concat(comparisons, ignore_index=True)
    randomization, warnings = _randomization_report(data, factors, randomized_by)
    return AnalysisResult(
        anova=anova_table,
        effects=effects,
        comparisons=comparison_table,
        randomization=randomization,
        warnings=tuple(warnings),
    )
