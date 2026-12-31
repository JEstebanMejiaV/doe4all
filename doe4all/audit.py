"""Design recognition and experiment audits for imported DOE data.

The functions in this module deliberately separate what can be read from a
flat table from what must be supplied by the experimenter.  In particular, a
row number or the order in which rows happen to be stored is never treated as
evidence of randomization or independence.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from doe4all._formula import ModelSpec
from doe4all._linmodel import rank_info
from doe4all._validate import check_dataframe, require_columns
from doe4all.analysis import FitResult
from doe4all.analysis import fit as fit_model
from doe4all.inference import cross_validate_by_unit

Severity = Literal["info", "warning", "error", "blocker"]


@dataclass(frozen=True)
class DiagnosticIssue:
    """One auditable finding and its consequence.

    ``affects`` names estimands, terms, or columns whose interpretation is
    affected.  ``evidence`` contains values from the input table or the
    calculation that led to the finding.  It is intentionally kept separate
    from the human-readable message so reports can be translated safely.
    """

    code: str
    severity: Severity
    message: str
    affects: tuple[str, ...] = ()
    recommendation: str = ""
    evidence: Mapping[str, Any] = field(default_factory=dict)

    @property
    def impact(self) -> tuple[str, ...]:
        """Alias for ``affects`` used by report consumers."""
        return self.affects

    @property
    def affected_estimands(self) -> tuple[str, ...]:
        """Names of estimates or terms affected by the issue."""
        return self.affects

    @property
    def resolution(self) -> str:
        """Alias for ``recommendation`` used by report consumers."""
        return self.recommendation

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "affects": list(self.affects),
            "recommendation": self.recommendation,
            "evidence": dict(self.evidence),
        }


@dataclass(frozen=True)
class DesignHypothesis:
    """A design structure compatible with the observed table."""

    name: str
    evidence: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "evidence": list(self.evidence),
            "assumptions": list(self.assumptions),
        }


@dataclass(frozen=True)
class DesignRecognition:
    """Structure read from a study card and an executed data table."""

    factors: tuple[str, ...]
    response: str | None
    factor_levels: Mapping[str, tuple[Any, ...]]
    cells: pd.DataFrame
    alternatives: tuple[DesignHypothesis, ...]
    center_points: pd.DataFrame = field(default_factory=pd.DataFrame)
    blocks: tuple[str, ...] = ()
    missing_information: tuple[str, ...] = ()
    randomization_declared: bool = False

    @property
    def primary(self) -> DesignHypothesis:
        return self.alternatives[0]

    @property
    def missing_cells(self) -> tuple[tuple[Any, ...], ...]:
        expected = set(
            itertools.product(*(self.factor_levels[name] for name in self.factors))
        )
        observed = {
            tuple(row[name] for name in self.factors)
            for _, row in self.cells.iterrows()
        }
        return tuple(sorted(expected - observed, key=str))

    def summary(self) -> str:
        names = ", ".join(item.name for item in self.alternatives)
        center = (
            f" Se detectaron {len(self.center_points)} puntos centrales."
            if not self.center_points.empty
            else ""
        )
        missing = (
            ""
            if not self.missing_information
            else (" Información pendiente: " + " ".join(self.missing_information))
        )
        return f"Estructuras compatibles: {names}.{center}{missing}"

    def __str__(self) -> str:
        return self.summary()


@dataclass(frozen=True)
class AuditReport:
    """Structured audit of the executed experiment."""

    design: DesignRecognition
    replication: pd.DataFrame
    issues: tuple[DiagnosticIssue, ...] = ()
    excluded_rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    estimability: Mapping[str, Any] = field(default_factory=dict)
    plan_comparison: pd.DataFrame = field(default_factory=pd.DataFrame)
    diagnostics: pd.DataFrame = field(default_factory=pd.DataFrame)
    blocked_contrasts: tuple[str, ...] = ()

    @property
    def blockers(self) -> tuple[DiagnosticIssue, ...]:
        return tuple(item for item in self.issues if item.severity == "blocker")

    @property
    def incidents(self) -> tuple[DiagnosticIssue, ...]:
        """Alias for the complete issue list in a report."""
        return self.issues

    @property
    def issue_codes(self) -> tuple[str, ...]:
        return tuple(item.code for item in self.issues)

    @property
    def recognition(self) -> DesignRecognition:
        """Alias for the recognized design structure."""
        return self.design

    @property
    def warnings(self) -> tuple[DiagnosticIssue, ...]:
        return tuple(
            item for item in self.issues if item.severity in {"warning", "error"}
        )

    @property
    def usable_for_interpretation(self) -> bool:
        return not self.blockers

    @property
    def excluded(self) -> pd.DataFrame:
        """Alias for the rows excluded because of missing or invalid values."""
        return self.excluded_rows

    def summary(self) -> str:
        lines = [self.design.summary()]
        if self.issues:
            lines.append("Incidencias:")
            lines.extend(
                f"- [{i.severity}] {i.message}"
                + (f" Afecta: {', '.join(i.affects)}." if i.affects else "")
                + (f" Solución: {i.recommendation}" if i.recommendation else "")
                for i in self.issues
            )
        if self.blockers:
            lines.append("La comparación afectada queda bloqueada.")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


# The longer name is useful in type annotations while AuditReport is the
# compact public name used by the API.
ExperimentAudit = AuditReport


@dataclass(frozen=True)
class FitAuditReport:
    """Process and residual audit for a fitted model."""

    diagnostics: pd.DataFrame
    issues: tuple[DiagnosticIssue, ...] = ()
    assumptions: pd.DataFrame = field(default_factory=pd.DataFrame)
    sensitivity: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def blockers(self) -> tuple[DiagnosticIssue, ...]:
        return tuple(i for i in self.issues if i.severity == "blocker")

    @property
    def usable_for_interpretation(self) -> bool:
        return not self.blockers

    def summary(self) -> str:
        return "\n".join(
            [f"Diagnósticos: {len(self.diagnostics)} observaciones"]
            + [f"- [{i.severity}] {i.message}" for i in self.issues]
        )

    def __str__(self) -> str:
        return self.summary()


def _study_values(study: Any, factors: Sequence[str]) -> dict[str, tuple[Any, ...]]:
    if study is None:
        return {}
    return {
        name: tuple(study.factors[name].levels)
        for name in factors
        if name in study.factors
    }


def _factor_names(
    data: pd.DataFrame,
    response: str | None,
    factors: Sequence[str] | None,
    study: Any,
) -> list[str]:
    if factors is not None:
        names = list(factors)
    elif study is not None:
        names = list(study.factor_names)
    else:
        metadata = {
            "run",
            "replicate",
            "order",
            "stage",
            "id",
            "unit",
            "block",
            "whole_plot",
            "plot",
            "row",
            "col",
            "batch",
            "lot",
        }
        names = [c for c in data.columns if c != response and c not in metadata]
    if not names or len(set(names)) != len(names):
        raise ValueError("factors must contain at least one unique column")
    require_columns(data, names)
    return names


def _response_name(response: str | None, study: Any) -> str | None:
    if response is not None:
        return response
    if study is None:
        return None
    values = tuple(study.response)
    if len(values) != 1:
        raise ValueError(
            "response must be supplied when the study has multiple responses"
        )
    return values[0]


def _observed_levels(
    data: pd.DataFrame,
    factors: Sequence[str],
    planned_levels: Mapping[str, tuple[Any, ...]],
) -> dict[str, tuple[Any, ...]]:
    out: dict[str, tuple[Any, ...]] = {}
    for name in factors:
        if name in planned_levels:
            out[name] = planned_levels[name]
        else:
            out[name] = tuple(data[name].dropna().drop_duplicates().tolist())
    return out


def _cell_table(
    data: pd.DataFrame,
    response: str | None,
    factors: Sequence[str],
    levels: Mapping[str, tuple[Any, ...]],
    unit: str | None,
) -> pd.DataFrame:
    cols = list(factors) + ([response] if response else [])
    cols += [unit] if unit and unit not in cols else []
    complete = data[cols].dropna(subset=list(factors)).copy()
    grouped = complete.groupby(list(factors), observed=True, sort=False, dropna=False)
    rows: list[dict[str, Any]] = []
    for key, group in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        row = dict(zip(factors, key_tuple))
        row["n_observations"] = len(group)
        if response:
            row["n_response"] = int(group[response].notna().sum())
        if unit:
            row["n_units"] = int(group[unit].nunique(dropna=True))
            row["independent_replicates"] = row["n_units"]
            row["technical_repeats_possible"] = bool(
                row["n_observations"] > row["n_units"]
            )
        rows.append(row)
    columns = list(factors) + ["n_observations"]
    if response:
        columns.append("n_response")
    if unit:
        columns += ["n_units", "independent_replicates", "technical_repeats_possible"]
    return pd.DataFrame(rows, columns=columns)


def recognize_design(
    data: pd.DataFrame,
    response: str | None = None,
    factors: Sequence[str] | None = None,
    *,
    study: Any = None,
    unit: str | None = None,
    experimental_unit: str | None = None,
    block: str | None = None,
    whole_plot: str | None = None,
    replicate: str | None = None,
) -> DesignRecognition:
    """Recognize compatible design structures without inferring randomization.

    The function reads factor combinations, repeated cells, blocks and center
    points.  Repeated rows are deliberately reported as compatible with both
    independent replication and technical repetition until an experimental
    unit is identified.
    """
    check_dataframe("data", data)
    response = _response_name(response, study)
    if response is not None:
        require_columns(data, [response])
    factors = _factor_names(data, response, factors, study)
    planned = _study_values(study, factors)
    levels = _observed_levels(data, factors, planned)
    unit = unit or experimental_unit
    if unit is not None and unit not in data.columns:
        unit = None
    replication_identifier = unit or replicate
    if (
        replication_identifier is not None
        and replication_identifier not in data.columns
    ):
        if replicate is not None:
            require_columns(data, [replicate])
        replication_identifier = None
    cells = _cell_table(data, response, factors, levels, replication_identifier)
    expected = set(itertools.product(*(levels[name] for name in factors)))
    observed = set(tuple(row[name] for name in factors) for _, row in cells.iterrows())
    missing = expected - observed
    replicated = bool(not cells.empty and (cells["n_observations"] > 1).any())
    has_blocks = block is not None and block in data.columns
    has_whole_plot = whole_plot is not None and whole_plot in data.columns
    center = pd.DataFrame()
    numeric_factors = [
        name for name in factors if pd.api.types.is_numeric_dtype(data[name])
    ]
    if numeric_factors:
        mids: dict[str, float] = {}
        for name in numeric_factors:
            values = np.asarray(levels[name], dtype=float)
            mids[name] = float((values.min() + values.max()) / 2.0)
        mask = np.ones(len(data), dtype=bool)
        for name in numeric_factors:
            mask &= np.isclose(data[name].to_numpy(float), mids[name], equal_nan=False)
        center = data.loc[mask].copy()

    alternatives: list[DesignHypothesis] = []
    base = "factorial" if len(factors) > 1 else "one-factor"
    evidence = [f"{len(observed)} de {len(expected)} combinaciones observadas"]
    if missing:
        evidence.append(f"{len(missing)} combinaciones ausentes")
    if replicated:
        evidence.append("hay más de una lectura en al menos una combinación")
    alternatives.append(DesignHypothesis(base, tuple(evidence)))
    if replicated:
        alternatives.append(
            DesignHypothesis(
                "replicated factorial",
                ("las combinaciones tienen lecturas repetidas",),
                ("cada lectura procede de una unidad experimental independiente",),
            )
        )
        if unit is None:
            alternatives.append(
                DesignHypothesis(
                    "technical repeats or independent replicates",
                    ("la tabla no identifica la unidad que conecta las lecturas",),
                    ("indicar si dos lecturas proceden de la misma pieza",),
                )
            )
    if has_blocks:
        alternatives.append(
            DesignHypothesis("blocked factorial", (f"bloque declarado: {block}",))
        )
    if has_whole_plot:
        alternatives.append(
            DesignHypothesis(
                "split-plot candidate", (f"parcela declarada: {whole_plot}",)
            )
        )
    pending: list[str] = []
    if replicated and replication_identifier is None:
        pending.append(
            "Indique si las lecturas repetidas proceden de la misma pieza o de piezas independientes."
        )
    if missing:
        pending.append(
            "Confirme si las combinaciones ausentes fueron planificadas o son pérdidas."
        )
    return DesignRecognition(
        tuple(factors),
        response,
        levels,
        cells,
        tuple(alternatives),
        center,
        (block,) if has_blocks and block is not None else (),
        tuple(pending),
        False,
    )


def _issue(
    code: str,
    severity: Severity,
    message: str,
    affects: Sequence[str] = (),
    recommendation: str = "",
    **evidence: Any,
) -> DiagnosticIssue:
    return DiagnosticIssue(
        code,
        severity,
        message,
        tuple(affects),
        recommendation,
        evidence,
    )


def _formula_for_audit(
    factors: Sequence[str], block: str | None, whole_plot: str | None
) -> str:
    formula = " * ".join(factors)
    extras = [name for name in (block, whole_plot) if name is not None]
    if extras:
        formula += " + " + " + ".join(extras)
    return formula


def _estimability(
    data: pd.DataFrame,
    response: str,
    factors: Sequence[str],
    factor_types: Mapping[str, str] | None,
    block: str | None,
    whole_plot: str | None,
) -> tuple[dict[str, Any], list[DiagnosticIssue]]:
    cols = [response, *factors, *[x for x in (block, whole_plot) if x]]
    df = data[cols].dropna().copy()
    if df.empty:
        return {"rank": 0, "model_parameters": 0, "non_estimable_terms": []}, []
    kinds = {} if factor_types is None else dict(factor_types)
    categorical = {
        name for name in factors if kinds.get(name, "categorical") == "categorical"
    }
    categorical.update(name for name in (block, whole_plot) if name)
    formula = _formula_for_audit(factors, block, whole_plot)
    issues: list[DiagnosticIssue] = []
    try:
        matrix, _ = ModelSpec.from_data(df, formula, categorical=categorical).matrix(df)
        rank, dropped = rank_info(matrix.to_numpy(float))
        dropped_names = [str(matrix.columns[i]) for i in dropped]
    except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
        return {
            "rank": None,
            "model_parameters": None,
            "non_estimable_terms": [],
            "error": str(exc),
        }, [
            _issue(
                "model_not_estimable",
                "blocker",
                f"No se puede construir un modelo estimable: {exc}.",
                factors,
                "Corrija la tabla o reduzca los términos antes de interpretar contrastes.",
            )
        ]
    residual_df = int(len(df) - rank)
    estimability = {
        "rank": int(rank),
        "model_parameters": int(matrix.shape[1]),
        "residual_df": residual_df,
        "non_estimable_terms": dropped_names,
    }
    if dropped_names:
        issues.append(
            _issue(
                "non_estimable_term",
                "blocker",
                "Hay términos confundidos o no estimables en el modelo.",
                tuple(dropped_names),
                "No informe esos contrastes; agregue corridas que separen los términos o elimínelos del plan.",
                terms=dropped_names,
            )
        )
    if residual_df <= 0:
        issues.append(
            _issue(
                "no_residual_df",
                "blocker",
                "El modelo no tiene grados de libertad residuales para medir la incertidumbre.",
                tuple(factors),
                "Agregue réplicas independientes o reduzca el modelo.",
                residual_df=residual_df,
            )
        )
    return estimability, issues


def compare_plan_execution(
    planned_design: Any,
    executed_data: pd.DataFrame,
    *,
    factors: Sequence[str] | None = None,
    run: str | None = None,
) -> pd.DataFrame:
    """Cross a planned design with the executed rows by run or condition.

    The result retains explicit statuses: ``missing``, ``observed``,
    ``changed``, ``duplicate`` and ``unexpected``.  Row order is never used
    for matching when a run identifier is available.
    """
    check_dataframe("executed_data", executed_data)
    if hasattr(planned_design, "factors") and hasattr(planned_design, "factor_names"):
        names = list(factors or planned_design.factor_names)
        planned = pd.DataFrame(
            itertools.product(*(planned_design.factors[n].levels for n in names)),
            columns=names,
        )
    elif isinstance(planned_design, pd.DataFrame):
        planned = planned_design.copy()
        names = list(factors or [c for c in planned.columns if c != run])
    else:
        raise TypeError("planned_design must be a DataFrame or StudySpec")
    require_columns(planned, names)
    require_columns(executed_data, names)
    rows: list[dict[str, Any]] = []
    use_run = bool(run and run in planned.columns and run in executed_data.columns)
    if use_run:
        assert run is not None
        planned_counts = planned[run].value_counts(dropna=False)
        executed_counts = executed_data[run].value_counts(dropna=False)
        keys = list(dict.fromkeys(list(planned[run]) + list(executed_data[run])))
        for value in keys:
            p = planned[planned[run].eq(value)]
            e = executed_data[executed_data[run].eq(value)]
            row: dict[str, Any] = {run: value}
            for name in names:
                row[f"planned_{name}"] = p.iloc[0][name] if not p.empty else pd.NA
                row[f"executed_{name}"] = e.iloc[0][name] if not e.empty else pd.NA
            if p.empty:
                status = "unexpected"
            elif e.empty:
                status = "missing"
            elif len(p) > 1 or len(e) > 1:
                status = "duplicate"
            elif all(e.iloc[0][name] == p.iloc[0][name] for name in names):
                status = "observed"
            else:
                status = "changed"
            row["status"] = status
            rows.append(row)
    else:
        p_counts = planned.groupby(names, dropna=False, observed=True).size()
        e_counts = executed_data.groupby(names, dropna=False, observed=True).size()
        keys = list(dict.fromkeys(list(p_counts.index) + list(e_counts.index)))
        for key in keys:
            key = key if isinstance(key, tuple) else (key,)
            p_n = int(p_counts.get(key, 0))
            e_n = int(e_counts.get(key, 0))
            row = dict(zip(names, key))
            row.update({"planned_n": p_n, "executed_n": e_n})
            if p_n == 0:
                row["status"] = "unexpected"
            elif e_n == 0:
                row["status"] = "missing"
            elif p_n != e_n:
                row["status"] = "duplicate"
            else:
                row["status"] = "observed"
            rows.append(row)
    return pd.DataFrame(rows)


def audit_experiment(
    data: pd.DataFrame,
    response: str | None = None,
    factors: Sequence[str] | None = None,
    *,
    study: Any = None,
    randomized_by: Mapping[str, str] | None = None,
    experimental_unit: str | None = None,
    unit: str | None = None,
    run: str | None = None,
    block: str | None = None,
    replicate: str | None = None,
    whole_plot: str | None = None,
    factor_types: Mapping[str, str] | None = None,
    planned_design: Any = None,
    plan: Any = None,
) -> AuditReport:
    """Audit structure, units, missingness, estimability and plan changes.

    The audit reports evidence and consequences without silently dropping a
    row or treating table order as an assignment mechanism.  A blocker only
    applies to the estimands named in ``affects``; other rows of a report can
    remain usable.
    """
    check_dataframe("data", data)
    response = _response_name(response, study)
    factors_list = _factor_names(data, response, factors, study)
    if response is None:
        raise ValueError("response is required for an experiment audit")
    require_columns(data, [response])
    if not pd.api.types.is_numeric_dtype(data[response]):
        non_numeric_issue = _issue(
            "response_not_numeric",
            "blocker",
            "La respuesta debe ser numérica para estimar medias, efectos e intervalos.",
            (response,),
            "Convierta la medición a unidades numéricas y conserve el valor original para su revisión.",
        )
    else:
        non_numeric_issue = None
    if unit is None and study is not None:
        candidate = getattr(study, "experimental_unit", None)
        if candidate in data.columns:
            unit = candidate
    if unit is not None and unit not in data.columns:
        unit = None
    if run is not None:
        require_columns(data, [run])
    if replicate is not None:
        require_columns(data, [replicate])
    if block is not None:
        require_columns(data, [block])
    if whole_plot is not None:
        require_columns(data, [whole_plot])
    recognition = recognize_design(
        data,
        response,
        factors_list,
        study=study,
        unit=unit,
        block=block,
        whole_plot=whole_plot,
        replicate=replicate,
    )
    issues: list[DiagnosticIssue] = []
    if non_numeric_issue is not None:
        issues.append(non_numeric_issue)
    required = [response, *factors_list]
    for name in (unit, run, block, replicate, whole_plot):
        if name and name not in required:
            required.append(name)
    valid = data[required].notna().all(axis=1)
    finite_response = pd.Series(True, index=data.index)
    if pd.api.types.is_numeric_dtype(data[response]):
        numeric_response = pd.to_numeric(data[response], errors="coerce")
        finite_response = numeric_response.notna() & np.isfinite(numeric_response)
    valid &= finite_response
    excluded = data.loc[~valid].copy()
    if not excluded.empty:
        reasons = []
        for idx in excluded.index:
            missing_names = [name for name in required if pd.isna(data.loc[idx, name])]
            if not missing_names and not bool(finite_response.loc[idx]):
                missing_names = [response]
            reasons.append(", ".join(missing_names) or "non-finite response")
        excluded.insert(0, "exclusion_reason", reasons)
        issues.append(
            _issue(
                "excluded_rows",
                "warning",
                f"Se excluyeron {len(excluded)} filas por datos faltantes o no finitos.",
                tuple(required),
                "Investigue la pérdida y repita el análisis de sensibilidad sin borrar la medición original.",
                rows=list(excluded.index),
            )
        )
    complete = data.loc[valid].copy()
    replication_identifier = unit or replicate
    replication = _cell_table(
        complete,
        response,
        factors_list,
        recognition.factor_levels,
        replication_identifier,
    )
    blocked: set[str] = set()
    if recognition.missing_information and recognition.cells.empty:
        blocked.update(factors_list)
    missing_cells = set(
        itertools.product(*(recognition.factor_levels[name] for name in factors_list))
    ) - {tuple(row[name] for name in factors_list) for _, row in replication.iterrows()}
    if missing_cells:
        terms = (
            [":".join(factors_list)] if len(factors_list) > 1 else list(factors_list)
        )
        blocked.update(terms)
        issues.append(
            _issue(
                "missing_cell",
                "blocker",
                "Faltan combinaciones del diseño; no todos los contrastes son estimables.",
                terms,
                "Confirme si fue una pérdida y reponga la combinación, o declare explícitamente el contraste que deja de estimarse.",
                missing_cells=sorted(missing_cells, key=str),
            )
        )
    if study is not None:
        for factor in factors_list:
            planned_levels = set(recognition.factor_levels[factor])
            observed_levels = set(complete[factor].dropna())
            unexpected = observed_levels - planned_levels
            if (
                not recognition.center_points.empty
                and factor in recognition.center_points
            ):
                unexpected -= set(recognition.center_points[factor].dropna().unique())
            if unexpected:
                issues.append(
                    _issue(
                        "factor_level_changed",
                        "warning",
                        f"{factor!r} contiene niveles fuera de la ficha del estudio.",
                        (factor,),
                        "Confirme el cambio frente al plan y vuelva a evaluar límites, alias y estimabilidad.",
                        levels=sorted(unexpected, key=str),
                    )
                )
            spec = study.factors.get(factor)
            if (
                spec is not None
                and spec.limits is not None
                and pd.api.types.is_numeric_dtype(complete[factor])
            ):
                outside = (
                    complete.loc[~complete[factor].between(*spec.limits), factor]
                    .drop_duplicates()
                    .tolist()
                )
                if outside:
                    issues.append(
                        _issue(
                            "outside_planned_region",
                            "warning",
                            f"{factor!r} sale de los límites declarados en la ficha.",
                            (factor,),
                            "No extrapole la conclusión sin justificar la región operativa.",
                            levels=outside,
                        )
                    )
        prohibited = getattr(study, "prohibited_combinations", ())
        for combination in prohibited:
            if all(
                name in complete and (complete[name] == value).any()
                for name, value in combination.items()
            ):
                mask = pd.Series(True, index=complete.index)
                for name, value in combination.items():
                    mask &= complete[name].eq(value)
                if mask.any():
                    issues.append(
                        _issue(
                            "prohibited_combination_executed",
                            "blocker",
                            "Se ejecutó una combinación prohibida por la ficha del estudio.",
                            tuple(combination),
                            "Retire la corrida solo con una justificación documentada y vuelva a auditar el plan.",
                            combination=dict(combination),
                        )
                    )
    if (
        replication_identifier is None
        and not replication.empty
        and (replication["n_observations"] > 1).any()
    ):
        blocked.update(factors_list)
        issues.append(
            _issue(
                "missing_experimental_unit",
                "blocker",
                "Falta el identificador de la unidad experimental (pieza o parcela); no se pueden contar las lecturas como réplicas independientes.",
                factors_list,
                "Indique la pieza, parcela o lote que recibió el tratamiento y si las lecturas son técnicas o independientes.",
                repeated_cells=int((replication["n_observations"] > 1).sum()),
            )
        )
    randomized_by = {} if randomized_by is None else dict(randomized_by)
    unknown = set(randomized_by) - set(factors_list)
    if unknown:
        raise KeyError(sorted(unknown)[0])
    for factor in factors_list:
        declared = randomized_by.get(factor)
        if declared is None:
            issues.append(
                _issue(
                    "randomization_not_declared",
                    "info",
                    f"No se declaró la unidad de aleatorización de {factor!r}; no se deduce a partir del orden de las filas.",
                    (factor,),
                    "Indique la unidad que recibió la asignación y conserve el orden real en una columna explícita.",
                )
            )
            continue
        require_columns(data, [declared, factor])
        check = complete[[declared, factor]].dropna()
        counts = check.groupby(declared, observed=True, dropna=False)[factor].nunique()
        varying = int((counts > 1).sum())
        if varying:
            blocked.add(factor)
            issues.append(
                _issue(
                    "factor_varies_within_unit",
                    "blocker",
                    f"{factor!r} cambia dentro de {varying} unidades declaradas; la independencia de esa comparación no está justificada.",
                    (factor,),
                    "Revise la asignación, la unidad experimental o ajuste un modelo que represente la dependencia.",
                    randomized_by=declared,
                    units=varying,
                )
            )
    if unit is not None and not replication.empty:
        repeats = replication[replication["technical_repeats_possible"]]
        if not repeats.empty:
            issues.append(
                _issue(
                    "technical_repeats_possible",
                    "warning",
                    "Hay más lecturas que unidades en algunas combinaciones; podrían ser repeticiones técnicas.",
                    factors_list,
                    "Use la unidad experimental para el error y promedie lecturas técnicas solo si el protocolo lo justifica.",
                    cells=int(len(repeats)),
                )
            )
    if run is not None:
        duplicated = data[run].dropna().duplicated(keep=False)
        if duplicated.any():
            issues.append(
                _issue(
                    "duplicate_run_id",
                    "error",
                    "El identificador de corrida se repite y no permite enlazar una medición con una sola ejecución.",
                    (run,),
                    "Corrija el identificador antes de auditar cambios frente al plan.",
                    rows=list(data.index[duplicated]),
                )
            )
    estimability, estimability_issues = _estimability(
        complete, response, factors_list, factor_types, block, whole_plot
    )
    issues.extend(estimability_issues)
    for item in estimability_issues:
        blocked.update(item.affects)
    selected_plan = planned_design if planned_design is not None else plan
    plan_comparison = pd.DataFrame()
    if selected_plan is not None:
        plan_comparison = compare_plan_execution(
            selected_plan, data, factors=factors_list, run=run
        )
        changed = plan_comparison[
            plan_comparison["status"].isin(["changed", "missing", "unexpected"])
        ]
        if not changed.empty:
            issues.append(
                _issue(
                    "plan_execution_difference",
                    "warning",
                    "La tabla ejecutada no coincide completamente con el plan declarado.",
                    factors_list,
                    "Revise cada cambio y vuelva a calcular las celdas y términos estimables antes de interpretar.",
                    statuses=changed["status"].value_counts().to_dict(),
                )
            )
    return AuditReport(
        design=recognition,
        replication=replication,
        issues=tuple(issues),
        excluded_rows=excluded,
        estimability=estimability,
        plan_comparison=plan_comparison,
        blocked_contrasts=tuple(sorted(blocked)),
    )


def _explicit_values(
    values: str | Sequence[Any] | None,
    data: pd.DataFrame,
    name: str,
) -> tuple[np.ndarray | None, str | None]:
    if values is None:
        return None, None
    if isinstance(values, str):
        require_columns(data, [values])
        return data[values].to_numpy(), values
    array = np.asarray(list(values))
    if len(array) != len(data):
        raise ValueError(f"{name} must have the same length as fit_result.data")
    return array, name


def audit_fit(
    fit_result: FitResult,
    *,
    run: str | Sequence[Any] | None = None,
    order: str | Sequence[Any] | None = None,
    block: str | Sequence[Any] | None = None,
    alpha: float = 0.05,
    thresholds: Mapping[str, float] | None = None,
) -> FitAuditReport:
    """Audit residuals, process order, blocks, lag and influence.

    Order and block are opt-in.  The current row order is not used as a
    surrogate for execution order.
    """
    if not isinstance(fit_result, FitResult):
        raise TypeError("fit_result must be a FitResult")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    data = fit_result.data
    n = len(data)
    p = fit_result.coefficients.shape[0]
    threshold = {
        "standardized_residual": 3.0,
        "leverage": 2.0 * p / n if n else np.inf,
        "cooks_distance": 4.0 / n if n else np.inf,
    }
    if thresholds:
        unknown = set(thresholds) - set(threshold)
        if unknown:
            raise KeyError(sorted(unknown)[0])
        threshold.update({k: float(v) for k, v in thresholds.items()})
    run_values, run_name = _explicit_values(run, data, "run")
    order_values, order_name = _explicit_values(order, data, "order")
    block_values, block_name = _explicit_values(block, data, "block")
    from doe4all.analysis import check_assumptions
    from doe4all.analysis import diagnostics as base_diagnostics

    base = base_diagnostics(fit_result)
    out = base.copy()
    row_ids = fit_result.row_index if fit_result.row_index is not None else data.index
    out.insert(0, "row_id", np.asarray(row_ids))
    out.insert(1, "fitted", np.asarray(fit_result.fitted, dtype=float))
    if run_values is not None:
        out["run"] = run_values
    if order_values is not None:
        out["order"] = order_values
    if block_values is not None:
        out["block"] = block_values
    out["large_residual"] = (
        out["standardized_residual"].abs() > threshold["standardized_residual"]
    )
    out["high_leverage"] = out["leverage"] > threshold["leverage"]
    out["influential"] = out["cooks_distance"] > threshold["cooks_distance"]
    issues: list[DiagnosticIssue] = []
    for column, code, label in (
        ("large_residual", "large_residual", "residuo estandarizado grande"),
        ("high_leverage", "high_leverage", "punto con leverage alto"),
        ("influential", "influential_observation", "observación influyente"),
    ):
        selected = out.index[out[column]].tolist()
        if selected:
            affects = tuple(str(x) for x in out.loc[selected, "row_id"])
            issues.append(
                _issue(
                    code,
                    "warning",
                    f"Se detectó {label}; conservar la medición y revisar su origen.",
                    affects,
                    "Verifique el protocolo, el instrumento y la transcripción. Compare la sensibilidad sin excluir automáticamente la observación.",
                    rows=selected,
                    threshold=threshold[
                        column.replace("large_residual", "standardized_residual")
                        .replace("high_leverage", "leverage")
                        .replace("influential", "cooks_distance")
                    ],
                )
            )
    if order_values is not None:
        order_numeric = pd.to_numeric(
            pd.Series(order_values), errors="coerce"
        ).to_numpy(float)
        if np.isfinite(order_numeric).all() and len(np.unique(order_numeric)) > 2:
            order_index = np.argsort(order_numeric, kind="stable")
            residual = out["residual"].to_numpy(float)
            lag = np.full(n, np.nan)
            lag[order_index[1:]] = residual[order_index[:-1]]
            out["lag_residual"] = lag
            slope = stats.linregress(order_numeric, residual)
            if np.isfinite(slope.pvalue) and slope.pvalue < alpha:
                issues.append(
                    _issue(
                        "process_drift",
                        "warning",
                        "Los residuos muestran una tendencia con el orden de ejecución declarado.",
                        (order_name or "order",),
                        "Revise turno, tiempo, calibración y cualquier cambio de proceso antes de tratar el efecto como estable.",
                        slope=float(slope.slope),
                        p_value=float(slope.pvalue),
                    )
                )
    if block_values is not None:
        groups = pd.Series(block_values)
        means = out["residual"].groupby(groups, observed=True).mean()
        if len(means) > 1:
            arrays = [
                out.loc[groups.to_numpy() == value, "residual"]
                for value in groups.drop_duplicates()
            ]
            if all(len(x) >= 2 for x in arrays):
                result = stats.f_oneway(*arrays)
                if np.isfinite(result.pvalue) and result.pvalue < alpha:
                    issues.append(
                        _issue(
                            "block_shift",
                            "warning",
                            "Los residuos cambian entre bloques.",
                            (block_name or "block",),
                            "Revise condiciones del bloque y mantenga el bloque en la comparación.",
                            p_value=float(result.pvalue),
                        )
                    )
    if order_values is not None and len(out) > 3:
        sorted_out = out.sort_values("order")
        out["lag_pair_residual"] = np.nan
        out.loc[sorted_out.index[1:], "lag_pair_residual"] = sorted_out[
            "residual"
        ].to_numpy()[:-1]
    try:
        assumptions = check_assumptions(fit_result)
    except (ValueError, np.linalg.LinAlgError):
        assumptions = pd.DataFrame()
    return FitAuditReport(out, tuple(issues), assumptions)


def simulate_process_diagnostics(
    n: int = 30,
    *,
    seed: int = 0,
    drift: float = 0.05,
    variance_growth: float = 0.03,
    influence: float = 5.0,
) -> pd.DataFrame:
    """Create reproducible process scenarios for checking diagnostic workflows."""
    if n < 6:
        raise ValueError("n must be at least 6")
    rng = np.random.default_rng(seed)
    run = np.arange(1, n + 1)
    base = rng.normal(0, 1, n)
    records: list[pd.DataFrame] = []
    for scenario in (
        "drift_by_shift",
        "increasing_variance",
        "influential_observation",
    ):
        if scenario == "drift_by_shift":
            residual = base + drift * run
        elif scenario == "increasing_variance":
            residual = rng.normal(0, 1 + variance_growth * run)
        else:
            residual = base.copy()
            residual[n // 2] += influence
        records.append(
            pd.DataFrame(
                {
                    "scenario": scenario,
                    "run": run,
                    "fitted": np.zeros(n),
                    "residual": residual,
                    "response": residual,
                    "block": np.where(run <= n / 2, "first", "second"),
                }
            )
        )
    return pd.concat(records, ignore_index=True)


def sensitivity_analysis(
    fit_result: FitResult,
    excluded: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Compare coefficients before and after a justified exclusion.

    This helper never decides that a point is bad.  It makes the change in the
    estimate visible while the original fit remains the reference result.
    """
    if not isinstance(fit_result, FitResult):
        raise TypeError("fit_result must be a FitResult")
    if excluded is None:
        excluded = []
    ids = set(excluded)
    data = fit_result.data
    row_ids = fit_result.row_index if fit_result.row_index is not None else data.index
    mask = ~pd.Index(row_ids).isin(ids)
    if mask.all():
        return pd.DataFrame(
            {
                "term": fit_result.coefficients.index,
                "full_estimate": fit_result.coefficients["estimate"].to_numpy(),
                "sensitivity_estimate": fit_result.coefficients["estimate"].to_numpy(),
                "change": 0.0,
                "excluded_rows": 0,
            }
        )
    if mask.sum() <= fit_result.coefficients.shape[0]:
        raise ValueError("exclusion leaves too few observations to refit the model")
    reduced = fit_model(data.loc[mask], fit_result.response, fit_result.formula)
    full = fit_result.coefficients["estimate"]
    changed = reduced.coefficients["estimate"].reindex(full.index)
    return pd.DataFrame(
        {
            "term": full.index,
            "full_estimate": full.to_numpy(),
            "sensitivity_estimate": changed.to_numpy(),
            "change": (changed - full).to_numpy(),
            "excluded_rows": len(ids),
        }
    )


def compare_models_by_unit(
    data: pd.DataFrame,
    response: str,
    formulas: Mapping[str, str] | Sequence[str],
    unit: str,
) -> pd.DataFrame:
    """Compare out-of-sample error with whole independent units held out."""
    if isinstance(formulas, Mapping):
        items = list(formulas.items())
    else:
        items = [(formula, formula) for formula in formulas]
    rows = []
    for label, formula in items:
        validation = cross_validate_by_unit(data, response, formula, unit)
        rows.append(
            {
                "model": label,
                "formula": formula,
                "units": validation["unit"].nunique(),
                "observations": len(validation),
                "press": float(validation["squared_error"].sum()),
                "rmse": float(np.sqrt(validation["squared_error"].mean())),
            }
        )
    return pd.DataFrame(rows)


# Common alternate spellings used by report clients.
diagnose_design = recognize_design
experiment_audit = audit_experiment
