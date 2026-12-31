"""Rule-based interpretation of DOE results.

Narratives are assembled from result-table rows and retain a source label for
 each claim.  This keeps an automatic explanation auditable: changing a
contrast, interval, or decision rule changes the claim rather than leaving a
stale sentence in a report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from doe4all.analysis import FitResult, predict_interval
from doe4all.audit import AuditReport, DiagnosticIssue, FitAuditReport
from doe4all.inference import AnalysisResult

Decision = Literal["confirm", "expand", "review_data", "inconclusive", "exploratory"]


@dataclass(frozen=True)
class DecisionRule:
    """Predeclared rule for practical relevance and next action."""

    minimum_effect: float | Mapping[str, float] | None = None
    direction: str = "higher"
    alpha: float = 0.05
    require_no_blockers: bool = True
    exploratory: bool = False

    def __post_init__(self) -> None:
        if self.direction not in {"higher", "lower", "target"}:
            raise ValueError("direction must be higher, lower or target")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        raw = self.minimum_effect
        if isinstance(raw, Mapping):
            values: Sequence[float] | None = tuple(float(x) for x in raw.values())
        elif raw is not None:
            values = (float(raw),)
        else:
            values = None
        if values is not None and any(not np.isfinite(x) or x <= 0 for x in values):
            raise ValueError("minimum_effect must contain finite positive values")

    def for_factor(self, factor: str) -> float | None:
        if isinstance(self.minimum_effect, Mapping):
            value = self.minimum_effect.get(factor)
            return None if value is None else float(value)
        return None if self.minimum_effect is None else float(self.minimum_effect)


@dataclass(frozen=True)
class InterpretationClaim:
    """One sentence-sized conclusion tied to a result-table source."""

    kind: str
    status: str
    message: str
    source: str
    estimate: float | None = None
    lower: float | None = None
    upper: float | None = None
    affects: tuple[str, ...] = ()
    limitation: str | None = None

    @property
    def source_table(self) -> str:
        return self.source

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "message": self.message,
            "source": self.source,
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "affects": list(self.affects),
            "limitation": self.limitation,
        }


@dataclass(frozen=True)
class InterpretationResult:
    """Decision, traceable claims, narrative and next action."""

    decision: Decision
    narrative: str
    claims: tuple[InterpretationClaim, ...] = ()
    next_action: str = ""
    limitations: tuple[str, ...] = ()
    exploratory: bool = False
    sensitivity: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def conclusion(self) -> str:
        return self.narrative

    @property
    def recommendation(self) -> str:
        """Alias for the proposed next action."""
        return self.next_action

    @property
    def status(self) -> str:
        """Alias for the decision label."""
        return self.decision

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(claim.source for claim in self.claims))

    def summary(self) -> str:
        lines = [self.narrative]
        if self.next_action:
            lines.append(f"Siguiente acción: {self.next_action}")
        if self.limitations:
            lines.append("Limitación principal: " + " ".join(self.limitations))
        if self.exploratory:
            lines.append(
                "La conclusión es exploratoria porque los términos se eligieron con estos mismos datos."
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _fmt(value: Any, signed: bool = False) -> str:
    if value is None or pd.isna(value):
        return "no disponible"
    value = float(value)
    if abs(value) < 5e-10:
        value = 0.0
    text = f"{value:+.6g}" if signed else f"{value:.6g}"
    return text


def _interval(row: pd.Series) -> str:
    if "lower" not in row or "upper" not in row:
        return "intervalo no disponible"
    return f"[{_fmt(row['lower'])}, {_fmt(row['upper'])}]"


def _issue_from_result(result: AnalysisResult) -> list[DiagnosticIssue]:
    issues: list[DiagnosticIssue] = []
    estimability = result.estimability or {}
    missing = estimability.get("missing_cells", [])
    if missing:
        issues.append(
            DiagnosticIssue(
                "missing_cell",
                "blocker",
                "Faltan combinaciones del diseño; el contraste afectado deja de ser estimable.",
                ("interaction",),
                "Reponga la combinación o retire explícitamente el contraste no estimable.",
                {"missing_cells": missing},
            )
        )
    for term in estimability.get("non_estimable_terms", []):
        issues.append(
            DiagnosticIssue(
                "non_estimable_term",
                "blocker",
                f"El término {term!r} no es estimable.",
                (str(term),),
                "Agregue corridas que rompan la confusión antes de interpretarlo.",
                {"term": term},
            )
        )
    for warning in result.warnings:
        lowered = warning.lower()
        if "varies within" in lowered or "no randomization unit" in lowered:
            # A missing declaration is a limitation, while a declared unit
            # that is crossed is a direct independence problem.
            severity: Literal["warning", "blocker"] = (
                "blocker" if "varies within" in lowered else "warning"
            )
            issues.append(
                DiagnosticIssue(
                    "randomization_warning",
                    severity,
                    warning,
                    (),
                    "Declare the experimental unit and verify the assignment protocol.",
                    {},
                )
            )
    return issues


def _audit_issues(audit: AuditReport | FitAuditReport | None) -> list[DiagnosticIssue]:
    return [] if audit is None else list(audit.issues)


def _row_status(
    row: pd.Series, threshold: float | None, direction: str = "higher"
) -> str:
    interpretation = row.get("interpretation", pd.NA)
    estimate = float(row.get("estimate", np.nan))
    favorable = (
        direction == "target"
        or (direction == "higher" and estimate > 0)
        or (direction == "lower" and estimate < 0)
    )
    if pd.notna(interpretation) and interpretation != "not_assessed":
        if interpretation == "clear_practical_effect" and not favorable:
            return "no_clear_effect"
        return str(interpretation)
    lower = float(row.get("lower", np.nan))
    upper = float(row.get("upper", np.nan))
    clear = (
        np.isfinite(lower)
        and np.isfinite(upper)
        and (lower > 0 or upper < 0)
        and favorable
    )
    large = (
        threshold is not None and np.isfinite(estimate) and abs(estimate) >= threshold
    )
    if clear and large:
        return "clear_practical_effect"
    if clear:
        return "statistically_clear_but_small"
    if large:
        return "practically_large_but_inconclusive"
    return "no_clear_effect"


def _factor_label(row: pd.Series) -> str:
    factor = str(row.get("factor", "factor"))
    level1 = row.get("level1", "level 1")
    level2 = row.get("level2", "level 2")
    by = [
        f"{name[3:]}={row[name]}"
        for name in row.index
        if str(name).startswith("by_") and pd.notna(row[name])
    ]
    condition = f" cuando {', '.join(by)}" if by else ""
    return f"{factor}: {level1} frente a {level2}{condition}"


def _units(study: Any, measurement_unit: str | None) -> str:
    if measurement_unit:
        return f" {measurement_unit}"
    if study is not None:
        value = getattr(study, "measurement_unit", None)
        if value:
            return f" {value}"
    return ""


def interpret_analysis(
    result: AnalysisResult,
    *,
    audit: AuditReport | None = None,
    study: Any = None,
    rule: DecisionRule | None = None,
    candidate: Mapping[str, Any] | None = None,
    selection_on_same_data: bool = False,
    model_selected: bool = False,
    measurement_unit: str | None = None,
    sensitivity: pd.DataFrame | None = None,
) -> InterpretationResult:
    """Turn an :class:`AnalysisResult` into a traceable natural-language decision.

    A blocker prevents a confirmatory recommendation for the affected
    comparison.  It does not erase valid descriptive rows from the claims.
    Interactions are described through their simple effects when those rows
    exist, rather than through a misleading marginal average.
    """
    if not isinstance(result, AnalysisResult):
        raise TypeError("result must be an AnalysisResult")
    rule = rule or DecisionRule(
        minimum_effect=(getattr(study, "effect", None) if study is not None else None),
        direction=(
            getattr(study, "direction", "higher") if study is not None else "higher"
        ),
    )
    issues = _audit_issues(audit) + _issue_from_result(result)
    blockers = [item for item in issues if item.severity == "blocker"]
    limitations: list[str] = []
    claims: list[InterpretationClaim] = []
    unit_text = _units(study, measurement_unit)
    comparisons = result.comparisons.copy()
    practical: list[InterpretationClaim] = []
    if not comparisons.empty:
        for idx, row in comparisons.iterrows():
            factor = str(row.get("factor", "factor"))
            threshold = row.get("practical_difference", pd.NA)
            if pd.isna(threshold):
                threshold = rule.for_factor(factor)
            else:
                threshold = float(threshold)
            status = _row_status(row, threshold, rule.direction)
            estimate = float(row["estimate"]) if pd.notna(row.get("estimate")) else None
            lower = float(row["lower"]) if pd.notna(row.get("lower")) else None
            upper = float(row["upper"]) if pd.notna(row.get("upper")) else None
            label = _factor_label(row)
            message = (
                f"{label}: cambio {_fmt(estimate, signed=True)}{unit_text}, "
                f"intervalo {_interval(row)}."
            )
            if status == "clear_practical_effect":
                message += " El intervalo está separado de cero y supera el cambio mínimo útil."
            elif status == "statistically_clear_but_small":
                message += " El cambio es claro, pero no alcanza el cambio mínimo útil."
            elif status == "practically_large_but_inconclusive":
                message += " El tamaño podría ser útil, pero el intervalo todavía no descarta cero."
            else:
                message += " Este contraste no muestra evidencia concluyente de un cambio útil."
            claim = InterpretationClaim(
                (
                    "simple_effect"
                    if any(str(x).startswith("by_") for x in row.index)
                    else "effect"
                ),
                status,
                message,
                f"comparisons[{idx}]",
                estimate,
                lower,
                upper,
                (factor,),
            )
            claims.append(claim)
            if status == "clear_practical_effect":
                practical.append(claim)
    # Explicitly call out conditional effects. This is the important case in
    # which the marginal effect can be zero while the two simple effects are
    # +8 and -8.
    grouped: dict[str, pd.DataFrame] = {}
    for factor, group in (
        comparisons.groupby("factor", sort=False) if "factor" in comparisons else []
    ):
        grouped[str(factor)] = group
    for factor, group in grouped.items():
        by_columns = [
            c for c in group.columns if c.startswith("by_") and group[c].notna().any()
        ]
        if not by_columns or len(group) < 2:
            continue
        values = group["estimate"].to_numpy(float)
        if np.ptp(values) > 0:
            signs = " y ".join(_fmt(value, signed=True) + unit_text for value in values)
            marginal = float(np.mean(values))
            marginal_text = (
                f" El promedio marginal es {_fmt(marginal, signed=True)}{unit_text} y no resume estos cambios opuestos."
                if np.isclose(marginal, 0.0)
                else " El promedio marginal no resume estos cambios opuestos."
            )
            message = (
                f"El efecto de {factor} depende de "
                f"{', '.join(c[3:] for c in by_columns)}: los efectos condicionados son {signs}."
                + marginal_text
            )
            claims.append(
                InterpretationClaim(
                    "interaction",
                    "interaction_present",
                    message,
                    f"comparisons[factor={factor}]",
                    None,
                    None,
                    None,
                    (factor,),
                )
            )
    if blockers:
        for issue in blockers:
            claims.append(
                InterpretationClaim(
                    "limitation",
                    "blocked",
                    issue.message,
                    f"audit.{issue.code}",
                    affects=issue.affects,
                    limitation=issue.recommendation,
                )
            )
            limitations.append(issue.recommendation or issue.message)
    confused = [
        item
        for item in issues
        if item.code in {"non_estimable_term", "confounded_term", "aliasing"}
        and item.severity != "blocker"
    ]
    if confused:
        limitations.append(
            "Una interacción confundida necesita corridas adicionales antes de una decisión confirmatoria."
        )
    quality_review = [
        item
        for item in issues
        if item.code
        in {
            "influential_observation",
            "large_residual",
            "process_drift",
            "block_shift",
        }
    ]
    if quality_review:
        for issue in quality_review:
            claims.append(
                InterpretationClaim(
                    "diagnostic",
                    "review",
                    issue.message,
                    f"audit.{issue.code}",
                    affects=issue.affects,
                    limitation=issue.recommendation,
                )
            )
        limitations.append(
            "Hay mediciones o condiciones de proceso dudosas; deben revisarse antes de confirmar el efecto."
        )
    exploratory = bool(rule.exploratory or model_selected or selection_on_same_data)
    if exploratory:
        claims.append(
            InterpretationClaim(
                "limitation",
                "exploratory",
                "La selección de términos se hizo con los mismos datos; esta conclusión es exploratoria.",
                "model_selection",
            )
        )
        limitations.append(
            "La selección de términos y la evaluación usan los mismos datos."
        )
    if candidate is not None:
        label = ", ".join(f"{key}={value}" for key, value in candidate.items())
        claims.append(
            InterpretationClaim(
                "next_step",
                "confirm",
                f"La combinación candidata ({label}) se envía a una corrida de confirmación independiente.",
                "candidate",
                affects=tuple(candidate),
            )
        )
    if blockers:
        decision: Decision = "review_data"
        next_action = "Revisar la unidad experimental, las pérdidas o la estimabilidad antes de cerrar la comparación."
    elif quality_review:
        decision = "review_data"
        next_action = "Revisar el origen de la medición dudosa y comparar la sensibilidad sin excluirla automáticamente."
    elif confused:
        decision = "expand"
        next_action = (
            "Ampliar el diseño con corridas que separen la interacción confundida."
        )
    elif exploratory:
        decision = "exploratory"
        next_action = (
            "Reservar datos o ejecutar una corrida confirmatoria independiente."
        )
    elif practical:
        decision = "confirm"
        next_action = "Confirmar la combinación candidata en una unidad independiente."
    else:
        decision = "inconclusive"
        next_action = "Ampliar o repetir el experimento para distinguir un cambio útil de la incertidumbre."
    if not claims:
        claims.append(
            InterpretationClaim(
                "limitation",
                "no_result",
                "No hay contrastes interpretables en la tabla de resultados.",
                "analysis.comparisons",
            )
        )
    sentences = [
        claim.message
        for claim in claims
        if claim.kind != "limitation" or claim.status == "blocked"
    ]
    narrative = " ".join(sentences)
    return InterpretationResult(
        decision,
        narrative,
        tuple(claims),
        next_action,
        tuple(dict.fromkeys(limitations)),
        exploratory,
        pd.DataFrame() if sensitivity is None else sensitivity,
    )


def interpret_model(
    fit_result: FitResult,
    newdata: pd.DataFrame,
    *,
    level: float = 0.95,
    measurement_unit: str | None = None,
    audit: FitAuditReport | None = None,
) -> InterpretationResult:
    """Explain a fitted mean interval separately from a new-piece interval."""
    if not isinstance(fit_result, FitResult):
        raise TypeError("fit_result must be a FitResult")
    mean = predict_interval(fit_result, newdata, level, kind="confidence")
    prediction = predict_interval(fit_result, newdata, level, kind="prediction")
    unit = f" {measurement_unit}" if measurement_unit else ""
    claims: list[InterpretationClaim] = []
    for idx in range(len(newdata)):
        setting = ", ".join(f"{k}={v}" for k, v in newdata.iloc[idx].items())
        claims.append(
            InterpretationClaim(
                "mean_interval",
                "estimated_mean",
                f"En ({setting}), la media estimada es {_fmt(mean.loc[idx, 'fit'])}{unit} con IC del {level:.0%} {_interval(mean.loc[idx])}.",
                f"confidence_interval[{idx}]",
                float(mean.loc[idx, "fit"]),
                float(mean.loc[idx, "lower"]),
                float(mean.loc[idx, "upper"]),
            )
        )
        claims.append(
            InterpretationClaim(
                "prediction_interval",
                "new_unit",
                f"Para una pieza nueva en ({setting}), el intervalo de predicción del {level:.0%} es {_interval(prediction.loc[idx])}{unit}; es más amplio porque incluye la variación de una pieza individual.",
                f"prediction_interval[{idx}]",
                float(prediction.loc[idx, "fit"]),
                float(prediction.loc[idx, "lower"]),
                float(prediction.loc[idx, "upper"]),
            )
        )
    issues = _audit_issues(audit)
    limitations = tuple(i.recommendation for i in issues if i.recommendation)
    quality_codes = {
        "influential_observation",
        "large_residual",
        "process_drift",
        "block_shift",
    }
    has_review_issue = any(i.code in quality_codes for i in issues)
    decision: Decision = (
        "review_data"
        if any(i.severity == "blocker" for i in issues) or has_review_issue
        else "inconclusive"
    )
    next_action = (
        "Revisar la medición dudosa y comparar la sensibilidad antes de confirmar."
        if has_review_issue
        else "Use el intervalo de predicción para una pieza nueva, no el intervalo de la media."
    )
    return InterpretationResult(
        decision,
        " ".join(c.message for c in claims),
        tuple(claims),
        next_action,
        limitations,
    )


def diagnose_experiment(
    data: pd.DataFrame,
    response: str | None = None,
    factors: Sequence[str] | None = None,
    *,
    study: Any = None,
    rule: DecisionRule | None = None,
    candidate: Mapping[str, Any] | None = None,
    measurement_unit: str | None = None,
    **kwargs: Any,
) -> "ExperimentDiagnosis":
    """Recognize, audit, analyze and interpret an imported experiment."""
    from doe4all.audit import audit_experiment, recognize_design
    from doe4all.inference import analyze_experiment

    recognition = recognize_design(
        data,
        response,
        factors,
        study=study,
        unit=kwargs.get("unit"),
        experimental_unit=kwargs.get("experimental_unit"),
        block=kwargs.get("block"),
        whole_plot=kwargs.get("whole_plot"),
    )
    audit = audit_experiment(
        data,
        response,
        factors,
        study=study,
        **{
            k: v
            for k, v in kwargs.items()
            if k
            in {
                "randomized_by",
                "experimental_unit",
                "unit",
                "run",
                "block",
                "replicate",
                "whole_plot",
                "factor_types",
                "planned_design",
                "plan",
            }
        },
    )
    response_name = response or recognition.response
    if response_name is None:
        raise ValueError("response is required")
    analysis: AnalysisResult | None = None
    try:
        analysis = analyze_experiment(
            data,
            response_name,
            list(recognition.factors),
            **{
                k: v
                for k, v in kwargs.items()
                if k
                in {
                    "randomized_by",
                    "practical_difference",
                    "alpha",
                    "adjustment",
                    "typ",
                    "max_order",
                    "block",
                    "whole_plot",
                    "factor_types",
                    "planned_contrasts",
                    "family",
                    "covariates",
                    "random_effects",
                }
            },
        )
    except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
        audit = AuditReport(
            audit.design,
            audit.replication,
            audit.issues
            + (
                DiagnosticIssue(
                    "analysis_unavailable",
                    "blocker",
                    f"No se pudo ajustar el modelo: {exc}",
                    tuple(recognition.factors),
                    "Corrija la tabla o reduzca el modelo.",
                ),
            ),
            audit.excluded_rows,
            audit.estimability,
            audit.plan_comparison,
            audit.diagnostics,
            audit.blocked_contrasts,
        )
    interpretation = (
        interpret_analysis(
            analysis,
            audit=audit,
            study=study,
            rule=rule,
            candidate=candidate,
            measurement_unit=measurement_unit,
        )
        if analysis is not None
        else InterpretationResult(
            "review_data",
            "No se puede generar una conclusión porque el modelo no está disponible.",
            tuple(
                InterpretationClaim(
                    "limitation", "blocked", i.message, f"audit.{i.code}"
                )
                for i in audit.blockers
            ),
            "Revisar los datos y volver a ajustar el modelo.",
            tuple(i.recommendation for i in audit.blockers if i.recommendation),
        )
    )
    proposal = tuple(
        [item.name for item in recognition.alternatives]
        + [f"{item.severity}: {item.message}" for item in audit.issues]
    )
    return ExperimentDiagnosis(recognition, audit, analysis, interpretation, proposal)


@dataclass(frozen=True)
class ExperimentDiagnosis:
    recognition: Any
    audit: AuditReport
    analysis: AnalysisResult | None
    interpretation: InterpretationResult
    proposal: tuple[str, ...] = ()

    @property
    def decision(self) -> str:
        return self.interpretation.decision

    def summary(self) -> str:
        return self.interpretation.summary()

    def __str__(self) -> str:
        return self.summary()


# Spanish and concise aliases make the entry point discoverable without
# changing the established analysis API.
diagnose = diagnose_experiment
interpret = interpret_analysis
conclusion = interpret_analysis
