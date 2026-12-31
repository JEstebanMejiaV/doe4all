"""Planning reports and decisions."""

from __future__ import annotations

import base64
import html
import io
import textwrap
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from doe4all.economics import PlanComparison
from doe4all.interpretation import Decision, InterpretationClaim, InterpretationResult
from doe4all.report import _table_html, _table_markdown


def interpret_planning(comparison: PlanComparison) -> InterpretationResult:
    """Explain affordability, missed detections and sensitivity before committing."""
    a = comparison.assumptions
    choices = comparison.feasible.sort_values("total_cost")
    target = a["target_power"]
    decision: Decision = "expand"
    limits = [
        "El dimensionamiento analítico supone errores normales y ausencia de pérdidas."
    ]
    claims = []
    sim = comparison.simulations
    if choices.empty:
        text = "Ningún plan cabe en el presupuesto."
    else:
        passing = choices[choices.meets_target]
        best = (
            passing.iloc[0]
            if len(passing)
            else choices.loc[choices.analytical_power.idxmax()]
        )
        p = best.analytical_power
        text = (
            f"Con {int(best.runs)} ensayos y coste {best.total_cost:g}, la potencia para una mejora "
            f"de {a['minimum_effect']:g} es {p:.2%}. El riesgo de no detectarla es {1-p:.2%}."
        )
        claims.append(
            InterpretationClaim("power", "estimated", text, "plans", estimate=float(p))
        )
        if len(passing):
            decision = "inconclusive"
        if sim.empty:
            limits.append("Falta la validación por simulación.")
        else:
            sim = sim[sim.runs == best.runs]
            null = sim.loc[sim.scenario == "null"].iloc[0]
            stress = sim[sim.scenario != "null"]
            weak = stress[stress.mc_low < target]
            if len(weak):
                limits.append(
                    "El límite inferior de potencia queda por debajo del objetivo en "
                    + ", ".join(weak.scenario)
                    + "."
                )
            if (
                sim.n_failed.sum()
                or sim.rejection_rate.isna().any()
                or null.mc_low > a["alpha"]
            ):
                decision = "review_data"
                limits.append(
                    "Hay pruebas fallidas o exceso de falsos positivos. Revise los supuestos."
                )
            elif len(passing) and weak.empty:
                decision = "confirm"
            if (
                "expected_net_benefit" in stress
                and (stress.expected_net_benefit < 0).any()
            ):
                limits.append(
                    "El beneficio neto esperado es negativo en algún escenario."
                )
                if decision == "confirm":
                    decision = "inconclusive"
    actions = {
        "confirm": "Confirmar los supuestos antes de reservar recursos.",
        "review_data": "Revisar la asignación, las pérdidas y el análisis de cierre.",
        "expand": "Comparar más unidades o reducir la variación.",
        "inconclusive": "Validar los escenarios y la rentabilidad antes de ejecutar.",
    }
    action = actions[decision]
    if comparison.required_runs is not None and comparison.required_cost is not None:
        action += (
            f" Para alcanzar {target:.0%} en el escenario base se requieren {comparison.required_runs} ensayos, "
            f"coste {comparison.required_cost:g} y presupuesto adicional {comparison.additional_budget:g}."
        )
    else:
        limits.append("El tamaño requerido supera el límite de búsqueda.")
    return InterpretationResult(
        decision, text, tuple(claims), action, tuple(limits), sensitivity=sim.copy()
    )


@dataclass(frozen=True, eq=False)
class PlanningReport:
    """One planning snapshot for text, HTML, PDF and Excel export."""

    title: str
    interpretation: InterpretationResult
    tables: dict[str, pd.DataFrame]
    budget: float
    target: float

    def figure(self):
        """Plot analytical power, spending limit and required power."""
        from doe4all.plots import _plt

        plt = _plt()
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        plans = self.tables["Plans"].sort_values("total_cost")
        ax.plot(plans.total_cost, plans.analytical_power, "o-", label="Potencia")
        ax.axhline(self.target, ls="--", color="teal", label="Objetivo")
        ax.axvline(self.budget, ls=":", color="firebrick", label="Presupuesto")
        ax.set(xlabel="Coste", ylabel="Potencia", ylim=(0, 1.02))
        ax.legend()
        return fig

    def to_markdown(self, path: str | Path | None = None) -> str:
        """Render the decision and all tables as Markdown."""
        sections = [f"# {self.title}", self.interpretation.summary()]
        sections.extend(
            f"## {name}\n\n{_table_markdown(table)}"
            for name, table in self.tables.items()
        )
        result = "\n\n".join(sections)
        if path is not None:
            Path(path).write_text(result, encoding="utf8")
        return result

    def to_html(self, path: str | Path | None = None) -> str:
        """Render standalone HTML, embedding the plot if matplotlib is available."""
        title = html.escape(self.title)
        body = [
            "<!doctype html><html lang='es'><meta charset='utf-8'>",
            f"<title>{title}</title>",
            "<style>body{font:16px system-ui;margin:4%;color:#153548}td,th{padding:.45em;border-bottom:1px solid #ddd}section{overflow:auto}img{max-width:100%}p{white-space:pre-line}</style>",
            f"<h1>{title}</h1><p>{html.escape(self.interpretation.summary())}</p>",
        ]
        try:
            fig = self.figure()
        except ImportError:
            fig = None
        if fig is not None:
            from matplotlib import pyplot as plt

            with io.BytesIO() as buffer:
                fig.savefig(buffer, format="png")
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            plt.close(fig)
            body.append(
                f"<img alt='Potencia y coste' src='data:image/png;base64,{encoded}'>"
            )
        for name, table in self.tables.items():
            body.append(
                f"<section><h2>{html.escape(name)}</h2>{_table_html(table)}</section>"
            )
        result = "".join(body) + "</html>"
        if path is not None:
            Path(path).write_text(result, encoding="utf8")
        return result

    def to_excel(self, path: str | Path) -> Path:
        """Export each planning table to its own worksheet."""
        try:
            with pd.ExcelWriter(path) as writer:
                for name, data in self.tables.items():
                    data.to_excel(writer, sheet_name=name, index=False)
        except ImportError as exc:
            raise ImportError("Excel requires openpyxl or xlsxwriter") from exc
        return Path(path)

    def to_pdf(self, path: str | Path) -> Path:
        """Write a paginated static report including the power curve."""
        from doe4all.plots import _plt

        plt = _plt()
        from matplotlib.backends.backend_pdf import PdfPages

        lines = textwrap.wrap(self.title, 100) + [""]
        for name, table in self.tables.items():
            lines.extend(["", name.upper()])
            for i, row in enumerate(table.to_dict("records"), 1):
                lines.extend(
                    textwrap.wrap(
                        f"{i}. " + " | ".join(f"{k} = {v}" for k, v in row.items()), 105
                    )
                )
        with PdfPages(path) as pdf:
            for start in range(0, len(lines), 60):
                fig = plt.figure(figsize=(8.3, 11.7))
                fig.text(
                    0.05,
                    0.95,
                    "\n".join(lines[start : start + 60]),
                    va="top",
                    family="monospace",
                    fontsize=8,
                    parse_math=False,
                )
                pdf.savefig(fig)
                plt.close(fig)
                if start == 0:
                    plot = self.figure()
                    pdf.savefig(plot)
                    plt.close(plot)
        return Path(path)


def create_planning_report(
    comparison: PlanComparison, *, title: str = "Planificación experimental"
) -> PlanningReport:
    """Freeze the comparison without rerunning simulations."""
    decision = interpret_planning(comparison)
    a = comparison.assumptions
    assumptions = pd.json_normalize(a).T.reset_index()
    assumptions.columns = ["parameter", "value"]
    assumptions["value"] = assumptions.value.map(str)
    tables = {
        "Decision": pd.DataFrame(
            [{"decision": decision.decision, "summary": decision.summary()}]
        ),
        "Assumptions": assumptions,
        "Plans": comparison.plans.copy(),
        "Sensitivity": comparison.simulations.copy(),
    }
    return PlanningReport(title, decision, tables, a["budget"], a["target_power"])
