"""Reproducible reports for designed experiments.

The report layer consumes the existing audit, analysis and interpretation
objects.  It does not change the statistical calculation and it does not
import any exporter at package import time.  Markdown and HTML use only the
base runtime dependencies; PDF and Excel fail with a focused message when the
corresponding optional writer is not installed.
"""

from __future__ import annotations

import base64
import html
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from doe4all._validate import check_dataframe, require_columns
from doe4all.analysis import FitResult, check_assumptions, diagnostics, fit
from doe4all.audit import AuditReport, audit_experiment
from doe4all.inference import AnalysisResult, analyze_experiment
from doe4all.interpretation import InterpretationResult, interpret_analysis


def _table_markdown(table: pd.DataFrame, empty: str = "No data.") -> str:
    """Render a small DataFrame without requiring the ``tabulate`` package."""
    if table is None or table.empty:
        return empty
    frame = table.copy()
    if frame.index.name is not None or not isinstance(frame.index, pd.RangeIndex):
        frame = frame.reset_index()
    frame = frame.astype(object).where(pd.notna(frame), "")
    columns = [str(c) for c in frame.columns]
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


def _table_html(table: pd.DataFrame) -> str:
    if table is None or table.empty:
        return "<p>No data.</p>"
    return table.to_html(border=0, classes="report-table", justify="left")


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _default_formula(factors: Sequence[str]) -> str:
    names = list(factors)
    return " * ".join(names)


@dataclass
class ExperimentReport:
    """A report built from one data table and one set of statistical results.

    ``analysis``, ``audit`` and ``fit_result`` may be supplied when a caller
    already calculated them.  In that case the report reuses those objects,
    which keeps values, intervals, decisions and warnings identical across
    export formats.
    """

    data: pd.DataFrame
    response: str
    factors: tuple[str, ...]
    analysis: AnalysisResult | None = None
    audit: AuditReport | None = None
    fit_result: FitResult | None = None
    interpretation: InterpretationResult | None = None
    title: str = "Experiment report"
    question: str | None = None
    measurement_unit: str | None = None
    units: Mapping[str, str] = field(default_factory=dict)
    region: Mapping[str, tuple[float, float]] | None = None
    fixed: Mapping[str, Any] = field(default_factory=dict)
    candidate: Mapping[str, Any] | None = None
    dictionary: pd.DataFrame = field(default_factory=pd.DataFrame)
    simulated: bool | None = None
    seed: int | None = None
    provenance: str | None = None
    license: str | None = None
    _diagnostic_table: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)

    @property
    def warnings(self) -> tuple[str, ...]:
        """Warnings from the audit and analysis, in display order."""
        values: list[str] = []
        if self.audit is not None:
            values.extend(issue.message for issue in self.audit.issues)
        if self.analysis is not None:
            values.extend(self.analysis.warnings)
        return tuple(dict.fromkeys(str(value) for value in values))

    @property
    def quality(self) -> pd.DataFrame:
        """Structured data-quality findings for the warning sheet."""
        rows: list[dict[str, Any]] = []
        if self.audit is not None:
            rows.extend(issue.as_dict() for issue in self.audit.issues)
        if self.analysis is not None:
            rows.extend(
                {
                    "code": "analysis_warning",
                    "severity": "warning",
                    "message": message,
                    "affects": "",
                    "recommendation": "",
                    "evidence": "",
                }
                for message in self.analysis.warnings
            )
        if not rows:
            return pd.DataFrame(
                columns=[
                    "code",
                    "severity",
                    "message",
                    "affects",
                    "recommendation",
                    "evidence",
                ]
            )
        frame = pd.DataFrame(rows)
        for column in ("affects", "evidence"):
            if column in frame:
                frame[column] = frame[column].map(
                    lambda value: json.dumps(_jsonable(value), ensure_ascii=False)
                )
        return frame

    @property
    def design_table(self) -> pd.DataFrame:
        """Factors, observed levels, units and declared study region."""
        rows = []
        for factor in self.factors:
            values = self.data[factor].dropna().drop_duplicates().tolist()
            rows.append(
                {
                    "factor": factor,
                    "levels_observed": ", ".join(map(str, values)),
                    "n_levels": len(values),
                    "unit": self.units.get(factor, ""),
                    "region": self.region.get(factor, "") if self.region else "",
                    "fixed_value": self.fixed.get(factor, ""),
                }
            )
        return pd.DataFrame(rows)

    @property
    def model_table(self) -> pd.DataFrame:
        """Model formula and fit statistics."""
        if self.fit_result is None:
            return pd.DataFrame(
                columns=["formula", "r_squared", "adjusted_r_squared", "residual_df"]
            )
        return pd.DataFrame(
            [
                {
                    "formula": self.fit_result.formula,
                    "response": self.response,
                    "measurement_unit": self.measurement_unit or "",
                    "r_squared": self.fit_result.r_squared,
                    "adjusted_r_squared": self.fit_result.adj_r_squared,
                    "residual_df": self.fit_result.df_resid,
                }
            ]
        )

    @property
    def intervals(self) -> pd.DataFrame:
        """Mean and new-observation intervals at the report candidate."""
        if self.fit_result is None or self.fit_result.df_resid <= 0:
            return pd.DataFrame()
        from doe4all.analysis import predict_interval

        if self.candidate is not None:
            grid = pd.DataFrame([dict(self.candidate)])
        else:
            values: dict[str, Any] = {}
            for factor in self.factors:
                series = self.data[factor].dropna()
                values[factor] = (
                    float(series.mean())
                    if pd.api.types.is_numeric_dtype(series)
                    else series.iloc[0]
                )
            grid = pd.DataFrame([values])
        try:
            mean = predict_interval(self.fit_result, grid, kind="confidence")
            new = predict_interval(self.fit_result, grid, kind="prediction")
        except (KeyError, ValueError, np.linalg.LinAlgError):
            return pd.DataFrame()
        out = grid.copy()
        out["mean_fit"] = mean["fit"].to_numpy()
        out["mean_lower"] = mean["lower"].to_numpy()
        out["mean_upper"] = mean["upper"].to_numpy()
        out["new_observation_fit"] = new["fit"].to_numpy()
        out["new_observation_lower"] = new["lower"].to_numpy()
        out["new_observation_upper"] = new["upper"].to_numpy()
        out.attrs["interval_note"] = (
            "Mean confidence intervals exclude unit-to-unit noise; new-observation prediction intervals include it."
        )
        return out

    @property
    def tables(self) -> dict[str, pd.DataFrame]:
        """All tabular report content, suitable for Excel sheets."""
        tables: dict[str, pd.DataFrame] = {
            "data": self.data.copy(),
            "design": self.design_table,
            "quality": self.quality,
            "model": self.model_table,
            "intervals": self.intervals,
        }
        if self.analysis is not None:
            tables.update(
                {
                    "anova": self.analysis.anova.copy(),
                    "effects": self.analysis.effects.copy(),
                    "comparisons": self.analysis.comparisons.copy(),
                    "assumptions": self.analysis.assumptions.copy(),
                    "randomization": self.analysis.randomization.copy(),
                }
            )
            if self.analysis.lack_of_fit is not None:
                tables["lack_of_fit"] = self.analysis.lack_of_fit.copy()
        else:
            tables.update(
                {
                    "anova": pd.DataFrame(),
                    "effects": pd.DataFrame(),
                    "comparisons": pd.DataFrame(),
                    "assumptions": pd.DataFrame(),
                    "randomization": pd.DataFrame(),
                }
            )
        if not self.dictionary.empty:
            tables["dictionary"] = self.dictionary.copy()
        tables["warnings"] = pd.DataFrame({"warning": list(self.warnings)})
        return tables

    def _effects_for_plot(self) -> pd.Series:
        if (
            self.analysis is not None
            and not self.analysis.comparisons.empty
            and "estimate" in self.analysis.comparisons
        ):
            table = self.analysis.comparisons
            labels = table.get(
                "contrast_label", table.get("factor", table.index)
            ).astype(str)
            return pd.Series(table["estimate"].to_numpy(float), index=labels)
        if self.analysis is not None and "sum_sq" in self.analysis.effects:
            table = self.analysis.effects.drop(
                index=["Residual", "Total"], errors="ignore"
            )
            return table["sum_sq"]
        return pd.Series(dtype=float)

    def diagnostics_table(self) -> pd.DataFrame:
        """Return residual diagnostics with declared run metadata attached."""
        if not self._diagnostic_table.empty:
            return self._diagnostic_table.copy()
        if self.analysis is not None and not self.analysis.diagnostics.empty:
            return self.analysis.diagnostics.copy()
        return pd.DataFrame()

    def figure(self, kind: str, **kwargs: Any):
        """Create one report figure without changing statistical results.

        Supported kinds are ``pareto``, ``normal``, ``half_normal``,
        ``main_effects``, ``interaction``, ``residuals``, ``influence``,
        ``confounding`` and ``surface``/``contour``.
        """
        from doe4all import plots

        kind = kind.lower().replace("-", "_")
        effects = self._effects_for_plot()
        if kind == "pareto":
            return plots.pareto_plot(effects, ax=kwargs.pop("ax", None))
        if kind == "normal":
            return plots.normal_plot(effects, ax=kwargs.pop("ax", None))
        if kind in {"half_normal", "seminormal"}:
            return plots.half_normal_plot(effects, ax=kwargs.pop("ax", None))
        if kind in {"main", "main_effects"}:
            return plots.main_effects_plot(self.data, self.response, self.factors)
        if kind == "interaction":
            if len(self.factors) < 2:
                raise ValueError("an interaction plot needs at least two factors")
            return plots.interaction_plot(
                self.data,
                self.response,
                self.factors[0],
                self.factors[1],
                ax=kwargs.pop("ax", None),
            )
        if kind in {"residual", "residuals"}:
            table = self.diagnostics_table()
            if table.empty:
                if self.fit_result is None:
                    raise ValueError("residual plots need a fitted model")
                return plots.residual_plots(self.fit_result)
            return plots.residual_diagnostics_plot(
                table, order=kwargs.pop("order", None), block=kwargs.pop("block", None)
            )
        if kind == "influence":
            table = self.diagnostics_table()
            if table.empty:
                raise ValueError("influence plots need residual diagnostics")
            return plots.influence_plot(
                table,
                ax=kwargs.pop("ax", None),
                threshold=kwargs.pop("threshold", None),
            )
        if kind in {"confounding", "alias"}:
            aliases = kwargs.pop("alias_structure", kwargs.pop("aliases", None))
            if aliases is None:
                raise ValueError("confounding plots need alias_structure")
            return plots.confounding_map(aliases, ax=kwargs.pop("ax", None))
        if kind in {"surface", "response_surface", "contour"}:
            if self.fit_result is None or len(self.factors) < 2:
                raise ValueError(
                    "response surfaces need a fitted model and two factors"
                )
            options = {
                "fixed": kwargs.pop("fixed", self.fixed),
                "units": kwargs.pop("units", self.units),
                "region": kwargs.pop("region", self.region),
            }
            options.update(kwargs)
            if kind == "contour":
                return plots.contour_plot(
                    self.fit_result, self.factors[0], self.factors[1], **options
                )
            return plots.response_surface_plot(
                self.fit_result, self.factors[0], self.factors[1], **options
            )
        raise ValueError(f"unknown report figure kind {kind!r}")

    def _figure_kinds(self) -> list[str]:
        kinds = ["pareto", "normal", "half_normal", "main_effects"]
        if len(self.factors) >= 2:
            kinds.append("interaction")
        if not self.diagnostics_table().empty or self.fit_result is not None:
            kinds.extend(["residuals", "influence"])
        if self.fit_result is not None and len(self.factors) >= 2:
            kinds.append("contour")
        return kinds

    def to_markdown(self, path: str | Path | None = None) -> str:
        """Render the report as Markdown, optionally writing ``path``."""
        lines = [f"# {self.title}", ""]
        if self.question:
            lines += [f"**Question:** {self.question}", ""]
        lines += ["## Design", _table_markdown(self.design_table), ""]
        lines += [
            "## Data quality",
            f"Rows: {len(self.data)}. Response: `{self.response}`.",
            _table_markdown(self.quality),
            "",
        ]
        lines += ["## Model", _table_markdown(self.model_table), ""]
        if self.analysis is not None:
            lines += ["## ANOVA", _table_markdown(self.analysis.anova), ""]
            lines += [
                "## Effects and interactions",
                _table_markdown(self.analysis.effects),
                "",
            ]
            lines += ["## Comparisons", _table_markdown(self.analysis.comparisons), ""]
            lines += ["## Assumptions", _table_markdown(self.analysis.assumptions), ""]
        if not self.intervals.empty:
            lines += [
                "## Mean and new-observation intervals",
                _table_markdown(self.intervals),
                "",
            ]
            lines += [f"> {self.intervals.attrs.get('interval_note', '')}", ""]
        lines += [
            "## Interpretation",
            (
                self.interpretation.narrative
                if self.interpretation
                else "No interpretation supplied."
            ),
            "",
        ]
        if self.interpretation and self.interpretation.next_action:
            lines += ["## Next trial", self.interpretation.next_action, ""]
        lines += [
            "## Warnings",
            "\n".join(f"- {warning}" for warning in self.warnings) or "No warnings.",
            "",
        ]
        text = "\n".join(lines).rstrip() + "\n"
        if path is not None:
            target = Path(path)
            target.write_text(text, encoding="utf-8")
        return text

    def _figure_png(self, kind: str, **kwargs: Any) -> bytes:
        try:
            obj = self.figure(kind, **kwargs)
        except (ImportError, ValueError, KeyError, np.linalg.LinAlgError):
            return b""
        figure = obj.figure if hasattr(obj, "figure") else obj
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
        try:
            import matplotlib.pyplot as plt

            plt.close(figure)
        except ImportError:
            pass
        return buffer.getvalue()

    def _interactive_explorer_html(self) -> str:
        """Return a dependency-free two-factor prediction explorer."""
        if self.fit_result is None or len(self.factors) < 2:
            return ""
        x, y = self.factors[:2]
        if not pd.api.types.is_numeric_dtype(
            self.data[x]
        ) or not pd.api.types.is_numeric_dtype(self.data[y]):
            return ""
        from doe4all.analysis import predict

        def bounds(name: str) -> tuple[float, float]:
            values = self.region.get(name) if self.region else None
            if values is None:
                return float(self.data[name].min()), float(self.data[name].max())
            return float(values[0]), float(values[1])

        xlo, xhi = bounds(x)
        ylo, yhi = bounds(y)
        xvalues = np.linspace(xlo, xhi, 21)
        yvalues = np.linspace(ylo, yhi, 21)
        grid = pd.DataFrame(
            {x: np.repeat(xvalues, len(yvalues)), y: np.tile(yvalues, len(xvalues))}
        )
        for column in self.fit_result.data.columns:
            if column in (x, y, self.response):
                continue
            if pd.api.types.is_numeric_dtype(self.fit_result.data[column]):
                grid[column] = self.fixed.get(column, 0.0)
            else:
                grid[column] = self.fit_result.data[column].dropna().iloc[0]
        try:
            predictions = predict(self.fit_result, grid).reshape(
                len(xvalues), len(yvalues)
            )
        except (KeyError, ValueError, np.linalg.LinAlgError):
            return ""
        payload = {
            "x_name": x,
            "y_name": y,
            "x": xvalues.tolist(),
            "y": yvalues.tolist(),
            "z": predictions.tolist(),
            "x_unit": self.units.get(x, ""),
            "y_unit": self.units.get(y, ""),
            "response": self.response,
            "response_unit": self.measurement_unit or self.units.get(self.response, ""),
        }
        context = "Fixed values: " + (
            ", ".join(f"{key}={value}" for key, value in self.fixed.items()) or "none"
        )
        region_text = f"Region: {x}=[{xlo:g}, {xhi:g}], {y}=[{ylo:g}, {yhi:g}]"
        return f"""<section id='surface-explorer' data-interactive='true'>
<h2>Interactive factor explorer</h2>
<p>{html.escape(context)}. {html.escape(region_text)}.</p>
<label>{html.escape(x)} <input id='report-x' type='range' min='0' max='20' value='10' step='1'></label>
<label>{html.escape(y)} <input id='report-y' type='range' min='0' max='20' value='10' step='1'></label>
<p id='report-prediction'></p>
<script>
(function() {{
  const p = {json.dumps(payload, ensure_ascii=False)};
  const xi = document.getElementById('report-x');
  const yi = document.getElementById('report-y');
  const out = document.getElementById('report-prediction');
  function update() {{
    const i = Number(xi.value), j = Number(yi.value);
    const xu = p.x_unit ? ' (' + p.x_unit + ')' : '';
    const yu = p.y_unit ? ' (' + p.y_unit + ')' : '';
    const ru = p.response_unit ? ' ' + p.response_unit : '';
    out.textContent = p.x_name + '=' + p.x[i].toPrecision(5) + xu + ', ' + p.y_name + '=' + p.y[j].toPrecision(5) + yu + ' → predicted ' + p.response + '=' + p.z[i][j].toPrecision(5) + ru;
  }}
  xi.addEventListener('input', update); yi.addEventListener('input', update); update();
}})();
</script></section>"""

    def to_html(
        self, path: str | Path | None = None, *, interactive: bool = True
    ) -> str:
        """Render a self-contained HTML report with collapsible data and figures.

        The HTML controls are dependency-free.  They keep the data and context
        next to each static figure, so a view remains interpretable when saved
        or printed.
        """
        sections = [
            "<!doctype html><html><head><meta charset='utf-8'>",
            f"<title>{html.escape(self.title)}</title>",
            """<style>
body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}
.report-table{border-collapse:collapse;margin:1rem 0;max-width:100%;overflow:auto}.report-table td,.report-table th{border:1px solid #ccc;padding:.3rem .5rem;text-align:left}
figure{margin:1.5rem 0}figure img{max-width:100%;height:auto}figcaption{font-size:.9rem;color:#555}.warning{border-left:4px solid #c33;padding:.4rem 1rem;background:#fff4f4}
</style></head><body>""",
            f"<h1>{html.escape(self.title)}</h1>",
        ]
        if self.question:
            sections.append(
                f"<p><strong>Question:</strong> {html.escape(self.question)}</p>"
            )
        for heading, table in (
            ("Design", self.design_table),
            ("Data quality", self.quality),
            ("Model", self.model_table),
        ):
            sections.append(
                f"<details open><summary><h2 style='display:inline'>{heading}</h2></summary>{_table_html(table)}</details>"
            )
        if self.analysis is not None:
            for heading, table in (
                ("ANOVA", self.analysis.anova),
                ("Effects and interactions", self.analysis.effects),
                ("Comparisons", self.analysis.comparisons),
                ("Assumptions", self.analysis.assumptions),
            ):
                sections.append(
                    f"<details open><summary><h2 style='display:inline'>{heading}</h2></summary>{_table_html(table)}</details>"
                )
        if not self.intervals.empty:
            note = html.escape(self.intervals.attrs.get("interval_note", ""))
            sections.append(
                f"<details open><summary><h2 style='display:inline'>Mean and new-observation intervals</h2></summary>{_table_html(self.intervals)}<p>{note}</p></details>"
            )
        interpretation = (
            self.interpretation.narrative
            if self.interpretation
            else "No interpretation supplied."
        )
        sections.append(
            f"<section><h2>Interpretation</h2><p>{html.escape(interpretation)}</p></section>"
        )
        if self.interpretation and self.interpretation.next_action:
            sections.append(
                f"<section><h2>Next trial</h2><p>{html.escape(self.interpretation.next_action)}</p></section>"
            )
        warning_html = (
            "".join(
                f"<p class='warning'>{html.escape(warning)}</p>"
                for warning in self.warnings
            )
            or "<p>No warnings.</p>"
        )
        sections.append(f"<section><h2>Warnings</h2>{warning_html}</section>")
        sections.append("<section><h2>Figures</h2>")
        for kind in self._figure_kinds():
            png = self._figure_png(kind)
            if not png:
                continue
            encoded = base64.b64encode(png).decode("ascii")
            context = {
                "units": _jsonable(self.units),
                "fixed": _jsonable(self.fixed),
                "region": _jsonable(self.region),
            }
            controls = (
                "<details><summary>Show data context</summary><pre>"
                + html.escape(json.dumps(context, indent=2, ensure_ascii=False))
                + "</pre></details>"
                if interactive
                else ""
            )
            sections.append(
                f"<figure data-figure-kind='{html.escape(kind)}'><img alt='{html.escape(kind)}' src='data:image/png;base64,{encoded}'/><figcaption>{html.escape(kind)}. Units, fixed values and region are included in the figure where applicable.</figcaption>{controls}</figure>"
            )
        if interactive:
            explorer = self._interactive_explorer_html()
            if explorer:
                sections.append(explorer)
        sections.append("</section></body></html>")
        text = "\n".join(sections)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_excel(self, path: str | Path) -> Path:
        """Write data, results and warnings to independent Excel sheets."""
        target = Path(path)
        try:
            with pd.ExcelWriter(target) as writer:
                for name, table in self.tables.items():
                    sheet = name[:31]
                    table.to_excel(writer, sheet_name=sheet, index=True)
        except ImportError as exc:
            raise ImportError(
                "Excel export requires an optional writer such as openpyxl or xlsxwriter"
            ) from exc
        return target

    def to_pdf(self, path: str | Path) -> Path:
        """Write a static PDF with the report text and report figures."""
        target = Path(path)
        try:
            import matplotlib.pyplot as plt
            from matplotlib.backends.backend_pdf import PdfPages
        except ImportError as exc:
            raise ImportError(
                "PDF export requires matplotlib; install doe4all[plots]"
            ) from exc
        with PdfPages(target) as pdf:
            page = plt.figure(figsize=(11.7, 8.3))
            page.text(0.05, 0.95, self.title, fontsize=18, weight="bold", va="top")
            body = self.to_markdown().replace("# ", "").replace("## ", "\n")
            page.text(
                0.05,
                0.89,
                body[:7000],
                family="monospace",
                fontsize=7,
                va="top",
                wrap=True,
            )
            pdf.savefig(page, bbox_inches="tight")
            plt.close(page)
            for kind in self._figure_kinds():
                try:
                    obj = self.figure(kind)
                except (ValueError, KeyError, np.linalg.LinAlgError):
                    continue
                figure = obj.figure if hasattr(obj, "figure") else obj
                pdf.savefig(figure, bbox_inches="tight")
                plt.close(figure)
        return target

    # Short aliases make the object convenient in notebooks.
    markdown = to_markdown
    html = to_html
    excel = to_excel
    pdf = to_pdf


Report = ExperimentReport


def build_report(
    data: pd.DataFrame,
    response: str,
    factors: Sequence[str],
    *,
    title: str = "Experiment report",
    question: str | None = None,
    study: Any = None,
    analysis: AnalysisResult | None = None,
    audit: AuditReport | None = None,
    fit_result: FitResult | None = None,
    interpretation: InterpretationResult | None = None,
    formula: str | None = None,
    measurement_unit: str | None = None,
    units: Mapping[str, str] | None = None,
    region: Mapping[str, tuple[float, float]] | None = None,
    fixed: Mapping[str, Any] | None = None,
    candidate: Mapping[str, Any] | None = None,
    practical_difference: float | Mapping[str, float] | None = None,
    randomized_by: Mapping[str, str] | None = None,
    unit: str | None = None,
    run: str | None = None,
    order: str | None = None,
    block: str | None = None,
    max_order: int = 2,
    typ: int = 3,
    factor_types: Mapping[str, str] | None = None,
    **analysis_kwargs: Any,
) -> ExperimentReport:
    """Build a report while reusing supplied or newly computed results.

    The function performs no export.  This makes the statistical analysis
    usable in a minimal installation and lets callers choose Markdown, HTML,
    PDF or Excel later without recalculating anything.
    """
    check_dataframe("data", data)
    names = tuple(factors)
    require_columns(data, [response, *names])
    if not names:
        raise ValueError("factors must contain at least one factor")
    if audit is None:
        audit = audit_experiment(
            data,
            response,
            names,
            study=study,
            randomized_by=randomized_by,
            unit=unit,
            run=run,
            block=block,
        )
    if analysis is None:
        kwargs = dict(analysis_kwargs)
        analysis = analyze_experiment(
            data,
            response,
            names,
            randomized_by=randomized_by,
            practical_difference=practical_difference,
            max_order=max_order,
            typ=typ,
            block=block,
            factor_types=factor_types,
            **kwargs,
        )
    if fit_result is None:
        formula = formula or _default_formula(names)
        try:
            fit_result = fit(data, response, formula)
        except (KeyError, ValueError, np.linalg.LinAlgError):
            fit_result = None
    if interpretation is None and analysis is not None:
        interpretation = interpret_analysis(
            analysis,
            audit=audit,
            study=study,
            measurement_unit=measurement_unit,
        )
    diag = pd.DataFrame()
    if analysis is not None and not analysis.diagnostics.empty:
        diag = analysis.diagnostics.copy()
    elif fit_result is not None:
        diag = diagnostics(fit_result)
    if len(diag) == len(data):
        for name in (run, order, block):
            if name and name in data and name not in diag:
                diag[name] = data[name].to_numpy()
    if measurement_unit is None and study is not None:
        measurement_unit = getattr(study, "measurement_unit", None)
    return ExperimentReport(
        data=data.copy(),
        response=response,
        factors=names,
        analysis=analysis,
        audit=audit,
        fit_result=fit_result,
        interpretation=interpretation,
        title=title,
        question=question
        or (getattr(study, "question", None) if study is not None else None),
        measurement_unit=measurement_unit,
        units={} if units is None else dict(units),
        region=region,
        fixed={} if fixed is None else dict(fixed),
        candidate=candidate,
        simulated=getattr(study, "simulated", None) if study is not None else None,
        seed=getattr(study, "seed", None) if study is not None else None,
        provenance=getattr(study, "provenance", None) if study is not None else None,
        license=getattr(study, "license", None) if study is not None else None,
        _diagnostic_table=diag,
    )


def export_report(
    report: ExperimentReport, path: str | Path, format: str | None = None, **kwargs: Any
) -> Path | str:
    """Export a report using the format inferred from ``path`` or ``format``."""
    if not isinstance(report, ExperimentReport):
        raise TypeError("report must be an ExperimentReport")
    target = Path(path)
    kind = (format or target.suffix.lstrip(".")).lower()
    if kind in {"md", "markdown"}:
        report.to_markdown(target)
        return target
    if kind in {"html", "htm"}:
        report.to_html(target, **kwargs)
        return target
    if kind in {"xlsx", "xls", "excel"}:
        return report.to_excel(target)
    if kind == "pdf":
        return report.to_pdf(target)
    raise ValueError("format must be markdown, html, pdf or excel")


# A name useful for callers that prefer an imperative spelling.
create_report = build_report

__all__ = [
    "ExperimentReport",
    "Report",
    "build_report",
    "create_report",
    "export_report",
]
