import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import pandas as pd

import doe4all as doe
from doe4all import plots


def test_report_reuses_twelve_run_results_and_keeps_interval_kinds_distinct(tmp_path):
    case = doe.case_study("process")
    report = doe.build_report(
        case.data,
        case.response,
        case.factors,
        title="Twelve-run process",
        measurement_unit="MPa",
        units=case.units,
        region={"temperature": (140, 190), "pressure": (5, 25)},
        unit="part",
        run="run",
        order="run",
        practical_difference=5,
    )
    assert isinstance(report, doe.ExperimentReport)
    assert doe.Report is doe.ExperimentReport
    assert doe.create_report is doe.build_report
    assert callable(doe.export_report)
    assert (
        "+" in report.interpretation.narrative
        or "cambio" in report.interpretation.narrative
    )
    assert (
        report.intervals.loc[0, "new_observation_upper"]
        > report.intervals.loc[0, "mean_upper"]
    )
    assert "mean_lower" in report.tables["intervals"]
    assert "new_observation_lower" in report.tables["intervals"]
    markdown = report.to_markdown(tmp_path / "report.md")
    html = report.to_html(tmp_path / "report.html")
    assert "ANOVA" in markdown and "Warnings" in markdown
    assert "data-figure-kind" in html and "fixed" in html and "MPa" in html
    assert "surface-explorer" in html and "type='range'" in html
    assert (tmp_path / "report.md").is_file()
    assert (tmp_path / "report.html").is_file()


def test_report_exporters_are_independent(tmp_path):
    case = doe.case_study("process")
    report = doe.build_report(case.data, case.response, case.factors, unit="part")
    # Building and rendering Markdown does not need any exporter package.
    assert doe.export_report(report, tmp_path / "report.md").name == "report.md"
    assert doe.export_report(report, tmp_path / "report.html").name == "report.html"
    assert doe.export_report(report, tmp_path / "report.pdf").name == "report.pdf"
    try:
        result = doe.export_report(report, tmp_path / "report.xlsx")
    except ImportError:
        result = None
    assert result is None or result.name == "report.xlsx"


def test_report_figures_cover_context_and_confounds():
    case = doe.case_study("process")
    fitted = doe.fit(case.data, "strength", "temperature * pressure")
    ax = plots.contour_plot(
        fitted,
        "temperature",
        "pressure",
        units=case.units,
        fixed={"temperature": 165},
        region={"temperature": (140, 190), "pressure": (5, 25)},
    )
    assert "temperature (" in ax.get_xlabel()
    assert "region" in ax.get_title()
    assert plots.confounding_map({"A": ["A", "B:C"], "B": ["B", "A:C"]}) is not None
    assert (
        plots.response_surface_plot(fitted, "temperature", "pressure", units=case.units)
        is not None
    )


def test_data_library_documents_simulation_and_real_provenance():
    assert "process" in doe.list_cases()
    assert "field" in doe.list_cases()
    assert "digital_product" in doe.list_cases()
    assert "iris_real" in doe.list_cases()
    table = doe.load_case("process")
    assert isinstance(table, pd.DataFrame) and len(table) == 12
    metadata = doe.case_metadata("process")
    assert metadata["simulated"] is True and metadata["seed"] == 1
    real = doe.case_study("iris_real")
    assert isinstance(real, doe.CaseStudy)
    assert real.metadata["simulated"] is False
    assert real.license and real.source_url
    assert set(doe.case_dictionary("process")["column"]) == set(table.columns)
