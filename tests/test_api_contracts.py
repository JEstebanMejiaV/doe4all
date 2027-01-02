"""Public import, compatibility and serialization contracts."""

from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd
import pytest

import doe4all as doe
from doe4all import data, report

_ALIAS_CASES = (
    ("doe4all.ab", "ABSpec", "ABTestSpec"),
    ("doe4all.ab", "ABResult", "ABAnalysis"),
    ("doe4all.ab", "plan_test", "plan_ab_test"),
    ("doe4all.ab", "assign", "assign_variants"),
    ("doe4all.ab", "attach_exposure", "record_exposure"),
    ("doe4all.ab", "attach_outcomes", "record_outcomes"),
    ("doe4all.ab", "analyze", "analyze_ab_test"),
    ("doe4all.ab", "run_aa_test", "aa_test"),
    ("doe4all.audit", "ExperimentAudit", "AuditReport"),
    ("doe4all.audit", "diagnose_design", "recognize_design"),
    ("doe4all.audit", "experiment_audit", "audit_experiment"),
    ("doe4all.causal", "DIDResult", "StaggeredDIDResult"),
    ("doe4all.causal", "analyze_staggered_did", "staggered_did"),
    ("doe4all.causal", "did_staggered", "staggered_did"),
    ("doe4all.causal", "plot_event_study", "plot_staggered_did"),
    ("doe4all.causal", "validate_did_panel", "validate_panel"),
    ("doe4all.interpretation", "diagnose", "diagnose_experiment"),
    ("doe4all.interpretation", "interpret", "interpret_analysis"),
    ("doe4all.interpretation", "conclusion", "interpret_analysis"),
    ("doe4all.plots", "residual_diagnostic_plot", "residual_diagnostics_plot"),
    ("doe4all.plots", "complete_residual_plots", "residual_diagnostics_plot"),
    ("doe4all.plots", "confounding_plot", "confounding_map"),
    ("doe4all.plots", "confounding_terms_plot", "confounding_map"),
    ("doe4all.plots", "surface_plot", "response_surface_plot"),
    ("doe4all.plots", "response_surface", "response_surface_plot"),
    ("doe4all.plots", "normal_probability_plot", "normal_plot"),
    ("doe4all.plots", "semi_normal_plot", "half_normal_plot"),
    ("doe4all.report", "Report", "ExperimentReport"),
    ("doe4all.report", "create_report", "build_report"),
)


@pytest.mark.parametrize("module_name, alias, canonical", _ALIAS_CASES)
def test_aliases_resolve_to_the_canonical_object(
    module_name: str, alias: str, canonical: str
) -> None:
    module = importlib.import_module(module_name)
    assert getattr(module, alias) is getattr(module, canonical)


def test_compatibility_modules_reexport_canonical_public_objects() -> None:
    cases = importlib.import_module("doe4all.cases")
    reporting = importlib.import_module("doe4all.reporting")

    assert cases.__all__ == data.__all__
    for name in data.__all__:
        assert getattr(cases, name) is getattr(data, name)

    assert reporting.__all__ == report.__all__
    for name in report.__all__:
        assert getattr(reporting, name) is getattr(report, name)

    assert doe.case_study is data.case_study
    assert doe.build_report is report.build_report


def test_report_export_method_aliases_are_identity_preserving() -> None:
    for alias, canonical in (
        ("markdown", "to_markdown"),
        ("html", "to_html"),
        ("excel", "to_excel"),
        ("pdf", "to_pdf"),
    ):
        assert getattr(report.ExperimentReport, alias) is getattr(
            report.ExperimentReport, canonical
        )


def test_personal_facade_exposes_only_the_four_beginner_functions() -> None:
    import doe4all.personal as personal

    assert personal.__all__ == [
        "compare_before_after",
        "compare_options",
        "compare_settings",
        "how_many_trials",
    ]
    assert personal.compare_options.__module__ == "doe4all.personal.simple"
    assert not hasattr(personal, "Plan")


def test_case_study_serialization_preserves_documented_fields() -> None:
    payload = data.case_study("process").to_dict()

    assert set(payload) == {
        "name",
        "domain",
        "description",
        "response",
        "factors",
        "units",
        "provenance",
        "license",
        "expected_result",
        "simulated",
        "seed",
        "source_url",
        "n_rows",
        "dictionary",
    }
    assert payload["name"] == "process"
    assert payload["n_rows"] == 12
    assert {row["column"] for row in payload["dictionary"]} == {
        "run",
        "part",
        "temperature",
        "pressure",
        "replicate",
        "strength",
    }


def test_personal_plan_serialization_preserves_csv_schema(tmp_path: Path) -> None:
    from doe4all.personal.plans import load_plan, plan_comparison

    plan = plan_comparison(["tea", "coffee"], times=2, seed=1).record([5, 7, 6, 8])
    path = plan.save(tmp_path / "plan.csv")

    assert path.read_text(encoding="utf-8").splitlines()[0] == "trial,option,result"
    loaded = load_plan(path)
    assert list(loaded.run_sheet.columns) == ["trial", "option", "result"]
    pd.testing.assert_frame_equal(
        loaded.run_sheet, plan.run_sheet, check_dtype=False, check_like=False
    )


def test_study_and_ab_serialization_field_names_are_stable() -> None:
    from doe4all.ab import ABTestSpec, MetricSpec
    from doe4all.planning import FactorSpec, StudySpec

    factor = FactorSpec("temperature", levels=(150, 180), limits=(140, 190))
    study = StudySpec(
        question="Which temperature is better?",
        factors={"temperature": factor},
        experimental_unit="part",
        measurement_unit="MPa",
        response="strength",
        budget=4,
        seed=7,
    )
    metric = MetricSpec("conversion", response="converted")
    protocol = ABTestSpec(
        variants=("control", "new"),
        control="control",
        metrics=(metric,),
    )

    assert set(factor.to_dict()) == {
        "name",
        "kind",
        "levels",
        "limits",
        "prohibited",
        "change_cost",
        "block",
        "hard_to_change",
    }
    assert set(study.to_dict()) == {
        "version",
        "question",
        "population",
        "region",
        "experimental_unit",
        "measurement_unit",
        "response",
        "direction",
        "effect",
        "budget",
        "run_cost",
        "seed",
        "stopping_rule",
        "analysis_plan",
        "preplanned",
        "exploratory",
        "factors",
        "prohibited_combinations",
    }
    assert set(metric.to_dict()) == {
        "name",
        "kind",
        "response",
        "numerator",
        "denominator",
        "aggregation",
        "direction",
        "window_days",
        "missing",
        "role",
        "minimum_benefit",
        "harm_margin",
        "exploratory",
    }
    assert set(protocol.to_dict()) == {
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
