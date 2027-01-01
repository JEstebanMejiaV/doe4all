import builtins
import inspect
import json
import sys

import pandas as pd

import doe4all
from doe4all import sequential
from doe4all.ab import MetricSpec
from doe4all.causal import validate_panel as causal_validate_panel

_SEQUENTIAL_TOP_LEVEL_ALIASES = {
    "validate_panel": "validate_sequential_panel",
}


def _default_protocol() -> doe4all.SequentialProtocol:
    return doe4all.SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="unit_id",
        analysis_unit="unit_id",
        primary_metric=MetricSpec(
            "conversion", kind="conversion", response="converted"
        ),
    )


def test_sequential_public_api_is_exported_from_module_and_top_level_package():
    assert sequential.__all__
    assert all(hasattr(sequential, name) for name in sequential.__all__)
    expected_top_level = {
        _SEQUENTIAL_TOP_LEVEL_ALIASES.get(name, name) for name in sequential.__all__
    }
    assert expected_top_level.issubset(doe4all.__all__)
    assert all(
        getattr(doe4all, _SEQUENTIAL_TOP_LEVEL_ALIASES.get(name, name))
        is getattr(sequential, name)
        for name in sequential.__all__
    )
    assert doe4all.validate_panel is causal_validate_panel
    assert doe4all.RatioMetric is doe4all.RatioMetricSpec


def test_sequential_result_and_alias_exports_are_importable():
    exports = (
        doe4all.RatioAggregation,
        doe4all.RatioAnalysis,
        doe4all.PanelIssue,
        doe4all.AssignmentPanelValidation,
        doe4all.PanelValidation,
        doe4all.aggregate_ratio_metric_data,
        doe4all.ratio_metric_analysis,
        doe4all.analyze_ratio,
        doe4all.validate_assignment_unit_panel,
        doe4all.PrecisionResult,
        doe4all.PrecisionAdjustmentResult,
        doe4all.cuped_adjust,
        doe4all.analyze_precision,
        doe4all.lan_de_mets_spending,
        doe4all.MonitoringStateRecord,
        doe4all.AAMonitoringSimulation,
        doe4all.AASimulationResult,
        doe4all.simulate_aa_false_positive_rates,
        doe4all.aa_monitoring_simulation,
        doe4all.compare_fixed_closeout_naive_peeking,
        doe4all.fixed_closeout_vs_naive_peeking,
        doe4all.reference_monitoring_boundaries,
        doe4all.independent_obrien_fleming_boundaries,
        doe4all.compare_monitoring_boundaries,
        doe4all.verify_monitoring_boundaries,
        doe4all.StageRunRecord,
        doe4all.StageCorrection,
        doe4all.StageCorrectionRecord,
        doe4all.StageContinuation,
        doe4all.analyze_response_surface,
        doe4all.surface_analysis,
        doe4all.append_stage_correction,
        doe4all.evaluate_sequential_decision,
        doe4all.decide_sequential,
        doe4all.build_sequential_report,
        doe4all.create_sequential_report,
    )
    assert all(exports)


def test_public_protocol_keeps_fixed_horizon_as_the_default():
    protocol = _default_protocol()

    assert protocol.option == "fixed"
    assert protocol.selected_option == "fixed"
    assert protocol.fixed_horizon
    assert protocol.review_schedule == ()


def test_sequential_public_objects_have_docstrings_and_function_annotations():
    for name in sequential.__all__:
        public_object = getattr(sequential, name)
        assert inspect.getdoc(public_object), f"{name} lacks a docstring"
        if not inspect.isfunction(public_object):
            continue
        signature = inspect.signature(public_object)
        assert (
            signature.return_annotation is not inspect.Signature.empty
        ), f"{name} lacks a return annotation"
        for parameter in signature.parameters.values():
            assert (
                parameter.annotation is not inspect.Parameter.empty
            ), f"{name}.{parameter.name} lacks an annotation"


def test_protocol_and_report_serialization_are_json_compatible():
    protocol = _default_protocol()
    protocol_payload = json.loads(json.dumps(protocol.to_dict(), allow_nan=False))
    restored = doe4all.SequentialProtocol.from_dict(protocol_payload)

    assert restored.to_dict() == protocol_payload
    assert restored.option == protocol.option
    assert restored.primary_metric.to_dict() == protocol.primary_metric.to_dict()

    report = doe4all.SequentialReport(
        protocol=protocol,
        data=pd.DataFrame(
            {
                "unit_id": ["c1", "n1"],
                "variant": ["control", "new"],
                "outcome": [0.0, 1.0],
            }
        ),
        selected_result={"estimate": 1.0, "lower": 0.0, "upper": 2.0},
    )
    report_payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))

    assert report_payload["protocol"] == protocol_payload
    assert report_payload["analysis_option"] == "fixed"
    assert {"protocol", "decision", "limitations", "next_action", "tables"} <= set(
        report_payload
    )


def test_analysis_and_report_render_without_optional_exporters(monkeypatch):
    optional_exporters = {"tabulate", "openpyxl", "xlsxwriter", "matplotlib"}
    for module_name in optional_exporters:
        monkeypatch.setitem(sys.modules, module_name, None)

    original_import = builtins.__import__

    def reject_optional_exporters(name, *args, **kwargs):
        if name.partition(".")[0] in optional_exporters:
            raise ImportError(f"optional exporter {name!r} is unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_optional_exporters)

    protocol = doe4all.SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="unit_id",
        analysis_unit="unit_id",
        option="precision",
        primary_metric=MetricSpec(
            "outcome", kind="mean", response="outcome", minimum_benefit=0.0
        ),
    )
    data = pd.DataFrame(
        {
            "unit_id": ["c1", "c2", "n1", "n2"],
            "variant": ["control", "control", "new", "new"],
            "history": [1.0, 2.0, 1.5, 2.5],
            "outcome": [2.0, 3.0, 4.0, 5.0],
        }
    )
    result = sequential.precision_adjust(
        data,
        response="outcome",
        treatment="variant",
        history="history",
        unit="unit_id",
    )
    report = doe4all.SequentialReport(protocol, selected_result=result)

    markdown = report.to_markdown()
    html = report.to_html()
    assert result.raw_effect == 2.0
    assert "## Estimates" in markdown
    assert "<section id='estimates'>" in html
    assert "<table" in html
