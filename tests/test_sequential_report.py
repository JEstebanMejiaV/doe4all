import pandas as pd
import pytest

from doe4all.ab import GuardrailMetric, MetricSpec
from doe4all.sequential import (
    SequentialProtocol,
    SequentialReport,
    bayesian_decision,
    plan_monitoring,
    precision_adjust,
    update_monitoring,
)


def _protocol(option: str, *, metric_kind: str = "mean") -> SequentialProtocol:
    return SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="unit_id",
        analysis_unit="unit_id",
        option=option,
        primary_metric=MetricSpec(
            "primary",
            kind=metric_kind,
            response="converted" if metric_kind == "conversion" else "outcome",
            minimum_benefit=0.01,
        ),
        guardrails=(
            GuardrailMetric(
                "refund",
                response="refund",
                harm_margin=0.02,
            ),
        ),
    )


def test_sequential_report_exposes_protocol_quality_estimates_and_renderers(tmp_path):
    data = pd.DataFrame(
        {
            "unit_id": ["c1", "c2", "n1", "n2"],
            "variant": ["control", "control", "new", "new"],
            "history": [1.0, None, 2.0, 3.0],
            "outcome": [2.0, 3.0, 5.0, 6.0],
        }
    )
    protocol = _protocol("precision")
    result = precision_adjust(
        data,
        response="outcome",
        treatment="variant",
        history="history",
        unit="unit_id",
    )
    report = SequentialReport(
        protocol=protocol,
        data_quality=result.validation,
        fixed_horizon_reference=pd.DataFrame([{"estimate": 2.5}]),
        selected_result=result,
        decision={"classification": "adopt", "rationale": "primary clears threshold"},
        limitations=("The report is based on the observed assignment panel.",),
        next_action="Run a long-term holdout.",
        title="Sequential <report>",
    )

    assert (
        report.protocol_table.set_index("field").loc["analysis_option", "value"]
        == "precision"
    )
    assert "assignment_unit" in set(report.protocol_table["field"])
    assert {"raw_effect", "adjusted_effect"}.issubset(report.estimates_table.columns)
    assert "missing_history_units" in report.data_quality_table.to_string()
    assert "fixed_horizon_reference" in report.tables
    assert report.decision_table.iloc[0]["classification"] == "adopt"
    assert "long-term holdout" in report.next_action_table.iloc[0]["next_action"]

    markdown_path = tmp_path / "sequential.md"
    html_path = tmp_path / "sequential.html"
    markdown = report.to_markdown(markdown_path)
    html = report.to_html(html_path)
    assert markdown_path.read_text(encoding="utf-8") == markdown
    assert html_path.read_text(encoding="utf-8") == html
    for heading in (
        "Protocol and estimand",
        "Data quality",
        "Estimates",
        "Decision",
        "Limitations",
        "Next action",
    ):
        assert f"## {heading}" in markdown
    assert "Sequential &lt;report&gt;" in html
    assert "<table" in html


def test_sequential_report_renders_scheduled_stopping_state_and_decision():
    protocol = _protocol("monitoring", metric_kind="conversion")
    data = pd.DataFrame(
        {
            "unit_id": [f"u{i}" for i in range(8)],
            "variant": ["control", "new"] * 4,
            "converted": [0, 1] * 4,
        }
    )
    plan = plan_monitoring(protocol, maximum_sample_size=8)
    result = update_monitoring(plan, data, information_fraction=0.50)
    report = SequentialReport(protocol, selected_result=result)

    stopping = report.stopping_table
    assert list(stopping["information_fraction"]) == [0.5, 0.75, 1.0]
    assert stopping.iloc[0]["alpha_spending"] == pytest.approx(plan.alpha_spending[0])
    assert stopping.iloc[0]["boundary"] == pytest.approx(plan.boundaries[0])
    assert stopping.iloc[0]["stopping_time"] == pytest.approx(0.5)
    assert report.stopping_state_table.iloc[0]["status"] == "stopped"
    assert report.decision_table.iloc[0]["classification"] == "adopt"
    assert "replication" in report.resolved_next_action
    markdown = report.to_markdown()
    assert "Stopping state" in markdown
    assert "stop_for_benefit" in markdown


def test_sequential_report_contains_bayesian_posterior_and_loss_tables():
    protocol = _protocol("bayesian", metric_kind="conversion")
    data = pd.DataFrame(
        {
            "unit_id": ["c1", "c2", "n1", "n2"],
            "variant": ["control", "control", "new", "new"],
            "converted": [0, 1, 1, 1],
        }
    )
    result = bayesian_decision(
        data,
        response="converted",
        variant="variant",
        control="control",
        priors={"control": (1, 1), "new": (1, 1)},
        threshold=0.05,
        losses={"false_positive": 2.0, "false_negative": 3.0},
        unit="unit_id",
    )
    report = SequentialReport(protocol, selected_result=result)

    assert set(report.posterior_table["variant"]) == {"control", "new"}
    assert report.posterior_contrasts_table.iloc[0]["contrast"] == "new"
    assert report.posterior_contrasts_table.iloc[0][
        "posterior_probability"
    ] == pytest.approx(result.contrast_probabilities[("new", "control")])
    assert set(report.loss_table["option"]) == {"control", "new"}
    assert (
        report.loss_table.loc[report.loss_table["selected"], "option"].iloc[0]
        == result.decision
    )
    assert not report.sensitivity_table.empty
    markdown = report.to_markdown()
    assert "Posterior probabilities" in markdown
    assert "Expected loss" in markdown
    assert "posterior_probability" in markdown
    assert "expected_loss" in markdown
