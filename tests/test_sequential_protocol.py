import json

import pytest

from doe4all.ab import ABTestSpec, GuardrailMetric, MetricSpec
from doe4all.sequential import RatioMetricSpec, SequentialProtocol


def _protocol() -> SequentialProtocol:
    return SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.6, "new": 0.4},
        assignment_unit="user_id",
        analysis_unit="user_id",
        contrast_family="control",
        option="precision",
        primary_metric=MetricSpec(
            "purchase",
            response="converted",
            window_days=7,
            minimum_benefit=0.01,
        ),
        guardrails=(
            GuardrailMetric(
                "refund",
                kind="mean",
                response="refund_amount",
                window_days=14,
                harm_margin=0.02,
            ),
        ),
        pre_treatment_history="prior_purchases",
        ratio_metrics=(
            RatioMetricSpec(
                "revenue_per_session",
                numerator="revenue",
                denominator="sessions",
                aggregation="unit",
                window_days=14,
            ),
        ),
    )


def test_protocol_records_fixed_horizon_design_and_selected_option():
    protocol = _protocol()

    assert protocol.option == "precision"
    assert protocol.selected_option == "precision"
    assert protocol.variants == ("control", "new")
    assert protocol.control == "control"
    assert protocol.allocation == {"control": 0.6, "new": 0.4}
    assert protocol.assignment_unit == "user_id"
    assert protocol.analysis_unit == "user_id"
    assert protocol.contrast_family == "control"
    assert protocol.primary_metric.name == "purchase"
    assert [metric.name for metric in protocol.guardrails] == ["refund"]
    assert [metric.name for metric in protocol.ratio_metrics] == ["revenue_per_session"]


def test_protocol_round_trip_preserves_declarations():
    protocol = _protocol()

    encoded = json.loads(json.dumps(protocol.to_dict()))
    restored = SequentialProtocol.from_dict(encoded)

    assert restored.to_dict() == encoded
    assert restored.option == protocol.option
    assert restored.allocation == protocol.allocation
    assert restored.primary_metric.to_dict() == protocol.primary_metric.to_dict()
    assert [metric.to_dict() for metric in restored.guardrails] == [
        metric.to_dict() for metric in protocol.guardrails
    ]
    assert [metric.to_dict() for metric in restored.ratio_metrics] == [
        metric.to_dict() for metric in protocol.ratio_metrics
    ]


def test_existing_ab_spec_defaults_to_fixed_option_without_changing_it():
    metric = MetricSpec("purchase", response="converted")
    ab_spec = ABTestSpec(
        ("control", "new"),
        "control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="user_id",
        analysis_unit="user_id",
        metrics=(metric,),
    )

    protocol = SequentialProtocol(ab_spec)

    assert protocol.fixed_horizon
    assert protocol.option == "fixed"
    assert protocol.ab_spec.to_dict()["allocation"] == ab_spec.to_dict()["allocation"]
    assert protocol.ab_spec.to_dict()["metrics"] == ab_spec.to_dict()["metrics"]


def test_protocol_rejects_missing_confirmatory_declarations_and_bad_options():
    metric = MetricSpec("purchase", response="converted")

    with pytest.raises(ValueError, match="allocation"):
        SequentialProtocol(
            variants=("control", "new"),
            control="control",
            assignment_unit="user_id",
            analysis_unit="user_id",
            primary_metric=metric,
        )
    with pytest.raises(ValueError, match="assignment_unit"):
        SequentialProtocol(
            variants=("control", "new"),
            control="control",
            allocation={"control": 0.5, "new": 0.5},
            analysis_unit="user_id",
            primary_metric=metric,
        )
    with pytest.raises(ValueError, match="option"):
        SequentialProtocol(
            variants=("control", "new"),
            control="control",
            allocation={"control": 0.5, "new": 0.5},
            assignment_unit="user_id",
            analysis_unit="user_id",
            option="daily_peeking",
            primary_metric=metric,
        )


def test_protocol_validates_unit_aggregation_and_metric_windows():
    metric = MetricSpec("purchase", response="converted")

    with pytest.raises(ValueError, match="analysis_aggregation"):
        SequentialProtocol(
            variants=("control", "new"),
            control="control",
            allocation={"control": 0.5, "new": 0.5},
            assignment_unit="user_id",
            analysis_unit="session_id",
            primary_metric=metric,
        )
    with pytest.raises(ValueError, match="window_days"):
        MetricSpec("purchase", response="converted", window_days=0)


def test_protocol_rejects_missing_primary_and_conflicting_metric_names():
    with pytest.raises(ValueError, match="primary_metric"):
        SequentialProtocol(
            variants=("control", "new"),
            control="control",
            allocation={"control": 0.5, "new": 0.5},
            assignment_unit="user_id",
            analysis_unit="user_id",
        )

    with pytest.raises(ValueError, match="conflicting"):
        SequentialProtocol(
            variants=("control", "new"),
            control="control",
            allocation={"control": 0.5, "new": 0.5},
            assignment_unit="user_id",
            analysis_unit="user_id",
            metrics=(
                MetricSpec("purchase", response="converted"),
                MetricSpec("purchase", response="revenue"),
            ),
        )
