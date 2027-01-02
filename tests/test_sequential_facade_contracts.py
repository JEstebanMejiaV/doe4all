"""Import, serialization and numerical contracts for the sequential facade.

The facade was released in 0.11.0 and is exploratory where uncalibrated. The
contracts stay import-gated so they skip cleanly on a checkout without the module.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import doe4all as doe
from doe4all.ab import MetricSpec
from doe4all.causal import validate_panel as causal_validate_panel

sequential = pytest.importorskip(
    "doe4all.sequential",
    reason="doe4all.sequential is not available in this checkout",
)


def _protocol() -> object:
    return sequential.SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.6, "new": 0.4},
        assignment_unit="user_id",
        analysis_unit="user_id",
        option="precision",
        primary_metric=MetricSpec(
            "purchase",
            response="converted",
            window_days=7,
            minimum_benefit=0.01,
        ),
        guardrails=(
            doe.GuardrailMetric(
                "refund",
                response="refund_amount",
                window_days=14,
                harm_margin=0.02,
            ),
        ),
        pre_treatment_history="prior_purchases",
        ratio_metrics=(
            sequential.RatioMetricSpec(
                "revenue_per_session",
                numerator="revenue",
                denominator="sessions",
                window_days=14,
            ),
        ),
    )


def test_sequential_imports_and_aliases_remain_identity_preserving() -> None:
    expected = (
        "SequentialProtocol",
        "RatioMetricSpec",
        "SequentialReport",
        "precision_adjust",
        "analyze_ratio_metric",
        "validate_panel",
    )
    for name in expected:
        assert name in sequential.__all__
        top_level_name = (
            "validate_sequential_panel" if name == "validate_panel" else name
        )
        assert getattr(doe, top_level_name) is getattr(sequential, name)

    assert sequential.RatioMetric is sequential.RatioMetricSpec
    assert doe.RatioMetric is sequential.RatioMetricSpec
    assert doe.validate_panel is causal_validate_panel


def test_sequential_protocol_serialization_preserves_public_fields() -> None:
    protocol = _protocol()
    payload = json.loads(json.dumps(protocol.to_dict(), allow_nan=False))

    assert set(payload) == {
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
        "option",
        "primary_metric",
        "guardrails",
        "pre_treatment_history",
        "ratio_metrics",
        "analysis_aggregation",
        "missing_data",
        "review_schedule",
        "spending_method",
        "boundary_type",
        "priors",
        "practical_threshold",
        "losses",
        "calibration_id",
        "calibration_result",
    }

    restored = sequential.SequentialProtocol.from_dict(payload)
    assert restored.to_dict() == payload
    assert restored.selected_option == "precision"
    assert restored.primary_metric.to_dict() == protocol.primary_metric.to_dict()
    assert [metric.to_dict() for metric in restored.guardrails] == [
        metric.to_dict() for metric in protocol.guardrails
    ]
    assert [metric.to_dict() for metric in restored.ratio_metrics] == [
        metric.to_dict() for metric in protocol.ratio_metrics
    ]


def test_exploratory_status_cannot_claim_confirmatory_error_control() -> None:
    status = sequential.ExploratoryStatus(
        status="exploratory",
        reasons=("unscheduled review",),
        error_controlled=False,
    )

    assert status.exploratory
    assert not status.confirmatory
    assert not status.error_controlled
    assert status.to_dict() == {
        "status": "exploratory",
        "confirmatory": False,
        "exploratory": True,
        "error_controlled": False,
        "reasons": ["unscheduled review"],
    }
    with pytest.raises(ValueError, match="requires at least one reason"):
        sequential.ExploratoryStatus(
            status="exploratory", reasons=(), error_controlled=False
        )
    with pytest.raises(ValueError, match="cannot claim controlled error"):
        sequential.ExploratoryStatus(status="exploratory", reasons=("unplanned look",))


def test_ratio_estimate_and_uncertainty_are_representation_invariant() -> None:
    events = pd.DataFrame(
        {
            "unit_id": ["c1", "c1", "c2", "c3", "n1", "n1", "n2", "n3"],
            "variant": [
                "control",
                "control",
                "control",
                "control",
                "new",
                "new",
                "new",
                "new",
            ],
            "revenue": [2.0, 3.0, 4.0, 0.0, 3.0, 1.0, 6.0, 0.0],
            "sessions": [1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 2.0, 3.0],
        }
    )
    metric = sequential.RatioMetricSpec(
        "revenue_per_session",
        numerator="revenue",
        denominator="sessions",
    )
    units = events.groupby(["unit_id", "variant"], as_index=False, observed=True)[
        ["revenue", "sessions"]
    ].sum()

    event_result = sequential.analyze_ratio_metric(
        events, metric, control="control", treatment="new"
    )
    unit_result = sequential.analyze_ratio_metric(
        units, metric, control="control", treatment="new"
    )
    row = event_result.contrasts.iloc[0]

    assert row["estimate"] == pytest.approx(10 / 7 - 9 / 6)
    assert row["std_error"] > 0
    assert row["lower"] < row["estimate"] < row["upper"]
    assert event_result.estimate == pytest.approx(unit_result.estimate)
    assert event_result.standard_error == pytest.approx(unit_result.standard_error)
    assert event_result.confidence_interval == pytest.approx(
        unit_result.confidence_interval
    )
    assert event_result.numerator_totals == {"control": 9.0, "new": 10.0}
    assert event_result.denominator_totals == {"control": 6.0, "new": 7.0}


def test_monitoring_boundaries_match_independent_normal_reference() -> None:
    schedule = (0.5, 0.75, 1.0)
    boundaries = sequential.obrien_fleming_boundaries(schedule, alpha=0.05)
    expected = tuple(norm.isf(0.05 / 2) / np.sqrt(schedule))

    assert boundaries == pytest.approx(expected)
    assert boundaries == pytest.approx(
        (2.771807648699362, 2.263171468152342, 1.959963984540054)
    )
