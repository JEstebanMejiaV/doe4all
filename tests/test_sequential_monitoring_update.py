import json

import pandas as pd
import pytest

from doe4all.ab import MetricSpec
from doe4all.sequential import (
    MonitoringResult,
    SequentialProtocol,
    plan_monitoring,
    update_monitoring,
)


def _protocol(*, kind="conversion"):
    return SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="user_id",
        analysis_unit="user_id",
        option="monitoring",
        primary_metric=MetricSpec(
            "conversion", kind=kind, response="outcome", direction="higher"
        ),
    )


def _balanced_data(n=12):
    return pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(n)],
            "variant": ["control", "new"] * (n // 2),
            "outcome": [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1][:n],
        }
    )


def test_update_monitoring_records_scheduled_statistics_and_stopping_compatible_interval():
    plan = plan_monitoring(_protocol(), maximum_sample_size=12)
    result = update_monitoring(plan, _balanced_data(), information_fraction=0.50)

    assert isinstance(result, MonitoringResult)
    assert result.sample_size == 6
    assert result.information_fraction == pytest.approx(0.50)
    assert result.decision == "continue"
    assert not result.boundary_crossed
    assert result.state.looks[-1].alpha_spending == pytest.approx(
        plan.alpha_spending[0]
    )
    assert result.state.looks[-1].boundary == pytest.approx(plan.boundaries[0])
    assert (
        result.confidence_interval[0] < result.estimate < result.confidence_interval[1]
    )
    assert result.inference["stopping_compatible"] is True
    assert result.state.cumulative_information == pytest.approx(0.50)


def test_update_monitoring_stops_at_boundary_and_preserves_early_look_state():
    data = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(8)],
            "variant": ["control", "new"] * 4,
            "outcome": [0, 1] * 4,
        }
    )
    plan = plan_monitoring(_protocol(), maximum_sample_size=8)
    result = update_monitoring(plan, data, information_fraction=0.50)

    assert result.decision == "stop_for_benefit"
    assert result.boundary_crossed
    assert result.stopping_time == pytest.approx(0.50)
    assert result.state.boundary_history == (plan.boundaries[0],)
    assert result.state.alpha_spending == plan.alpha_spending
    with pytest.raises(ValueError, match="after it has stopped"):
        update_monitoring(
            plan,
            data,
            information_fraction=0.75,
            state=result.state,
        )


def test_monitoring_resume_from_json_matches_uninterrupted_processing_and_completes_at_maximum():
    plan = plan_monitoring(_protocol(), maximum_sample_size=12)
    first = update_monitoring(plan, _balanced_data(), information_fraction=0.50)
    restored_state = json.loads(first.state.to_json())

    resumed = update_monitoring(
        plan,
        _balanced_data(),
        information_fraction=0.75,
        state=restored_state,
    )
    uninterrupted = update_monitoring(
        plan,
        _balanced_data(),
        information_fraction=0.75,
        state=first.state,
    )

    assert resumed.state == uninterrupted.state
    assert resumed.state.review_schedule == (0.5, 0.75, 1.0)
    assert resumed.state.cumulative_information == pytest.approx(0.75)
    final = update_monitoring(
        plan,
        _balanced_data(),
        information_fraction=1.0,
        state=resumed.state,
    )
    assert final.sample_size == plan.maximum_sample_size
    assert final.decision == "complete"
    assert final.stopping_time == pytest.approx(1.0)
    assert len(final.state.looks) == 3


def test_update_monitoring_rejects_unscheduled_and_underfilled_look():
    plan = plan_monitoring(_protocol(), maximum_sample_size=12)
    with pytest.raises(ValueError, match="not in the review_schedule"):
        update_monitoring(plan, _balanced_data(), information_fraction=0.60)
    with pytest.raises(ValueError, match="requires at least 9"):
        update_monitoring(plan, _balanced_data(6), information_fraction=0.75)


def test_update_monitoring_supports_assignment_unit_mean_statistics():
    protocol = _protocol(kind="mean")
    plan = plan_monitoring(protocol, maximum_sample_size=8)
    data = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(8)],
            "variant": ["control", "new"] * 4,
            "outcome": [1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0],
        }
    )

    result = update_monitoring(plan, data, information_fraction=1.0)

    assert result.treatment_estimate == pytest.approx(3.5)
    assert result.control_estimate == pytest.approx(2.5)
    assert result.estimate == pytest.approx(1.0)
    assert result.n_control == result.n_treatment == 4
    assert result.decision in {"complete", "stop_for_benefit"}
