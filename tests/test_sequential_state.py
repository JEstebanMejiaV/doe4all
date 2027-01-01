import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from doe4all.sequential import (
    MonitoringLook,
    MonitoringState,
    StageHistory,
    StageProposal,
    StageRun,
    correct_stage_run,
    correct_stage_value,
    open_stage_history,
    propose_next_stage,
    record_stage_run,
)


def test_monitoring_state_round_trip_preserves_resume_history():
    state = MonitoringState(
        maximum_sample_size=120,
        review_schedule=(0.50, 0.75, 1.00),
        alpha_spending=(0.01, 0.025, 0.05),
        boundaries=(2.8, 2.2, 1.96),
        protocol_id="protocol-1",
    )
    first = state.with_look(
        MonitoringLook(
            information_fraction=0.50,
            sample_size=60,
            statistic=1.4,
            cumulative_information=0.50,
            decision="continue",
        )
    )
    resumed = MonitoringState.from_json(first.to_json())
    assert resumed == first
    assert resumed.review_schedule == (0.5, 0.75, 1.0)
    assert resumed.alpha_spending == (0.01, 0.025, 0.05)
    assert resumed.boundary_history == (2.8,)
    assert resumed.stopping_time is None

    complete = resumed.with_look(
        {
            "information_fraction": 0.75,
            "sample_size": 90,
            "statistic": 2.5,
            "decision": "stop_for_benefit",
        }
    )
    assert complete.stopping_time == pytest.approx(0.75)
    assert len(complete.looks) == 2
    assert len(state.looks) == 0


def test_monitoring_state_rejects_unscheduled_and_post_stop_looks():
    state = MonitoringState(100, (0.5, 1.0))
    with pytest.raises(ValueError, match="not in the review_schedule"):
        state.with_look({"information_fraction": 0.25, "sample_size": 25})
    stopped = state.with_look(
        {"information_fraction": 0.5, "sample_size": 50, "decision": "stop"}
    )
    with pytest.raises(ValueError, match="stopped"):
        stopped.with_look({"information_fraction": 1.0, "sample_size": 100})


def test_stage_history_keeps_statuses_and_corrections_append_only():
    history = open_stage_history()
    for status in ("proposed", "executed", "failed", "pending"):
        history = record_stage_run(
            history,
            {
                "run_id": f"run-{status}",
                "stage": "screening",
                "date": "2026-01-01",
                "block": "batch-1",
                "conditions": {"temperature": 20},
                "response": {"yield": 10},
                "status": status,
                "cost": 2.5,
            },
        )

    corrected = correct_stage_value(
        history,
        "run-executed",
        "response",
        {"yield": 12},
        reason="Instrument recalibrated",
        corrected_at="2026-01-02",
    )
    assert len(history.runs) == 4
    assert len(corrected.runs) == 5
    assert len(corrected.corrections) == 1
    assert corrected.run_ids == history.run_ids
    assert corrected.status_counts == {
        "proposed": 1,
        "executed": 0,
        "failed": 1,
        "pending": 1,
        "corrected": 1,
    }
    original = corrected.runs[1]
    latest = corrected.current_runs[1]
    assert original.response == {"yield": 10}
    assert original.status == "executed"
    assert latest.response == {"yield": 12}
    assert latest.previous_value == {"yield": 10}
    assert latest.correction_reason == "Instrument recalibrated"
    assert corrected.corrections[0].previous_value == {"yield": 10}
    assert corrected.corrections[0].corrected_value == {"yield": 12}
    assert corrected.corrections[0].reason == "Instrument recalibrated"

    restored = StageHistory.from_json(corrected.to_json())
    assert restored == corrected
    assert len(restored.runs) == 5
    assert len(restored.corrections) == 1


def test_open_stage_history_accepts_run_table():
    history = open_stage_history(
        pd.DataFrame(
            {
                "run_id": ["a", "b"],
                "stage": ["exploration", "confirmation"],
                "date": ["2026-01-01", "2026-01-02"],
                "block": ["x", "y"],
                "conditions": [{"x": 1}, {"x": 2}],
                "response": [1.0, 2.0],
                "status": ["executed", "pending"],
                "cost": [1.0, 2.0],
            }
        )
    )
    assert history.run_ids == ("a", "b")
    assert list(history.to_frame()["status"]) == ["executed", "pending"]


# **Validates: Requirements 9.2, 9.3**
@given(
    st.integers(min_value=0, max_value=10_000),
    st.integers(min_value=-1_000, max_value=1_000),
)
def test_stage_correction_always_preserves_original_revision(run_number, old_value):
    history = record_stage_run(
        StageHistory(),
        StageRun(
            run_id=f"run-{run_number}",
            stage="exploration",
            date="2026-01-01",
            block="batch",
            conditions={"x": 1},
            response=old_value,
            status="executed",
            cost=1,
        ),
    )
    corrected = correct_stage_run(
        history,
        f"run-{run_number}",
        "response",
        old_value + 1,
        "measurement corrected",
    )
    assert corrected.runs[0].response == old_value
    assert corrected.runs[0].revision == 0
    assert corrected.current_runs[0].response == old_value + 1
    assert corrected.current_runs[0].revision == 1
    assert corrected.corrections[-1].previous_value == old_value
    assert corrected.corrections[-1].reason == "measurement corrected"


def test_paused_stage_proposal_prioritizes_unresolved_work_and_names_uncertainty():
    history = StageHistory()
    for status in ("executed", "failed", "proposed", "pending"):
        history = record_stage_run(
            history,
            {
                "run_id": f"run-{status}",
                "stage": "screening",
                "date": "2026-01-01",
                "block": "batch-1",
                "conditions": {"temperature": 20},
                "response": 10 if status == "executed" else None,
                "status": status,
                "cost": 2.5,
            },
        )

    proposal = propose_next_stage(history, model="quadratic")

    assert proposal.paused
    assert proposal.stage == "screening"
    assert proposal.next_action == proposal.candidates[0].action
    assert proposal.candidates[0].source_status == "pending"
    assert proposal.candidates[0].run_ids == ("run-pending",)
    assert "outcome" in proposal.candidates[0].uncertainty_reduced
    assert [item.source_status for item in proposal.candidates] == [
        "pending",
        "proposed",
        "failed",
        "executed",
    ]
    assert proposal.status_counts == {
        "proposed": 1,
        "executed": 1,
        "failed": 1,
        "pending": 1,
        "corrected": 0,
    }
    assert StageProposal.from_json(proposal.to_json()) == proposal
    assert len(history.runs) == 4


def test_empty_stage_proposal_is_actionable_without_mutating_history():
    history = open_stage_history()

    proposal = propose_next_stage(history)

    assert proposal.stage == "exploration"
    assert proposal.candidates[0].source_status == "proposed"
    assert proposal.candidates[0].run_ids == ()
    assert "baseline" in proposal.candidates[0].uncertainty_reduced
    assert proposal.status_counts == {
        "proposed": 0,
        "executed": 0,
        "failed": 0,
        "pending": 0,
        "corrected": 0,
    }
    assert history.runs == ()
