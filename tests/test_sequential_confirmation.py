import json

import pandas as pd
import pytest

from doe4all.sequential import (
    ConfirmationResult,
    StageHistory,
    confirm_candidate,
    record_stage_run,
)


def _surface_history() -> StageHistory:
    history = StageHistory()
    run_number = 0
    for x in (-1.0, 0.0, 1.0):
        for y in (-1.0, 0.0, 1.0):
            history = record_stage_run(
                history,
                {
                    "run_id": f"stage-{run_number}",
                    "stage": "exploration",
                    "date": "2026-01-01",
                    "block": "batch-1",
                    "conditions": {"x": x, "y": y},
                    "response": {"yield": 12.0 - (x - 0.2) ** 2 - 2.0 * (y + 0.1) ** 2},
                    "status": "executed",
                    "cost": 1.0,
                },
            )
            run_number += 1
    return history


def _new_runs(candidate_response: float, reference_response: float, *, candidate_x=0.2):
    return (
        pd.DataFrame(
            {
                "run_id": ["candidate-1", "candidate-2"],
                "x": [candidate_x, candidate_x],
                "y": [-0.1, -0.1],
                "yield": [candidate_response, candidate_response],
            }
        ),
        pd.DataFrame(
            {
                "run_id": ["reference-1", "reference-2"],
                "x": [0.0, 0.0],
                "y": [0.0, 0.0],
                "yield": [reference_response, reference_response],
            }
        ),
    )


def test_confirmation_preserves_stage_responses_and_compares_new_runs():
    history = _surface_history()
    original = history.to_frame(all_revisions=True).copy(deep=True)
    candidate, reference = _new_runs(12.0, 11.95)

    result = confirm_candidate(
        history,
        candidate,
        reference,
        response="yield",
        factors=("x", "y"),
        engineering_tolerance=0.1,
    )

    assert isinstance(result, ConfirmationResult)
    assert result.status == "confirmed"
    assert result.disagreement_categories == ()
    assert result.candidate_mean == pytest.approx(12.0)
    assert result.reference_mean == pytest.approx(11.95)
    assert result.observed_difference == pytest.approx(0.05)
    assert set(result.comparison["arm"]) == {"candidate", "reference"}
    pd.testing.assert_frame_equal(history.to_frame(all_revisions=True), original)
    pd.testing.assert_frame_equal(result.original_responses, original)
    encoded = json.loads(result.to_json())
    assert encoded["disagreement_categories"] == []
    assert encoded["original_responses"][0]["response"]["yield"] == pytest.approx(
        original.iloc[0]["response"]["yield"]
    )


def test_confirmation_classifies_common_shift_as_drift_and_arm_specific_shift_as_measurement():
    history = _surface_history()
    clean_candidate, clean_reference = _new_runs(12.0, 11.95)
    clean = confirm_candidate(
        history,
        clean_candidate,
        clean_reference,
        response="yield",
        factors=("x", "y"),
        engineering_tolerance=0.1,
    )

    drift_candidate = clean_candidate.assign(
        **{"yield": clean.candidate_prediction + 0.5}
    )
    drift_reference = clean_reference.assign(
        **{"yield": clean.reference_prediction + 0.5}
    )
    drift = confirm_candidate(
        history,
        drift_candidate,
        drift_reference,
        response="yield",
        surface=clean.model,
        engineering_tolerance=0.1,
    )
    measurement = confirm_candidate(
        history,
        drift_candidate,
        clean_reference,
        response="yield",
        surface=clean.model,
        engineering_tolerance=0.1,
    )

    assert drift.status == "review"
    assert drift.disagreement_categories == ("drift",)
    assert measurement.status == "review"
    assert measurement.disagreement_categories == ("measurement",)


def test_confirmation_marks_outside_candidate_as_extrapolation_without_rewriting_history():
    history = _surface_history()
    candidate, reference = _new_runs(10.0, 11.95, candidate_x=2.0)

    result = confirm_candidate(
        history,
        candidate,
        reference,
        response="yield",
        factors=("x", "y"),
        engineering_tolerance=0.1,
    )

    assert result.extrapolation
    assert "extrapolation" in result.review_categories
    assert result.status == "review"
    assert result.history is history
    assert len(result.original_stage_data) == len(history.runs)
