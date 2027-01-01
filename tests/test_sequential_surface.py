import json

import numpy as np
import pandas as pd
import pytest

from doe4all.sequential import (
    SurfaceResult,
    analyze_stage,
    open_stage_history,
    record_stage_run,
)


def _quadratic_history(x0=0.2, y0=-0.1):
    history = open_stage_history()
    run_number = 0
    for x in (-1.0, 0.0, 1.0):
        for y in (-1.0, 0.0, 1.0):
            response = 10.0 - (x - x0) ** 2 - 2.0 * (y - y0) ** 2
            history = record_stage_run(
                history,
                {
                    "run_id": f"run-{run_number}",
                    "stage": "exploration",
                    "date": "2026-01-01",
                    "block": "batch-1",
                    "conditions": {"x": x, "y": y},
                    "response": {"yield": response},
                    "status": "executed",
                    "cost": 1.0,
                },
            )
            run_number += 1
    history = record_stage_run(
        history,
        {
            "run_id": "center-replicate",
            "stage": "exploration",
            "date": "2026-01-02",
            "block": "batch-1",
            "conditions": {"x": 0.0, "y": 0.0},
            "response": {"yield": 10.0 - x0**2 - 2.0 * y0**2},
            "status": "executed",
            "cost": 1.0,
        },
    )
    history = record_stage_run(
        history,
        {
            "run_id": "pending-run",
            "stage": "exploration",
            "date": "2026-01-02",
            "block": "batch-1",
            "conditions": {"x": 0.5, "y": 0.5},
            "response": {"yield": 0.0},
            "status": "pending",
            "cost": 1.0,
        },
    )
    return history


def test_analyze_stage_integrates_surface_diagnostics_and_serialization():
    result = analyze_stage(
        _quadratic_history(),
        response="yield",
        factors=("x", "y"),
        admissible_region={"x": (-1.0, 1.0), "y": (-1.0, 1.0)},
        steepest_steps=3,
    )

    assert isinstance(result, SurfaceResult)
    assert result.classification == "maximum"
    assert result.stationary_in_region
    assert not result.extrapolation
    assert result.steepest_path is not None
    assert len(result.steepest_path) == 4
    assert result.lack_of_fit is not None
    assert result.desirability.shape[0] == 1
    assert {
        "yield_lower",
        "yield_upper",
        "desirability_lower",
        "desirability_upper",
    }.issubset(result.desirability_intervals.columns)
    assert len(result.data) == 10
    assert "pending-run" not in set(result.data["run_id"])
    json.dumps(result.to_dict())


def test_analyze_stage_marks_outside_stationary_point_as_extrapolation():
    result = analyze_stage(
        _quadratic_history(x0=2.0, y0=0.0),
        response="yield",
        factors=("x", "y"),
        bounds={"x": (-1.0, 1.0), "y": (-1.0, 1.0)},
    )

    assert result.classification == "boundary"
    assert result.outside_region
    assert result.extrapolation
    assert any(
        "outside the admissible region" in warning for warning in result.warnings
    )
    assert any(
        "Reduce the optimization region" in item for item in result.recommendations
    )
    assert result.stationary_point["x"] == pytest.approx(2.0)


def test_analyze_stage_classifies_nearly_flat_and_boundary_solutions():
    history = open_stage_history()
    run_number = 0
    for x in (-1.0, 0.0, 1.0):
        for y in (-1.0, 0.0, 1.0):
            history = record_stage_run(
                history,
                {
                    "run_id": f"flat-{run_number}",
                    "stage": "exploration",
                    "date": "2026-01-01",
                    "block": "batch-1",
                    "conditions": {"x": x, "y": y},
                    "response": 3.0 + 1e-10 * (x**2 + y**2),
                    "status": "executed",
                    "cost": 1.0,
                },
            )
            run_number += 1

    flat = analyze_stage(history, "response", ("x", "y"))
    assert flat.classification == "nearly_flat"

    boundary = analyze_stage(
        _quadratic_history(x0=1.0, y0=-0.1),
        "yield",
        ("x", "y"),
        bounds={"x": (-1.0, 1.0), "y": (-1.0, 1.0)},
    )
    assert boundary.classification == "boundary"
    assert not boundary.extrapolation
