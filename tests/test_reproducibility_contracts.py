"""Focused reproducibility, ordering and caller-data contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd

import doe4all as doe


def _assert_legacy_numpy_state_equal(before: tuple, after: tuple) -> None:
    """Check that seeded public paths do not consume global NumPy state."""
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def _analysis_data() -> pd.DataFrame:
    rows = []
    unit = 0
    for pressure, means in [(10, (50, 58)), (20, (62, 54))]:
        for temperature, mean in zip((150, 180), means):
            for offset in (-1, 0, 1):
                unit += 1
                rows.append((unit, temperature, pressure, mean + offset))
    return pd.DataFrame(rows, columns=["part", "temperature", "pressure", "strength"])


def test_seeded_design_paths_are_repeatable_without_mutating_inputs_or_global_state():
    levels = {"temperature": [150, 180], "pressure": [10, 20]}
    levels_before = {name: list(values) for name, values in levels.items()}
    state_before = np.random.get_state()

    first = doe.randomized_factorial(levels, replicates=3, seed=17)
    state_after = np.random.get_state()
    second = doe.randomized_factorial(levels, replicates=3, seed=17)

    _assert_legacy_numpy_state_equal(state_before, state_after)
    pd.testing.assert_frame_equal(first, second)
    assert levels == levels_before
    assert list(first.columns) == ["run", "temperature", "pressure", "replicate"]
    assert first["run"].tolist() == list(range(1, len(first) + 1))

    design = pd.DataFrame({"A": [-1, -1, 1, 1], "B": [-1, 1, -1, 1]})
    design_before = design.copy(deep=True)
    randomized = doe.randomize(design, seed=17, replicates=2)
    pd.testing.assert_frame_equal(design, design_before)
    assert list(randomized.columns) == ["run", "A", "B"]


def test_assignment_is_seeded_repeatable_and_non_mutating():
    # v0.11.0 assigns by row position, so the seeded result depends on the row
    # order of ``units``. Row-order invariance is not part of this release's
    # contract and is deliberately not asserted here.
    units = pd.DataFrame(
        {
            "unit_id": [30, 10, 20, 40],
            "label": ["c", "a", "b", "d"],
            "eligible": [True, True, False, True],
        }
    )
    units_before = units.copy(deep=True)
    state_before = np.random.get_state()
    kwargs = {
        "allocation": {"control": 0.5, "new": 0.5},
        "seed": 23,
        "eligible": "eligible",
    }
    first = doe.assign_variants(units, ["control", "new"], **kwargs)
    state_after = np.random.get_state()
    second = doe.assign_variants(units, ["control", "new"], **kwargs)
    _assert_legacy_numpy_state_equal(state_before, state_after)
    pd.testing.assert_frame_equal(units, units_before)
    pd.testing.assert_frame_equal(first, second)
    assert first["unit_id"].tolist() == units["unit_id"].tolist()
    assert list(first.columns) == [
        "experiment_id",
        "unit_id",
        "label",
        "eligible",
        "variant",
        "assigned_at",
        "exposed",
        "exposure_variant",
        "exposed_at",
        "outcome",
        "outcome_at",
    ]


def test_assignment_attachment_paths_preserve_inputs_and_left_row_order():
    assignment = pd.DataFrame(
        {
            "unit_id": [30, 10, 20],
            "variant": ["new", "control", "new"],
        }
    )
    exposure = pd.DataFrame(
        {
            "unit_id": [20, 30],
            "exposure_variant": ["new", "control"],
        }
    )
    outcomes = pd.DataFrame({"unit_id": [10, 30], "outcome": [1.0, 0.0]})
    assignment_before = assignment.copy(deep=True)
    exposure_before = exposure.copy(deep=True)
    outcomes_before = outcomes.copy(deep=True)

    with_exposure = doe.record_exposure(assignment, exposure)
    with_outcomes = doe.record_outcomes(assignment, outcomes)

    pd.testing.assert_frame_equal(assignment, assignment_before)
    pd.testing.assert_frame_equal(exposure, exposure_before)
    pd.testing.assert_frame_equal(outcomes, outcomes_before)
    assert with_exposure["unit_id"].tolist() == [30, 10, 20]
    assert with_outcomes["unit_id"].tolist() == [30, 10, 20]
    assert list(with_exposure.columns) == [
        "unit_id",
        "variant",
        "exposure_variant",
        "exposed",
    ]
    assert list(with_outcomes.columns) == ["unit_id", "variant", "outcome"]


def test_analysis_and_report_paths_are_deterministic_non_mutating_and_schema_stable():
    data = _analysis_data()
    data_before = data.copy(deep=True)
    kwargs = {
        "randomized_by": {"temperature": "part", "pressure": "part"},
        "practical_difference": 5,
    }

    first = doe.analyze_experiment(
        data, "strength", ["temperature", "pressure"], **kwargs
    )
    second = doe.analyze_experiment(
        data, "strength", ["temperature", "pressure"], **kwargs
    )

    pd.testing.assert_frame_equal(data, data_before)
    for name in (
        "anova",
        "effects",
        "comparisons",
        "randomization",
        "assumptions",
        "diagnostics",
    ):
        pd.testing.assert_frame_equal(getattr(first, name), getattr(second, name))
    assert first.warnings == second.warnings
    assert list(first.anova.columns) == ["sum_sq", "df", "mean_sq", "F", "p_value"]
    assert list(first.randomization.columns) == [
        "factor",
        "randomized_by",
        "n_units",
        "units_with_multiple_levels",
        "max_observations_per_unit",
        "constant_within_unit",
    ]
    assert list(first.comparisons.columns) == list(second.comparisons.columns)

    case = doe.case_study("process")
    report_data = case.data.copy(deep=True)
    report_before = report_data.copy(deep=True)
    report = doe.build_report(
        report_data,
        case.response,
        case.factors,
        units=case.units,
        region={"temperature": (140, 190), "pressure": (5, 25)},
        unit="part",
        run="run",
        order="run",
    )
    pd.testing.assert_frame_equal(report_data, report_before)
    assert list(report.tables) == [
        "data",
        "design",
        "quality",
        "model",
        "intervals",
        "anova",
        "effects",
        "comparisons",
        "assumptions",
        "randomization",
        "lack_of_fit",
        "warnings",
    ]
