import json

import numpy as np
import pandas as pd
import pytest

import doe4all as doe


def _study():
    return doe.StudySpec(
        question="Which temperature-pressure combination maximizes strength?",
        factors={
            "temperature": doe.FactorSpec(
                "temperature", levels=(150, 180), limits=(140, 190), change_cost=0
            ),
            "pressure": doe.FactorSpec(
                "pressure", levels=(10, 20), limits=(5, 25), change_cost=0
            ),
        },
        population="parts from the current production line",
        region="the qualified operating window",
        experimental_unit="one independently manufactured part",
        measurement_unit="MPa",
        response="strength",
        direction="higher",
        effect=5.0,
        budget=12,
        seed=7,
        stopping_rule="stop after all planned runs are complete",
        analysis_plan="fit the temperature-by-pressure interaction",
        preplanned=("primary response and interaction",),
        exploratory=("alternative transformations",),
    )


def test_mixed_level_factorial_preserves_all_combinations(tmp_path):
    design = doe.full_factorial({"temperature": [150, 180], "pressure": [10, 15, 20]})

    assert len(design) == 6
    assert design.drop_duplicates().shape[0] == 6
    path = doe.save_design_csv(design, tmp_path / "runs.csv")
    assert pd.read_csv(path).shape == (6, 2)


def test_study_spec_round_trips_to_versioned_json(tmp_path):
    study = _study()
    path = study.save_json(tmp_path / "study.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    restored = doe.StudySpec.from_json(path)

    assert payload["version"] == "0.3.0"
    assert restored.question == study.question
    assert restored.factor_names == ("temperature", "pressure")
    assert restored.factors["temperature"].limits == (140, 190)
    assert restored.response == ("strength",)


def test_admissible_candidates_apply_limits_and_forbidden_combinations():
    study = doe.StudySpec(
        question="Find a feasible setting",
        factors={
            "temperature": doe.FactorSpec(
                "temperature", levels=(100, 150, 200), limits=(100, 180)
            ),
            "pressure": doe.FactorSpec("pressure", levels=(10, 20)),
        },
        experimental_unit="part",
        measurement_unit="mm",
        response="size",
        budget=20,
        prohibited_combinations=({"temperature": 150, "pressure": 20},),
    )

    candidates = doe.admissible_candidates(study)

    assert set(candidates["temperature"]) == {100, 150}
    assert len(candidates) == 3
    assert not (
        (candidates["temperature"] == 150) & (candidates["pressure"] == 20)
    ).any()


def test_propose_designs_compares_two_factorial_alternatives(tmp_path):
    comparison = doe.propose_designs(_study(), objective="interaction")
    assert isinstance(comparison, doe.DesignComparison)
    assert all(
        isinstance(item, doe.DesignAlternative) for item in comparison.alternatives
    )
    table = comparison.to_frame()

    assert len(comparison.alternatives) == 2
    assert set(table["alternative"]) == {"full factorial", "D-optimal candidate"}
    assert table["within_budget"].all()
    assert table.loc[table["alternative"] == "full factorial", "runs"].item() == 12
    assert table["residual_df"].notna().all()
    assert table["pure_error_df"].notna().all()

    supplied = doe.compare_designs(
        _study(),
        {"current": comparison.alternatives[0].design},
        formula="temperature + pressure + temperature:pressure",
    )
    assert supplied.to_frame().loc[0, "alternative"] == "current"

    csv_path = comparison.save_csv(tmp_path / "comparison.csv")
    json_path = comparison.save_json(tmp_path / "comparison.json")
    assert pd.read_csv(csv_path).shape[0] == 2
    assert json.loads(json_path.read_text(encoding="utf-8"))["version"] == "0.3.0"


def test_propose_screening_and_curvature_respect_budget():
    screening = doe.StudySpec(
        question="Which factors matter?",
        factors={
            name: doe.FactorSpec(name, levels=(-1, 1)) for name in ("A", "B", "C", "D")
        },
        experimental_unit="unit",
        measurement_unit="score",
        response="score",
        budget=8,
    )
    screen = doe.propose_designs(screening, objective="screening")
    assert screen.to_frame()["within_budget"].all()
    assert "Plackett-Burman" in set(screen.to_frame()["alternative"])

    curvature = doe.StudySpec(
        question="Where is the response curved?",
        factors={
            name: doe.FactorSpec(name, levels=(-1, 1)) for name in ("A", "B", "C")
        },
        experimental_unit="unit",
        measurement_unit="score",
        response="score",
        budget=15,
    )
    curved = doe.propose_designs(curvature, objective="curvature")
    assert curved.to_frame()["within_budget"].all()
    assert "Box-Behnken" in set(curved.to_frame()["alternative"])

    design = pd.DataFrame(
        {
            "run": [1, 2, 3, 4],
            "A": [-1, -1, 1, 1],
            "B": [-1, 1, -1, 1],
        }
    )

    report = doe.evaluate_design(design)

    assert report.n_runs == 4
    assert report.max_abs_correlation == 0.0
    assert report.d_efficiency == pytest.approx(1.0)


def test_restricted_nested_mixture_and_batch_helpers():
    partial = doe.partially_crossed(
        {"temperature": [150, 180], "pressure": [10, 20]},
        [{"temperature": 150}, {"temperature": 180, "pressure": 20}],
        replicates=2,
        seed=1,
    )
    assert len(partial) == 6
    assert partial.groupby(["temperature", "pressure"]).size().eq(2).all()

    nested = doe.nested_design(
        {"plant": ["A", "B"]},
        {"machine": {"A": [1, 2], "B": [3, 4]}},
        replicates=2,
        seed=1,
    )
    assert len(nested) == 8
    assert set(nested.loc[nested["plant"] == "A", "machine"]) == {1, 2}
    assert set(nested.loc[nested["plant"] == "B", "machine"]) == {3, 4}

    mixture = pd.DataFrame({"x1": [1.0, 0.0], "x2": [0.0, 1.0]})
    crossed = doe.mixture_process_design(mixture, {"temperature": [150, 180]}, seed=1)
    assert len(crossed) == 4
    assert crossed.groupby("temperature").size().eq(2).all()

    batched = doe.assign_batches(crossed, batch_size=2, seed=1)
    assert batched["batch"].tolist() == [1, 1, 2, 2]

    initial = doe.fractional_factorial("a b c d=abc")
    report = doe.alias_extension(initial, columns=["d"], budget=16)

    assert any({"a:b", "c:d"} <= set(group) for group in report["initial"])
    assert any({"a:b", "c:d"} <= set(group) for group in report["separated"])
    assert report["initial_runs"] == 8
    assert report["added_runs"] == 8
    assert report["total_runs"] == 16
    assert report["within_budget"]
    assert len(report["design"]) == 16
