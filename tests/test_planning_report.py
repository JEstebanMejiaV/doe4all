"""Planning reports and decisions."""

import matplotlib
import numpy as np
import pytest

import doe4all as doe

matplotlib.use("Agg")


def test_reports(tmp_path):
    c = doe.compare_plans(
        [8, 12, 16],
        budget=400,
        costs=doe.PlanCosts(100, 25),
        minimum_effect=1,
        sigma=1,
        assignment_unit="part",
        seed=8,
        n_sim=100,
    )
    report = doe.create_planning_report(c, title="A < B")
    assert isinstance(report, doe.PlanningReport)
    assert "550" in report.interpretation.next_action
    assert "65.26%" in report.to_markdown(tmp_path / "a.md")
    page = report.to_html(tmp_path / "a.html")
    assert "A &lt; B" in page and "data:image/png" in page
    assert report.to_pdf(tmp_path / "a.pdf").read_bytes().startswith(b"%PDF")
    try:
        assert report.to_excel(tmp_path / "a.xlsx").read_bytes().startswith(b"PK")
    except ImportError:
        pytest.skip("no Excel writer")
    assert np.isclose(report.target, 0.8)


def test_abstains():
    args = dict(
        runs=[8],
        costs=doe.PlanCosts(100, 25),
        minimum_effect=5,
        sigma=1,
        assignment_unit="part",
        seed=8,
    )
    assert (
        doe.interpret_planning(doe.compare_plans(**args, budget=0)).decision == "expand"
    )
    assert (
        doe.interpret_planning(doe.compare_plans(**args, budget=300, n_sim=0)).decision
        == "inconclusive"
    )
    assert (
        doe.interpret_planning(
            doe.compare_plans(**args, budget=300, loss_rate=0.9999)
        ).decision
        == "review_data"
    )
