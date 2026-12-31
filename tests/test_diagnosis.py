import pandas as pd
import pytest

import doe4all as doe
from doe4all import plots


def _strength():
    rows = []
    for pressure, means in [(10, (50, 58)), (20, (62, 54))]:
        for temperature, mean in zip((150, 180), means):
            for offset in (-1, 0, 1):
                part = len(rows) + 1
                rows.append((part, temperature, pressure, mean + offset))
    return pd.DataFrame(rows, columns=["part", "temperature", "pressure", "strength"])


def test_automatic_interpretation_preserves_conditional_plus_minus_eight():
    data = _strength()
    audit = doe.audit_experiment(
        data,
        "strength",
        ["temperature", "pressure"],
        unit="part",
        randomized_by={"temperature": "part", "pressure": "part"},
    )
    result = doe.analyze_experiment(
        data,
        "strength",
        ["temperature", "pressure"],
        randomized_by={"temperature": "part", "pressure": "part"},
        practical_difference=5,
    )
    interpretation = doe.interpret_analysis(result, audit=audit, measurement_unit="MPa")

    assert interpretation.decision == "confirm"
    assert "+8 MPa" in interpretation.narrative
    assert "-8 MPa" in interpretation.narrative
    assert "promedio marginal es +0 MPa" in interpretation.narrative
    assert any(
        claim.source.startswith("comparisons") for claim in interpretation.claims
    )


def test_missing_unit_blocks_replication_but_keeps_the_reason():
    data = _strength().drop(columns="part")
    audit = doe.audit_experiment(data, "strength", ["temperature", "pressure"])

    assert any(issue.code == "missing_experimental_unit" for issue in audit.issues)
    assert not audit.usable_for_interpretation
    assert "réplicas independientes" in audit.summary()


def test_missing_cell_reports_the_contrast_that_is_not_estimable():
    data = pd.DataFrame(
        {
            "piece": [1, 2, 3, 4, 5],
            "A": ["low", "low", "low", "high", "high"],
            "B": ["low", "high", "low", "low", "low"],
            "y": [1, 2, 1, 3, 3],
        }
    )
    audit = doe.audit_experiment(data, "y", ["A", "B"], unit="piece")
    result = doe.analyze_experiment(data, "y", ["A", "B"])
    interpretation = doe.interpret_analysis(result, audit=audit)

    assert "A:B" in audit.blocked_contrasts
    assert interpretation.decision == "review_data"
    assert "deja de ser estimable" in interpretation.narrative


def test_plan_crossing_is_invariant_to_row_order():
    planned = pd.DataFrame(
        {"run": [1, 2, 3], "A": ["low", "low", "high"], "y": [0, 0, 0]}
    )
    executed = planned.iloc[[2, 0, 1]].copy()
    executed.loc[executed["run"] == 2, "A"] = "high"
    table = doe.compare_plan_execution(planned, executed, factors=["A"], run="run")

    assert table.set_index("run").loc[2, "status"] == "changed"
    assert set(table["run"]) == {1, 2, 3}


def test_fit_audit_keeps_run_and_never_infers_order():
    data = pd.DataFrame(
        {
            "run": [4, 1, 3, 2, 5, 6],
            "order": [4, 1, 3, 2, 5, 6],
            "x": [0, 1, 2, 3, 4, 5],
            "y": [0, 2, 4, 6, 8, 50],
        }
    )
    fitted = doe.fit(data, "y", "x")
    with pytest.raises(ValueError):
        plots.run_order_plot(doe.audit_fit(fitted).diagnostics)
    audited = doe.audit_fit(fitted, run="run", order="order")

    assert set(audited.diagnostics["run"]) == {1, 2, 3, 4, 5, 6}
    assert audited.diagnostics["influential"].any()
    assert any(issue.code == "influential_observation" for issue in audited.issues)
    assert len(plots.residual_diagnostics_plot(audited, order="order").axes) == 6


def test_mean_and_new_unit_prediction_intervals_are_distinct():
    data = pd.DataFrame({"x": [0, 1, 2, 3, 4], "y": [0, 1, 2, 3, 4]})
    result = doe.interpret_model(doe.fit(data, "y", "x"), pd.DataFrame({"x": [2]}))

    assert any(claim.kind == "mean_interval" for claim in result.claims)
    assert any(claim.kind == "prediction_interval" for claim in result.claims)
    assert "pieza nueva" in result.narrative
