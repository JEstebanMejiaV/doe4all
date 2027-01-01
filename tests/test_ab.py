import numpy as np
import pandas as pd
import pytest

import doe4all as doe
from doe4all import ab


def _plan():
    return doe.plan_ab_test(
        ["control", "B", "C"],
        control="control",
        baseline_rate=0.04,
        minimum_detectable_effect=0.004,
        power=0.8,
        alpha=0.05,
        eligible_traffic_per_day=1000,
        observation_window_days=7,
    )


def test_plan_reports_allocation_duration_and_sensitivity():
    plan = _plan()
    assert isinstance(plan, doe.ABPlan)
    assert plan.sample_size_per_variant > 0
    assert plan.total_sample_size >= 3 * plan.sample_size_per_variant
    assert plan.duration_days == plan.assignment_window_days + 7
    assert set(plan.sensitivity.columns) == {
        "baseline_factor",
        "effect_factor",
        "sample_size_per_variant",
    }
    assert doe.ABTestSpec(variants=["A", "B"], control="A").allocation == {
        "A": 0.5,
        "B": 0.5,
    }


def test_assignment_is_reproducible_and_keeps_columns_separate():
    first = doe.assign_variants(100, plan=_plan(), seed=12)
    second = doe.assign_variants(100, plan=_plan(), seed=12)
    pd.testing.assert_frame_equal(first, second)
    assert {"variant", "exposure_variant", "outcome", "eligible"} <= set(first)
    assert first["variant"].notna().all()
    exposure = pd.DataFrame({"unit_id": [0, 1], "exposure_variant": ["control", "B"]})
    outcomes = pd.DataFrame({"unit_id": [0], "outcome": [True]})
    attached = doe.record_outcomes(doe.record_exposure(first, exposure), outcomes)
    assert attached.loc[attached.unit_id == 0, "variant"].iloc[0] == "control"
    assert bool(attached.loc[attached.unit_id == 0, "outcome"].iloc[0])


def test_audit_flags_srm_crossover_and_pending_outcomes():
    frame = pd.DataFrame(
        {
            "unit_id": range(12),
            "variant": ["control"] * 11 + ["B"],
            "exposed": [True] * 12,
            "exposure_variant": ["control"] * 11 + ["B"],
            "outcome": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, np.nan, np.nan],
        }
    )
    frame.loc[11, "exposure_variant"] = "control"
    audit = doe.audit_ab_test(
        frame,
        doe.ABTestSpec(["control", "B"], "control", baseline_rate=0.1),
    )
    codes = {issue.code for issue in audit.issues}
    assert "sample_ratio_mismatch" in codes
    assert "pending_outcome" in codes
    assert audit.status == "review_data"


def test_conversion_analysis_uses_original_assignment_and_holm():
    rows = []
    for variant, successes in [("control", 20), ("B", 32), ("C", 20)]:
        rows.extend(
            {"variant": variant, "outcome": int(i < successes)} for i in range(100)
        )
    result = doe.analyze_ab_test(
        pd.DataFrame(rows),
        doe.ABTestSpec(
            ["control", "B", "C"],
            "control",
            metrics=(
                doe.MetricSpec("purchase", response="outcome", minimum_benefit=0.03),
            ),
        ),
    )
    assert isinstance(result, doe.ABAnalysis)
    assert set(result.contrasts["treatment"]) == {"B", "C"}
    assert set(result.contrasts["interval_scope"]) == {"simultaneous"}
    assert result.contrasts.loc[result.contrasts.treatment == "B", "estimate"].iloc[
        0
    ] == pytest.approx(0.12)
    assert result.contrasts.loc[
        result.contrasts.treatment == "B", "relative_effect"
    ].iloc[0] == pytest.approx(0.6)
    assert result.decision in {"adopt", "inconclusive", "reject"}
    segmented = doe.analyze_ab_test(
        pd.DataFrame(rows).assign(device=["mobile", "desktop"] * 150),
        doe.ABTestSpec(["control", "B", "C"], "control"),
        segments=["device"],
    )
    assert "segment" in segmented.contrasts
    assert segmented.contrasts.loc[
        segmented.contrasts["segment"].notna(), "exploratory"
    ].all()


def test_mean_analysis_is_welch_and_zero_control_relative_is_undefined():
    data = pd.DataFrame(
        {
            "variant": ["control"] * 4 + ["new"] * 4,
            "outcome": [0.0, 0.0, 0.0, 0.0, 2.0, 2.5, 1.5, 2.0],
        }
    )
    result = doe.analyze_ab_test(
        data,
        doe.ABTestSpec(
            ["control", "new"],
            "control",
            metrics=(doe.MetricSpec("value", kind="mean", response="outcome"),),
        ),
    )
    row = result.contrasts.iloc[0]
    assert row["interval_method"] == "welch_t"
    assert np.isnan(row["relative_effect"])
    assert any("undefined" in warning for warning in result.warnings)


def test_aa_check_can_be_run_separately():
    data = pd.DataFrame({"variant": np.repeat(["A", "B"], 20), "outcome": [0, 1] * 20})
    aa = doe.aa_test(data)
    assert aa.loc[0, "test"] == "aa_conversion"
    assert bool(aa.loc[0, "passed"])
    assert callable(ab.plan_test)


def test_new_ab_exports_are_available():
    names = [
        "MetricSpec",
        "GuardrailMetric",
        "ABTestSpec",
        "ABSpec",
        "ABPlan",
        "ABIssue",
        "ABAudit",
        "ABAnalysis",
        "ABResult",
        "plan_ab_test",
        "plan_test",
        "assign_variants",
        "assign",
        "import_assignment",
        "record_exposure",
        "record_outcomes",
        "attach_exposure",
        "attach_outcomes",
        "audit_ab_test",
        "audit",
        "analyze_ab_test",
        "analyze",
        "aa_test",
        "run_aa_test",
    ]
    assert all(hasattr(doe, name) for name in names)
