import numpy as np
import pandas as pd
import pytest

import doe4all as doe
from doe4all import causal


def test_staggered_did_recovers_two_by_two_estimator():
    data = pd.DataFrame(
        {
            "unit": [0, 0, 1, 1, 2, 2, 3, 3],
            "period": [0, 1] * 4,
            "treated": [0, 1, 0, 1, 0, 0, 0, 0],
            "y": [1, 5, 2, 6, 10, 11, 20, 21],
        }
    )
    result = doe.staggered_did(
        data,
        unit="unit",
        time="period",
        outcome="y",
        treatment="treated",
        cluster="unit",
        min_clusters=1,
    )
    assert result.att_gt.loc[0, "estimate"] == pytest.approx(3.0)
    assert result.event_study.loc[result.event_study.event_time == 0, "estimate"].iloc[
        0
    ] == pytest.approx(3.0)
    assert result.audit.valid


def _cohort_panel(include_never=True):
    rows = []
    for unit in range(9 if include_never else 6):
        cohort = 1 if unit < 3 else (2 if unit < 6 else None)
        for period in range(4):
            treated = cohort is not None and period >= cohort
            effect = 0 if not treated else 2 * (period - cohort + 1)
            rows.append(
                {
                    "store": unit,
                    "month": period,
                    "adopted": int(treated),
                    "cohort": cohort,
                    "sales": 100 + unit + period + effect,
                }
            )
    return pd.DataFrame(rows)


def test_cohorts_and_event_times_keep_composition_visible():
    result = doe.analyze_staggered_did(
        _cohort_panel(),
        unit="store",
        time="month",
        outcome="sales",
        treatment="adopted",
        cluster="store",
        min_clusters=1,
    )
    assert set(result.att_gt["cohort"].dropna()) == {1, 2}
    assert {"n_control", "n_control_clusters", "comparison", "reason"} <= set(
        result.att_gt
    )
    assert set(result.event_study["event_time"]) >= {0, 1}
    assert result.event_study["n_cohorts"].min() >= 1


def test_no_never_treated_reports_unestimated_late_periods():
    result = doe.staggered_did(
        _cohort_panel(include_never=False),
        unit="store",
        time="month",
        outcome="sales",
        treatment="adopted",
        cluster="store",
        comparison="never_treated",
        min_clusters=1,
    )
    missing = result.att_gt.loc[result.att_gt["reason"] == "no_valid_control"]
    assert not missing.empty
    assert missing["estimate"].isna().all()


def test_validation_detects_missing_periods_and_reversible_treatment():
    data = _cohort_panel().drop(index=2).copy()
    data.loc[data.store == 0, "adopted"] = [0, 1, 0]
    audit = doe.validate_panel(
        data,
        unit="store",
        time="month",
        outcome="sales",
        treatment="adopted",
    )
    assert not audit.valid
    assert any("missing periods" in issue for issue in audit.issues)
    assert any("switches treatment off" in issue for issue in audit.issues)


def test_placebo_and_plot_helpers():
    result = doe.staggered_did(
        _cohort_panel(),
        unit="store",
        time="month",
        outcome="sales",
        treatment="adopted",
        cluster="store",
        min_clusters=1,
    )
    placebo = doe.placebo_test(
        _cohort_panel(),
        placebo_periods=[0],
        unit="store",
        time="month",
        outcome="sales",
        treatment="adopted",
    )
    assert list(placebo.columns) == ["placebo_period", "estimate", "valid", "warnings"]
    import matplotlib

    matplotlib.use("Agg")
    assert doe.plot_event_study(result) is not None
    assert callable(causal.did_staggered)


def test_causal_exports_are_available():
    names = [
        "PanelAudit",
        "StaggeredDIDResult",
        "DIDResult",
        "validate_panel",
        "validate_did_panel",
        "staggered_did",
        "analyze_staggered_did",
        "did_staggered",
        "placebo_test",
        "plot_staggered_did",
        "plot_event_study",
    ]
    assert all(hasattr(doe, name) for name in names)
