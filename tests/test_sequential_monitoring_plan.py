import json

import numpy as np
import pytest
from scipy.stats import norm

from doe4all.ab import MetricSpec
from doe4all.sequential import (
    ExploratoryStatus,
    MonitoringPlan,
    SequentialProtocol,
    lan_de_mets_alpha_spending,
    obrien_fleming_boundaries,
    plan_monitoring,
    validate_review_schedule,
)


def _monitoring_protocol(*, schedule=()):
    return SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="user_id",
        analysis_unit="user_id",
        option="monitoring",
        primary_metric=MetricSpec("conversion", response="converted"),
        review_schedule=schedule,
    )


def test_default_review_schedule_and_lan_de_mets_spending_are_validated():
    schedule = validate_review_schedule()
    assert schedule == (0.5, 0.75, 1.0)

    spent = lan_de_mets_alpha_spending(schedule, alpha=0.05)
    assert spent[-1] == pytest.approx(0.05)
    assert all(left <= right for left, right in zip(spent, spent[1:]))
    assert all(0 <= value <= 0.05 for value in spent)
    assert spent == pytest.approx(
        (
            0.005574596680784305,
            0.023625121317601305,
            0.05,
        )
    )


def test_review_schedule_rejects_unsorted_or_nonfinal_looks():
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_review_schedule((0.5, 0.5, 1.0))
    with pytest.raises(ValueError, match="final 1.0"):
        validate_review_schedule((0.5, 0.75))
    with pytest.raises(ValueError, match=r"in \(0, 1\]"):
        validate_review_schedule((0.0, 1.0))


def test_obrien_fleming_boundaries_match_independent_reference():
    schedule = (0.5, 0.75, 1.0)
    boundaries = obrien_fleming_boundaries(schedule, alpha=0.05)
    expected = tuple(norm.isf(0.05 / 2) / np.sqrt(schedule))
    assert boundaries == pytest.approx(expected)
    assert boundaries == pytest.approx(
        (2.771807648699362, 2.263171468152342, 1.959963984540054)
    )

    one_sided = obrien_fleming_boundaries(schedule, alpha=0.05, alternative="one-sided")
    assert one_sided == pytest.approx(tuple(norm.isf(0.05) / np.sqrt(schedule)))


def test_plan_monitoring_calculates_look_sizes_and_serializes():
    plan = plan_monitoring(_monitoring_protocol(), maximum_sample_size=1000)

    assert isinstance(plan, MonitoringPlan)
    assert plan.review_schedule == (0.5, 0.75, 1.0)
    assert plan.sample_sizes == (500, 750, 1000)
    assert plan.alpha_spending[-1] == pytest.approx(0.05)
    assert plan.boundaries[0] > plan.boundaries[1] > plan.boundaries[2]
    assert plan.incremental_alpha[0] == pytest.approx(plan.alpha_spending[0])
    assert sum(plan.incremental_alpha) == pytest.approx(0.05)

    restored = MonitoringPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert restored == plan


def test_plan_monitoring_uses_protocol_schedule_and_rejects_invalid_method():
    protocol = _monitoring_protocol(schedule=(0.4, 0.8, 1.0))
    plan = plan_monitoring(protocol, maximum_sample_size=101)
    assert plan.review_schedule == (0.4, 0.8, 1.0)
    assert plan.sample_sizes == (41, 81, 101)

    with pytest.raises(ValueError, match="unsupported spending_method"):
        plan_monitoring(
            _monitoring_protocol(), maximum_sample_size=100, spending="pocock"
        )


def test_plan_monitoring_requires_maximum_sample_size_for_unsized_protocol():
    with pytest.raises(ValueError, match="maximum_sample_size"):
        plan_monitoring(_monitoring_protocol())


def test_unscheduled_confirmatory_look_is_rejected_or_explicitly_exploratory():
    plan = plan_monitoring(_monitoring_protocol(), maximum_sample_size=1000)

    with pytest.raises(ValueError, match="outside the confirmatory review schedule"):
        plan.validate_look(0.60)

    exploratory = plan.validate_look(0.60, confirmatory=False)
    assert isinstance(exploratory, ExploratoryStatus)
    assert exploratory.status == "exploratory"
    assert not exploratory.error_controlled
    assert "0.6" in exploratory.reasons[0]


def test_unsupported_monitoring_combination_can_be_labeled_exploratory():
    protocol = SequentialProtocol(
        variants=("control", "new", "newer"),
        control="control",
        allocation={"control": 1, "new": 1, "newer": 1},
        assignment_unit="user_id",
        analysis_unit="user_id",
        option="monitoring",
        primary_metric=MetricSpec("conversion", response="converted"),
    )

    with pytest.raises(ValueError, match="multiple variants"):
        plan_monitoring(protocol, maximum_sample_size=1000)

    plan = plan_monitoring(
        protocol,
        maximum_sample_size=1000,
        allow_exploratory=True,
        segments=("country",),
    )
    assert plan.status == "exploratory"
    assert plan.exploratory
    assert not plan.error_controlled
    assert any("jointly calibrated" in reason for reason in plan.exploratory_reasons)
    restored = MonitoringPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert restored == plan
