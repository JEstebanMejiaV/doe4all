"""Investment risk and information value."""

import numpy as np
import pytest

import doe4all as doe


def test_hand_calculation():
    plans = doe.compare_plans(
        [8],
        minimum_effect=1,
        sigma=1,
        assignment_unit="part",
        costs=doe.PlanCosts(preparation=10),
        budget=10,
        benefit=doe.UnitBenefit(2, 100, 2),
        seed=3,
    )
    plans.simulations["positive_rate"] = np.where(
        plans.simulations.scenario == "null", 0.1, 0.8
    )
    r = doe.investment_analysis(
        plans,
        prior_benefit=0.5,
        implementation_cost=100,
        opportunity_cost=5,
        false_positive_cost=20,
        false_negative_cost=10,
    ).iloc[0]
    # TP .4, FP .05, FN .1. Payoffs 300, -120, -10. Baseline deploy = 90.
    assert r.expected_npv == pytest.approx(98)
    assert r.roi == pytest.approx(98 / 60)
    assert r.probability_positive_npv == 0.4
    assert r.payback_periods == pytest.approx(62 / 80)
    assert r.evsi == pytest.approx(23) and r.evpi == 60
    assert r.net_value_of_information == pytest.approx(8)
    discounted = doe.investment_analysis(plans, prior_benefit=1, discount_rate=0.1)
    assert discounted.iloc[0].discounted_benefit == pytest.approx(
        200 / 1.1 + 200 / 1.21
    )
    assert discounted.evsi.eq(0).all()
    with pytest.raises(ValueError):
        doe.investment_analysis(plans, prior_benefit=1.1)
