"""Budget checks, independent power calculations and closeout equivalence."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import doe4all as doe
from doe4all.simulation import _plan_test


def compare(runs=(8, 12, 16), **kwargs):
    args = dict(
        minimum_effect=1,
        sigma=1,
        assignment_unit="part",
        costs=doe.PlanCosts(preparation=100, per_run=25),
        budget=400,
        seed=42,
        n_sim=300,
    )
    return doe.compare_plans(runs, **{**args, **kwargs})


def test_budget_and_required_resources():
    result = compare()
    assert isinstance(result, doe.PlanComparison)
    assert result.plans.total_cost.tolist() == [300, 400, 500]
    assert result.feasible.runs.tolist() == [8, 12]
    assert not result.feasible.meets_target.any()
    assert set(result.simulations.runs) == {8, 12}
    assert result.required_runs == 34 == 2 * doe.sample_size_ttest(1)
    assert result.required_cost == 950
    assert result.additional_runs == 22
    assert result.additional_budget == 550
    assert "below the 80.00% target" in doe.summary(result)
    assert "extra budget 550" in str(result)
    assert result.assumptions["costs"]["preparation"] == 100
    assert result.assumptions["assignment_unit"] == "part"
    assert result.plans.standard_error.to_numpy() == pytest.approx(
        2 / np.sqrt([8, 12, 16])
    )


def test_all_or_no_candidates_affordable_and_analytical_only():
    result = compare(budget=100)
    assert result.feasible.empty and result.simulations.empty
    assert "No candidate" in result.summary()
    result = compare(n_sim=0, minimum_effect=3, budget=500)
    assert result.simulations.empty
    assert result.additional_budget == result.additional_runs == 0
    assert "8 runs" in result.summary()
    huge = compare(minimum_effect=1e-6, n_sim=0)
    assert huge.required_runs is None and huge.additional_budget is None
    assert "search limit" in huge.summary()


def test_costs_and_benefit_by_hand():
    costs = doe.PlanCosts(
        preparation=100,
        per_run=25,
        per_change=2,
        per_reading=3,
        confirmation=20,
        hours_per_run=0.5,
        per_hour=10,
    )
    result = compare(
        [8],
        readings_per_run=2,
        costs=costs,
        budget=422,
        benefit=doe.UnitBenefit(margin_per_unit=2, volume=100, horizon=3),
    )
    # 100 + 8*25 + 7*2 + 16*3 + 20 + 4*10 = 422
    row = result.plans.iloc[0]
    assert row.equipment_hours == 4
    assert row.total_cost == 422
    assert row.net_benefit == 178
    assert row.break_even_units == 211
    assert row.expected_net_benefit == pytest.approx(
        600 * stats.nct.sf(stats.t.ppf(0.975, 6), 6, np.sqrt(2)) - 422
    )
    assert result.required_cost == 100 + 34 * (25 + 6 + 5) + 33 * 2 + 20
    sim = result.simulations.set_index("scenario")
    assert sim.loc["null", "net_benefit"] == -422
    assert np.isinf(sim.loc["null", "break_even_units"])
    for _, scenario in sim.drop(index="null").iterrows():
        assert scenario.gross_benefit == 600
        assert scenario.net_benefit == 178
        assert scenario.break_even_units == 211
        assert scenario.expected_net_benefit == pytest.approx(
            600 * scenario.positive_rate - 422
        )
    assert result.assumptions["benefit"]["volume"] == 100
    assert compare([8], costs=costs, readings_per_run=2, budget=421).feasible.empty


def test_power_matches_noncentral_t_and_simulation():
    result = compare([12], n_sim=10000)
    df, nc = 10, np.sqrt(3)
    critical = stats.t.ppf(0.975, df)
    exact = stats.nct.cdf(-critical, df, nc) + stats.nct.sf(critical, df, nc)
    assert result.plans.analytical_power.iloc[0] == pytest.approx(exact)
    sim = result.simulations.set_index("scenario")
    null = sim.loc["null"]
    assert null.mc_low < 0.05 < null.mc_high < 0.06
    row = sim.loc["minimum_benefit"]
    assert row.n_sim == row.n_valid == 10000
    assert row.mc_low < exact < row.mc_high
    assert row.mc_se == pytest.approx(
        np.sqrt(row.rejection_rate * (1 - row.rejection_rate) / 10000)
    )
    assert abs(row.bias) < 0.02
    assert row.coverage == pytest.approx(0.95, abs=0.01)
    assert sim.loc["losses", "rejection_rate"] < row.rejection_rate
    assert sim.loc["greater_noise", "rejection_rate"] < row.rejection_rate
    assert sim.loc["between_batch", "rejection_rate"] < row.rejection_rate


def test_sized_plan_with_independent_validation_seed():
    sized = compare(n_sim=0)
    validation = compare(
        [sized.required_runs], budget=sized.required_cost, n_sim=10000, seed=123
    )
    sim = validation.simulations.set_index("scenario")
    power = sim.loc["minimum_benefit"]
    assert power.mc_low <= validation.plans.analytical_power.iloc[0] <= power.mc_high
    assert power.rejection_rate >= 0.80 and power.mc_low >= 0.79
    assert sim.loc["null", "mc_high"] <= 0.06
    assert sim.loc["losses", "mc_high"] < 0.80
    coverage = stats.binomtest(
        round(power.coverage * power.n_valid), int(power.n_valid)
    )
    assert coverage.proportion_ci(method="wilson").low >= 0.94


def test_closeout_after_losses_matches_fixed_block_fit():
    x = np.array([[[0, 1, 0, 1], [1, 1, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0]]])
    y = np.array([[[1.0, 3, 2, 4], [10, 11, 9, 6], [3, 4, 7, 8], [2, 6, 2, 8]]])
    keep = np.array([[[1, 1, 1, 1], [1, 0, 1, 1], [0, 0, 0, 0], [0, 1, 0, 0]]], bool)
    data = pd.DataFrame(
        {
            "arm": x[keep],
            "y": y[keep],
            "batch": np.repeat(list("ABCD"), 4)[keep.ravel()],
        }
    )
    fit = doe.fit(data, "y", "arm + batch")
    expected = fit.coefficients.loc["arm"]
    estimate, se, df, p = _plan_test(x, y, keep)
    assert df.item() == 4
    assert estimate.item() == pytest.approx(expected.estimate)
    assert se.item() == pytest.approx(expected.std_error)
    assert p.item() == pytest.approx(expected.p_value)


def test_paired_clusters_and_shared_batch_shift():
    result = compare(
        [24],
        runs_per_unit=2,
        unit_sd=1,
        block_size=2,
        n_sim=10000,
        budget=700,
        batch_sd=100,
    )
    plan = result.plans.iloc[0]
    assert plan.units == 12
    assert plan.standard_error == pytest.approx(np.sqrt(4 * (1 + 1 / 2) / 12))
    critical = stats.t.ppf(0.975, 5)
    nc = 1 / plan.standard_error
    exact = stats.nct.cdf(-critical, 5, nc) + stats.nct.sf(critical, 5, nc)
    assert plan.analytical_power == pytest.approx(exact)
    sim = result.simulations.set_index("scenario")
    for scenario in ["minimum_benefit", "between_batch"]:
        assert sim.loc[scenario, "rejection_rate"] == pytest.approx(exact, abs=0.02)
    n = result.required_runs
    around = compare([n - 4, n], runs_per_unit=2, unit_sd=1, block_size=2, n_sim=0)
    assert around.plans.meets_target.tolist() == [False, True]


def test_failures_and_seed_independent_of_candidate_order():
    args = dict(n_sim=1000, loss_rate=0.5)
    result = compare([4], **args)
    other = compare([8, 4], **args)
    pd.testing.assert_frame_equal(
        result.simulations, other.simulations.tail(5).reset_index(drop=True)
    )
    losses = result.simulations.set_index("scenario").loc["losses"]
    assert 0 < losses.n_failed < losses.n_sim
    assert losses.n_valid + losses.n_failed == losses.n_sim
    hits = round(losses.rejection_rate * losses.n_sim)
    assert losses.rejection_rate == hits / losses.n_sim
    assert (losses.mc_low, losses.mc_high) == pytest.approx(
        stats.binomtest(hits, 1000).proportion_ci(method="wilson")
    )
    failed = (
        compare([4], loss_rate=0.999999).simulations.set_index("scenario").loc["losses"]
    )
    assert failed.n_failed == failed.n_sim
    assert np.isnan(failed.rejection_rate) and np.isnan(failed.mc_low)


def test_measurement_options_use_crossed_rr_components():
    data = pd.DataFrame(
        [(p, o, 3 * p + o + e) for p in range(5) for o in range(3) for e in (-1, 1)],
        columns=["part", "op", "y"],
    )
    gauge = doe.gauge_rr(data, "y", "part", "op")
    options = doe.compare_measurement_options(
        gauge,
        runs=8,
        minimum_effect=2,
        costs=doe.PlanCosts(per_run=10, per_reading=1),
        budget=100,
        instrument_sd_factor=0.5,
        instrument_cost=20,
    ).set_index("option")
    base = options.loc["baseline"]
    repeat = options.loc["repeat_reading"]
    parts = options.loc["additional_parts"]
    upgrade = options.loc["improve_instrument"]
    assert options.total_cost.tolist() == [88, 96, 99, 110, 108]
    assert options.within_budget.tolist() == [True, True, True, False, False]
    assert options.loc["additional_part", "standard_error"] == pytest.approx(
        base.sigma * np.sqrt(1 / 4 + 1 / 5)
    )
    assert base.sigma == pytest.approx(
        gauge.components.loc["Total Variation", "std_dev"]
    )
    assert repeat.part_variance == upgrade.part_variance == base.part_variance
    assert (
        repeat.reproducibility_variance
        == upgrade.reproducibility_variance
        == base.reproducibility_variance
    )
    assert repeat.repeatability_variance == base.repeatability_variance / 2
    assert upgrade.repeatability_variance == base.repeatability_variance / 4
    assert parts.standard_error == pytest.approx(base.standard_error * np.sqrt(8 / 10))
    assert parts.sigma == base.sigma
    assert options.power_gain.iloc[1:].gt(0).all()
    assert repeat.source_addressed == "repeatability"


@pytest.mark.parametrize(
    "args",
    [
        dict(runs=[]),
        dict(runs=[7]),
        dict(runs=[8, 8]),
        dict(sigma=0),
        dict(minimum_effect=np.nan),
        dict(assignment_unit=" "),
        dict(budget=-1),
        dict(block_size=3),
        dict(block_size=6),
        dict(runs_per_unit=3),
        dict(unit_sd=-1),
        dict(noise_multiplier=1),
        dict(loss_rate=1),
        dict(batch_sd=np.inf),
        dict(n_sim=-1),
        dict(alpha=0),
        dict(target_power=1),
        dict(readings_per_run=0),
    ],
)
def test_invalid_plans(args):
    with pytest.raises(ValueError):
        compare(**args)


def test_invalid_financial_inputs():
    with pytest.raises(ValueError, match="per_run"):
        doe.PlanCosts(per_run=-2)
    with pytest.raises(ValueError, match="horizon"):
        doe.UnitBenefit(margin_per_unit=1, volume=100, horizon=np.inf)
