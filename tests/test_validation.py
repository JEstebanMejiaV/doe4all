"""Planning validation and benchmarks."""

import numpy as np
import pytest

import doe4all as doe


def test_independent_validation():
    study = doe.compare_plans(
        [12, 34, 36],
        minimum_effect=1,
        sigma=1,
        assignment_unit="part",
        budget=950,
        costs=doe.PlanCosts(100, 25),
        seed=42,
        n_sim=0,
    )
    with pytest.raises(ValueError, match="independent"):
        doe.validate_plans(study, seed=42)
    v = doe.validate_plans(study, seed=123)
    assert set(v.runs) == {12, 34}
    checks = v[v.runs == 34].set_index("scenario")
    assert checks.loc["null", "passed"] and checks.loc["minimum_benefit", "passed"]
    assert "target" in checks.loc["losses", "issues"]
    assert np.isfinite(v.coverage_low).all()
    assert v.equals(doe.validate_plans(study, seed=123))


def test_benchmark():
    result = doe.benchmark_planning(n_sim=100, repeats=1)
    assert result.attempts.eq(500).all()
    assert result.attempts_per_second.gt(0).all()
