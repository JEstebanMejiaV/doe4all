import numpy as np
import pandas as pd
import pytest

import doe4all as doe


def test_generalized_subset_balances_mixed_levels():
    design = doe.generalized_subset(
        {"a": [0, 1], "b": ["x", "y", "z"]}, n_runs=4, seed=2
    )

    assert design.shape == (4, 2)
    assert set(design["a"]) == {0, 1}
    assert set(design["b"]) == {"x", "y", "z"}
    assert not design.duplicated().any()


def test_block_full_factorial_and_blocked_ccd():
    blocked = doe.block_full_factorial({"a": [-1, 1], "b": [-1, 1]}, 2, seed=1)
    assert len(blocked) == 8
    assert blocked["block"].nunique() == 2
    assert blocked.groupby("block").size().eq(4).all()
    assert list(blocked["run"]) == list(range(1, 9))

    ccd = doe.blocked_central_composite(2, n_blocks=2, center=2, seed=1)
    assert len(ccd) == 4 + 4 + 2
    assert set(ccd["block"]) == {1, 2}
    assert list(ccd["run"]) == list(range(1, len(ccd) + 1))


def test_repeat_center_and_scaling():
    design = doe.full_factorial({"a": [-1, 1], "b": [-1, 1]})
    repeated = doe.repeat_center(design, 3)
    assert len(repeated) == 7
    assert (repeated.iloc[-3:] == 0).all().all()

    unit = pd.DataFrame({"x": [0.0, 0.5, 1.0], "y": [1.0, 0.0, 0.25]})
    scaled = doe.scale_samples(unit, {"x": (10, 20), "y": (-2, 2)})
    assert scaled.iloc[0].to_dict() == {"x": 10.0, "y": 2.0}
    assert scaled.iloc[2].to_dict() == {"x": 20.0, "y": -1.0}
    with pytest.raises(ValueError):
        doe.scale_samples(unit.assign(x=2), {"x": (0, 1), "y": (0, 1)})


def test_supersaturated_design_is_coded_and_run_limited():
    design = doe.supersaturated_design(8, 6, seed=3, n_candidates=100)
    assert design.shape == (6, 8)
    assert np.isin(design.to_numpy(), [-1, 1]).all()
    assert (design.nunique() == 2).all()
    with pytest.raises(ValueError):
        doe.supersaturated_design(4, 5)


def test_extreme_vertices_respect_mixture_constraints():
    vertices = doe.extreme_vertices(
        {"x1": (0, 1), "x2": (0, 1), "x3": (0, 1)},
        constraints=[({"x1": 1, "x2": 1}, "<=", 0.75)],
    )
    assert len(vertices) == 3
    assert np.allclose(vertices.sum(axis=1), 1.0)
    assert (vertices["x1"] + vertices["x2"] <= 0.75 + 1e-8).all()
