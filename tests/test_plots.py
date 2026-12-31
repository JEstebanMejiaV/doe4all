import builtins

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import doe4all as doe  # noqa: E402
from doe4all import plots  # noqa: E402


@pytest.fixture
def model():
    design = doe.central_composite(2, center=3)
    design["y"] = (
        5
        + design["x1"]
        - 2 * design["x2"]
        - design["x1"] ** 2
        + 0.5 * design["x1"] * design["x2"]
    )
    design["y"] += np.random.default_rng(0).normal(scale=0.1, size=len(design))
    return design, doe.fit(design, "y", "x1 + x2 + x1:x2 + I(x1**2) + I(x2**2)")


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def test_effect_plots(model):
    eff = doe.factorial_effects(
        doe.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]}), np.arange(8.0)
    )
    assert plots.normal_plot(eff) is not None
    ax = plots.half_normal_plot(eff["effect"])
    assert ax.get_xlabel() == "|Effect|"


def test_main_and_interaction_plots():
    df = doe.full_factorial({"A": ["lo", "hi"], "B": ["lo", "hi"]}, replicates=2)
    df["y"] = np.arange(len(df), dtype=float)
    fig = plots.main_effects_plot(df, "y", ["A", "B"])
    assert len(fig.axes) == 2
    ax = plots.interaction_plot(df, "y", "A", "B")
    assert len(ax.lines) == 2


def test_residual_and_contour(model):
    _, f = model
    assert len(plots.residual_plots(f).axes) == 2
    assert plots.contour_plot(f, "x1", "x2") is not None


def test_balance_plot():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])
    t = np.arange(60) % 2
    tab = doe.balance_table(X, t)
    assert plots.balance_plot(tab, tab) is not None


def test_balance_plot_labels_separated_groups_without_a_zero_marker():
    t = [0, 0, 1, 1]
    with pytest.warns(UserWarning, match="separation"):
        before = doe.balance_table(pd.DataFrame({"arm": t}), t)
    after = doe.balance_table(pd.DataFrame({"arm": [0, 1, 0, 1]}), t)
    ax = plots.balance_plot(before, after)
    assert "separated before" in ax.get_yticklabels()[0].get_text()
    assert len(ax.collections[0].get_offsets()) == 0
    assert len(ax.collections[1].get_offsets()) == 1


def test_import_error_without_matplotlib(monkeypatch):
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("matplotlib"):
            raise ImportError("no matplotlib")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match="doe4all\\[plots\\]"):
        plots.normal_plot(pd.Series([1.0, 2.0, 3.0]))


def test_pareto_and_fds_plots():
    eff = doe.factorial_effects(
        doe.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]}), np.arange(8.0)
    )["effect"]
    ax = plots.pareto_plot(eff, margin=1.0)
    assert len(ax.patches) == len(eff)
    assert not plots.pareto_plot(eff, margin=np.nan).lines
    heights = [p.get_height() for p in ax.patches]
    assert heights == sorted(heights, reverse=True)
    design = doe.central_composite(2, center=3)
    curve = doe.fds_curve(design, "x1 + x2", n_samples=200, seed=0)
    assert len(plots.fds_plot(curve).lines) == 1
    two = plots.fds_plot({"a": curve, "b": curve})
    assert len(two.lines) == 2
