"""Checks for distinct populations, score equations and observational reports."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import doe4all as doe
from doe4all import observational as obs


def trial(**kwargs):
    return replace(
        doe.TargetTrial(
            "Active users",
            "2026-01-01",
            "adopted",
            "Adopt",
            "Wait",
            ("experience",),
            "week 4",
            "output",
            "Missing visit",
            post_treatment=("week_2",),
        ),
        **kwargs,
    )


def test_protocol():
    with pytest.raises(ValueError, match="post-treatment"):
        trial(covariates=["week_2"])
    for kw in [
        dict(baseline=""),
        dict(contrast="unknown"),
        dict(covariates=["output"]),
    ]:
        with pytest.raises(ValueError):
            trial(**kw)


def test_ipw_targets_and_sandwich():
    # Replicate the 20-row example so the small logistic ridge penalty
    # has negligible influence relative to the unpenalized reference.
    x = pd.DataFrame({"x": np.repeat([0, 1], 100)})
    d = np.array([1] * 20 + [0] * 80 + [1] * 80 + [0] * 20)
    y = 10 + 3 * x.x.to_numpy() + d * (2 + 4 * x.x.to_numpy()) + np.tile([-1, 1], 100)
    p = 0.2 + 0.6 * x.x.to_numpy()
    mu0 = 10 + 3 * x.x.to_numpy()
    mu1 = mu0 + 2 + 4 * x.x.to_numpy()
    for target, truth in [("ATE", 4.0), ("ATT", 5.2)]:
        r = doe.ipw_effect(y, x, d, target=target)
        assert isinstance(r, doe.EffectEstimate)
        assert r.estimate == pytest.approx(truth, abs=1e-5)
        # Saturated logistic fit reduces to the two empirical stratum rates.
        expected = (
            mu1 - mu0 - 4 + d * (y - mu1) / p - (1 - d) * (y - mu0) / (1 - p)
            if target == "ATE"
            else (d * (y - mu0 - 5.2) - (1 - d) * p / (1 - p) * (y - mu0)) / d.mean()
        )
        np.testing.assert_allclose(r.influence, expected, atol=3e-5)
        assert r.se == pytest.approx(np.linalg.norm(expected) / len(y), abs=1e-5)
        known = doe.ipw_effect(y, x, d, ps=p, target=target)
        assert known.estimate == pytest.approx(truth)
        assert known.ci[0] < truth < known.ci[1]
        assert not np.allclose(r.influence, known.influence)


def test_crossfit_scores_and_no_outcome_leakage():
    data = doe.simulate_adoption(300, seed=8)
    x, d, y = data[["experience"]], data.adopted, data.output
    a = doe.crossfit_aipw(y, x, d, n_folds=3, seed=6)
    assert len(np.unique(a.folds)) == 3
    score = (
        a.mu1
        - a.mu0
        + d * (y - a.mu1) / a.scores
        - (1 - d) * (y - a.mu0) / (1 - a.scores)
    )
    np.testing.assert_allclose(a.influence, score - score.mean(), atol=1e-12)
    assert a.se == pytest.approx(score.std(ddof=0) / np.sqrt(len(y)))
    mask = a.folds == 1
    b = doe.crossfit_aipw(y + 1000 * mask, x, d, n_folds=3, seed=6)
    np.testing.assert_array_equal(a.mu1[mask], b.mu1[mask])
    np.testing.assert_array_equal(a.mu0[mask], b.mu0[mask])
    assert not np.allclose(a.mu1[~mask], b.mu1[~mask])
    with pytest.raises(ValueError):
        doe.crossfit_aipw(y, x, d, n_folds=1)


def test_bootstrap_refits(monkeypatch):
    data = doe.simulate_adoption(200, seed=4)
    original = obs.propensity_scores
    seen = []

    def traced(x, d):
        seen.append(d.copy())
        return original(x, d)

    monkeypatch.setattr(obs, "propensity_scores", traced)
    fit = doe.ipw_effect(
        data.output,
        data[["experience"]],
        data.adopted,
        target="ATT",
        n_boot=15,
        seed=10,
    )
    assert len(seen) == 16 and not np.array_equal(seen[0], seen[1])
    assert fit.bootstrap[0] < fit.bootstrap[1]


def test_no_overlap_and_explicit_new_population():
    users = doe.simulate_adoption(100, scenario="no_support", seed=8)
    result = doe.observational_report(users, trial())
    assert isinstance(result, doe.ObservationalReport)
    assert (
        result.status == "no support" and result.effects.empty and result.matching.empty
    )
    assert "different question" in result.summary()
    assert doe.observational_report(
        users, trial(), ps=np.full(len(users), 0.5)
    ).effects.empty
    restricted = doe.observational_report(users, trial(), restrict_to_overlap=True)
    assert restricted.effects.empty
    d = [0, 0, 0, 1, 1, 1]
    data = pd.DataFrame(
        dict(adopted=d, experience=[0, 0, 1, 0, 1, 1], output=[1, 2, 3, 4, 5, 6]),
        index=list("abcdef"),
    )
    args = dict(ps=[0.1, 0.3, 0.7, 0.3, 0.7, 0.9])
    assert doe.observational_report(data, trial(), **args).effects.empty
    r = doe.observational_report(data, trial(), restrict_to_overlap=True, **args)
    assert r.units.index[r.units.selected].tolist() == list("bcde")
    assert "subset" in r.population and len(r.effects) == 2
    assert r.units.loc[["a", "f"], "weight_IPW"].eq(0).all()


def test_internal_support_gap_and_empty_caliper():
    data = pd.DataFrame(
        dict(
            adopted=[0, 0, 0, 1, 1, 1],
            experience=[0, 0, 1, 0, 1, 1],
            output=np.arange(6),
        )
    )
    ps = [0.1, 0.11, 0.9, 0.2, 0.5, 0.8]
    att = trial(contrast="ATT")
    report = doe.observational_report(data, att, ps=ps, calipers=[0.01])
    assert report.matching.retained.iloc[0] == 0
    assert report.matching.estimate.isna().all()
    blocked = doe.observational_report(data, att, ps=ps, support_caliper=0.15)
    assert blocked.effects.empty and blocked.status == "no support"
    assert not blocked.units.in_overlap.iloc[4]


def test_matching_reuse_and_labels():
    data = pd.DataFrame(
        dict(
            adopted=[0, 0, 0, 1, 1, 1, 1],
            experience=[0, 1, 1, 0, 0, 1, 1],
            output=np.arange(7),
        ),
        index=list("abcdefg"),
    )
    r = doe.observational_report(
        data,
        trial(contrast="ATT"),
        ps=[0.2, 0.6, 0.9, 0.2, 0.21, 0.5, 0.6],
        calipers=[0.02, 0.2],
    )
    assert r.effects.target.tolist() == ["ATT"]
    assert r.matching.retained.tolist() == [3, 4]
    assert r.matching.reused_controls.iloc[0] == 1
    assert r.matching.population.iloc[0].startswith("ATT in retained")
    assert "lower" not in r.matching
    assert r.pairs.query("caliper==.02").treated_id.tolist() == list("deg")
    controls = r.diagnostics.query("method=='match_0.02' and arm==0").iloc[0]
    assert controls.ess == pytest.approx(9 / 5)
    assert controls.discarded == 1


def test_ordered_matching_preserves_first_original_control():
    rng = np.random.default_rng(27)
    for _ in range(50):
        p = rng.choice([0.0, 1e-300, 0.25, 0.5, 0.75, 1.0], size=100)
        d = rng.permutation(np.arange(100) % 2)
        a, b = np.flatnonzero(d), np.flatnonzero(1 - d)
        ref = b[np.abs(p[a, None] - p[b]).argmin(axis=1)]
        np.testing.assert_array_equal(doe.match_nearest(p, d).control_idx, ref)
    # A full distance matrix here would require 20 GB.
    p = np.linspace(0, 1, 100000)
    assert len(doe.match_nearest(p, np.arange(len(p)) % 2)) == 50000


def test_missing_outcomes_and_fragility(tmp_path):
    users = doe.simulate_adoption(800, scenario="missing", seed=34)
    trial_report = doe.observational_report(
        users,
        trial(),
        visits={"week 2": "week_2"},
        missing_deltas=[(-40, 0), (1, 0)],
        hidden=[(0.9, 0.1, 10)],
        threshold=2,
    )
    assert len(trial_report.losses) == 4
    assert trial_report.losses.iloc[2:].missing.sum() == users.output.isna().sum()
    assert trial_report.effects.lower.isna().all()
    assert trial_report.missing.query("treated_shift == -40").decision_changed.all()
    assert trial_report.missing.query("treated_shift == -40").sign_changed.all()
    assert trial_report.status == "sensitive"
    assert trial_report.sensitivity.query(
        "scenario=='unmeasured confounder'"
    ).sign_changed.all()
    text = trial_report.to_markdown(tmp_path / "report.md")
    assert (
        text.index("Who is comparable")
        < text.index("Effect for")
        < text.index("Assumptions that")
    )
    for s in ("consistency", "no residual confounding", "positivity", "balance alone"):
        assert s in text.lower()
    users.loc[users.adopted == 1, "output"] = np.nan
    assert doe.observational_report(users, trial()).effects.empty


def test_fixed_denominator_plots_and_caps():
    import matplotlib.pyplot as plt

    data = doe.simulate_adoption(400, seed=2)
    x = data[["experience"]]
    t = data.adopted
    report = doe.observational_report(data, trial(), weight_caps=[2], trim=[0.3])
    cap, trim = report.sensitivity.iloc[0], report.sensitivity.iloc[1]
    assert cap.excluded == 0 and cap.capped > 0
    assert trim.excluded > 0 and trim.capped == 0
    for method in ("IPW", "AIPW"):
        w = report.units["weight_" + method]
        b = doe.balance_table(x, t, w, fixed_denominator=True)
        r = report.balance.query("method==@method").iloc[0]
        assert r.after == pytest.approx(b.smd.iloc[0])
        assert r.before == pytest.approx(
            doe.standardized_mean_difference(data.experience, t)
        )
        fig = report.plot(method)
        assert len(fig.axes) == 2
        plt.close(fig)


def test_estimators_recover_distinct_targets_over_repeated_adoption():
    values = []
    matched = []
    for seed in range(50):
        data = doe.simulate_adoption(1000, seed=seed, balanced=False)
        args = (data.output, data[["experience"]], data.adopted)
        att = doe.ipw_effect(*args, target="ATT")
        pairs = doe.match_nearest(att.scores, data.adopted, caliper=0.02)
        assert len(pairs) == data.adopted.sum()
        y = data.output.to_numpy()
        matched.append((y[pairs.treated_idx] - y[pairs.control_idx]).mean())
        values.append(
            [
                doe.ipw_effect(*args).estimate,
                att.estimate,
                doe.crossfit_aipw(*args, n_folds=2, seed=seed).estimate,
            ]
        )
    np.testing.assert_allclose(np.mean(values, axis=0), [4.0, 5.2, 4.0], atol=0.07)
    # Two unique controls give much larger between-cohort variation.
    mc_se = np.std(matched, ddof=1) / np.sqrt(len(matched))
    assert abs(np.mean(matched) - 5.2) < 3 * mc_se


def test_case_07_published_operating_characteristics():
    docs = Path(__file__).resolve().parents[1] / "docs"
    results = pd.read_csv(docs / "notebooks" / "observational-validation.csv")
    assert len(results) == 16 and results.reps.eq(10000).all()
    stopped = results.query("scenario=='no_support'")
    assert len(stopped) == 4 and stopped.stopped.eq(10000).all()
    assert (
        stopped[["bias", "coverage", "ess_control", "ess_treated"]].isna().all().all()
    )
    valid = results.query("scenario!='no_support'")
    assert valid.estimated.eq(10000).all()
    assert valid.ess_treated.gt(0).all() and valid.ess_control.gt(0).all()
    np.testing.assert_allclose(valid.truth, np.where(valid.target == "ATE", 4, 5.2))
    np.testing.assert_allclose(
        valid.bias, np.where(valid.scenario == "hidden", 1.875, 0), atol=0.03
    )
    assert valid.query("method=='matching'").coverage.isna().all()
    intervals = valid.query("method!='matching'")
    assert intervals.query("scenario=='hidden'").coverage.eq(0).all()
    assert intervals.query("scenario!='hidden'").coverage.between(0.93, 0.97).all()
