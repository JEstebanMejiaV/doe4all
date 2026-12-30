"""Tests for doe4all.personal.analysis: answers, confidence words and details."""

from __future__ import annotations

import re

import matplotlib
import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

import doe4all
from doe4all.personal.analysis import Verdict, analyze_results, confidence_label
from doe4all.personal.plans import (
    plan_before_after,
    plan_combinations,
    plan_comparison,
)

matplotlib.use("Agg")

_BANNED = ("factor", "level", "p-value", "anova", "hypothesis", "significant")
_STRENGTH = {"unsure": 0, "likely": 1, "clear": 2}
_word = st.text(alphabet="bcdghkmxz", min_size=2, max_size=5)
_noise = st.floats(0.1, 3.0)


def _no_banned(text: str) -> None:
    lowered = text.lower()
    for word in _BANNED:
        assert not re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", lowered), word


@st.composite
def _comparison_numbers(draw, n_options=None):
    k = n_options or draw(st.integers(2, 4))
    options = draw(st.lists(_word, min_size=k, max_size=k, unique=True))
    times = draw(st.integers(2, 8))
    plan = plan_comparison(options, times, seed=draw(st.integers(0, 1000)))
    means = {o: draw(st.floats(-50, 50)) for o in options}
    rng = np.random.default_rng(draw(st.integers(0, 1000)))
    noise = draw(_noise)
    plan.record([means[o] + rng.normal(0, noise) for o in plan.run_sheet["option"]])
    return plan


def _averages(plan, target=None):
    sheet = plan.run_sheet
    out = {}
    for option in plan.choices["option"]:
        values = sheet.loc[sheet["option"] == option, "result"].to_numpy(float)
        out[option] = float(
            np.mean(np.abs(values - target) if target is not None else values)
        )
    return out


# Feature: personal-experiments, Property 8
@given(
    plan=_comparison_numbers(),
    goal=st.sampled_from(["higher", "lower", "target"]),
    t=st.floats(-40, 40),
)
def test_best_option_and_difference_follow_the_goal(plan, goal, t):
    """**Validates: Requirements 7.1, 7.2, 7.6**"""
    target = t if goal == "target" else None
    avg = _averages(plan, target)
    ordered = sorted(avg.values(), reverse=goal == "higher")
    assume(abs(ordered[0] - ordered[1]) > 1e-9)  # no exact tie for first place
    verdict = analyze_results(plan, goal=t if goal == "target" else goal)
    expected = (max if goal == "higher" else min)(avg, key=avg.get)
    assert verdict.best == expected
    assert expected in verdict.answer
    runner_up = ordered[1]
    assert verdict.details["difference"] == pytest.approx(
        abs(avg[expected] - runner_up), abs=1e-9
    )


@st.composite
def _combination_numbers(draw):
    k = draw(st.integers(2, 4))
    names = draw(st.lists(_word, min_size=k, max_size=k, unique=True))
    settings = {f"s{n}": [f"a{n}", f"b{n}"] for n in names}
    times = draw(st.integers(2, 4))
    plan = plan_combinations(settings, times, seed=draw(st.integers(0, 1000)))
    effects = {s: draw(st.floats(-10, 10)) for s in settings}
    rng = np.random.default_rng(draw(st.integers(0, 1000)))
    sheet = plan.run_sheet
    y = 50 + sum(
        effects[s] / 2 * np.where(sheet[s] == settings[s][1], 1, -1) for s in settings
    )
    plan.record(list(y + rng.normal(0, draw(_noise), len(sheet))))
    return plan


# Feature: personal-experiments, Property 9
@given(plan=_combination_numbers(), goal=st.sampled_from(["higher", "lower"]))
def test_combination_effects_match_marginal_averages(plan, goal):
    """**Validates: Requirements 7.3**"""
    verdict = analyze_results(plan, goal=goal)
    sheet = plan.run_sheet
    estimates = verdict.details["estimates"]
    for name, (first, second) in plan.choices.items():
        y = sheet["result"].to_numpy(float)
        marginal = (
            y[(sheet[name] == second).to_numpy()].mean()
            - y[(sheet[name] == first).to_numpy()].mean()
        )
        row = estimates.loc[f"{name}: {second} vs {first}"]
        assert row["estimate"] == pytest.approx(marginal, abs=1e-8)
        if confidence_label(row["p_value"]) != "unsure":
            better = second if (marginal > 0) == (goal == "higher") else first
            worse = first if better == second else second
            assert f"- {name}: '{better}' gives" in verdict.answer
            assert f"than '{worse}'" in verdict.answer


@st.composite
def _before_after_numbers(draw):
    n = draw(st.integers(3, 12))
    plan = plan_before_after([f"p{i}" for i in range(n)])
    rng = np.random.default_rng(draw(st.integers(0, 1000)))
    before = rng.normal(draw(st.floats(-20, 20)), 5, n)
    after = before + draw(st.floats(-5, 5)) + rng.normal(0, draw(_noise), n)
    plan.record(list(before), list(after))
    return plan


# Feature: personal-experiments, Property 10
@given(plan=_before_after_numbers(), goal=st.sampled_from(["higher", "lower"]))
def test_before_after_change_matches_the_data(plan, goal):
    """**Validates: Requirements 7.4**"""
    verdict = analyze_results(plan, goal=goal)
    change = float(np.mean(plan.run_sheet["after"] - plan.run_sheet["before"]))
    assert verdict.details["difference"] == pytest.approx(change, abs=1e-9)
    if verdict.confidence != "unsure":
        assert ("went up" if change > 0 else "went down") in verdict.answer


# Feature: personal-experiments, Property 11
@given(
    k=st.integers(2, 4),
    times=st.integers(2, 12),
    rates=st.lists(st.floats(0, 1), min_size=4, max_size=4),
    seed=st.integers(0, 1000),
)
def test_yes_no_summaries_count_correctly(k, times, rates, seed):
    """**Validates: Requirements 7.5**"""
    options = [f"o{i}" for i in range(k)]
    plan = plan_comparison(options, times, seed=seed)
    rng = np.random.default_rng(seed)
    rate = dict(zip(options, rates))
    plan.record([bool(rng.random() < rate[o]) for o in plan.run_sheet["option"]])
    verdict = analyze_results(plan)
    sheet = plan.run_sheet
    for option in options:
        yes = int(sheet.loc[sheet["option"] == option, "result"].sum())
        assert verdict.summary.loc[option, "yes"] == yes
        assert verdict.summary.loc[option, "trials"] == times
        pct = int(100 * yes / times + 0.5)
        assert f"{option}: yes in {yes} out of {times} ({pct}%)" in verdict.answer


@st.composite
def _any_recorded_plan(draw):
    shape = draw(
        st.sampled_from(["comparison", "combinations", "before_after", "yes_no"])
    )
    if shape == "comparison":
        return draw(_comparison_numbers())
    if shape == "combinations":
        return draw(_combination_numbers())
    if shape == "before_after":
        return draw(_before_after_numbers())
    plan = plan_comparison(["aa", "bb"], draw(st.integers(2, 10)), seed=1)
    plan.record(
        draw(
            st.lists(
                st.booleans(),
                min_size=len(plan.run_sheet),
                max_size=len(plan.run_sheet),
            )
        )
    )
    return plan


# Feature: personal-experiments, Property 12
@given(plan=_any_recorded_plan(), nd=st.one_of(st.none(), st.floats(0.01, 5)))
def test_user_facing_text_stays_plain(plan, nd):
    """**Validates: Requirements 4.3, 5.4, 7.7**"""
    if plan.result_kind == "yes/no" and nd is not None:
        nd = min(nd, 0.5)
    verdict = analyze_results(plan, noticeable_difference=nd)
    _no_banned(verdict.answer)
    _no_banned(plan.instructions())


# Feature: personal-experiments, Property 13
@given(plan=_any_recorded_plan())
def test_label_is_a_fixed_mapping_of_the_evidence(plan):
    """**Validates: Requirements 8.1, 8.2, 8.3, 8.4**"""
    verdict = analyze_results(plan)
    p = verdict.details["p_value"]
    expected = "clear" if p < 0.01 else "likely" if p < 0.05 else "unsure"
    assert verdict.confidence == expected
    if verdict.confidence == "unsure":
        assert re.search(r"about \d+ more", verdict.answer)


# Feature: personal-experiments, Property 14
@given(plan=_comparison_numbers(n_options=2), nd=st.floats(0.05, 20))
def test_practically_same_follows_the_interval(plan, nd):
    """**Validates: Requirements 8.5**"""
    verdict = analyze_results(plan, noticeable_difference=nd)
    row = verdict.details["estimates"].iloc[0]
    inside = -nd < row["lower"] and row["upper"] < nd
    assert ("In practice they are the same" in verdict.answer) == inside


# Feature: personal-experiments, Property 15
@given(plan=st.one_of(_comparison_numbers(n_options=2), _before_after_numbers()))
def test_more_of_the_same_evidence_never_weakens_the_label(plan):
    """**Validates: Requirements 8.6**"""
    first = analyze_results(plan).confidence
    sheet = plan.run_sheet
    if plan.kind == "before_after":
        doubled = plan_before_after(
            [f"{s}-{k}" for k in (1, 2) for s in sheet["subject"]]
        )
        doubled.record(list(sheet["before"]) * 2, list(sheet["after"]) * 2)
    else:
        doubled = plan_comparison(
            list(plan.choices["option"]), 2 * len(sheet) // len(plan.choices["option"])
        )
        doubled.run_sheet["option"] = list(sheet["option"]) * 2
        doubled.record(list(sheet["result"]) * 2)
    second = analyze_results(doubled).confidence
    assert _STRENGTH[second] >= _STRENGTH[first]


# ---------------------------------------------------------------------------
# Examples and edge cases (task 5.14)
# ---------------------------------------------------------------------------


def _clear_comparison():
    plan = plan_comparison(["tea", "coffee"], times=6, seed=1)
    truth = {"tea": 10.0, "coffee": 5.0}
    rng = np.random.default_rng(0)
    return plan.record(
        [truth[o] + rng.normal(0, 0.5) for o in plan.run_sheet["option"]]
    )


def test_confidence_label_mapping():
    assert [
        confidence_label(p) for p in (0.0, 0.009, 0.01, 0.049, 0.05, 0.9, float("nan"))
    ] == [
        "clear",
        "clear",
        "likely",
        "likely",
        "unsure",
        "unsure",
        "unsure",
    ]


def test_clear_comparison_answer_and_details():
    verdict = _clear_comparison().analyze()
    assert isinstance(verdict, Verdict)
    assert verdict.best == "tea" and verdict.confidence == "clear"
    assert verdict.answer.startswith("tea gave the highest results")
    details = verdict.details
    assert set(details) >= {"method", "estimates", "statistic", "p_value"}
    assert "Welch" in details["method"]
    row = details["estimates"].iloc[0]
    assert row["lower"] <= row["estimate"] <= row["upper"]
    assert list(verdict.summary.columns) == ["trials", "average"]


def test_printing_shows_answer_label_and_table_without_details():
    text = str(_clear_comparison().analyze())
    assert text.startswith("tea gave the highest results")
    assert "Confidence: clear" in text
    assert "average" in text and "trials" in text
    assert "Welch" not in text and "p_value" not in text


def test_lower_goal_and_target_goal():
    plan = _clear_comparison()
    assert plan.analyze(goal="lower").best == "coffee"
    target = plan.analyze(goal=6.0)
    assert target.best == "coffee"
    assert "came closest to the target of 6" in target.answer
    assert "average distance to target" in target.summary.columns


def test_unsure_answer_suggests_more_trials_and_explains_tiny_gaps():
    plan = plan_comparison(["tea", "coffee"], times=3, seed=2).record(
        [5, 5.1, 5, 5.1, 5.05, 5.05]
    )
    verdict = plan.analyze()
    assert verdict.confidence == "unsure"
    assert re.search(r"Try each option about \d+ more times", verdict.answer)


def test_identical_results_are_unsure_without_errors():
    verdict = plan_comparison(["a", "b"], 2, seed=1).record([3, 3, 3, 3]).analyze()
    assert verdict.confidence == "unsure"
    assert verdict.details["p_value"] == 1.0


def test_combination_example_and_yes_no_combinations():
    plan = plan_combinations(
        {"rest": ["60 s", "120 s"], "music": ["no", "yes"]}, 4, seed=3
    )
    sheet = plan.run_sheet
    rng = np.random.default_rng(1)
    y = 40 + 6 * (sheet["rest"] == "120 s") + rng.normal(0, 1, len(sheet))
    verdict = plan.record(list(y)).analyze()
    assert "- rest: '120 s' gives higher results than '60 s'" in verdict.answer
    assert "- music: no clear difference" in verdict.answer
    assert "Best combination you tried: 120 s" in verdict.answer
    assert verdict.best is None
    assert verdict.summary.index.names == ["setting", "choice"]

    yes = plan_combinations(
        {"rest": ["60 s", "120 s"], "music": ["no", "yes"]}, 6, seed=4
    )
    rng = np.random.default_rng(2)
    p = np.where(yes.run_sheet["rest"] == "120 s", 0.95, 0.1)
    yes_verdict = yes.record(list(rng.random(len(p)) < p)).analyze()
    assert "gives more yes answers than" in yes_verdict.answer
    _no_banned(yes_verdict.answer)


def test_before_after_examples():
    plan = plan_before_after(["a", "b", "c", "d", "e", "f"])
    plan.record([60, 62, 58, 70, 65, 61], [66, 67, 65, 76, 70, 68])
    verdict = plan.analyze()
    assert (
        "went up by" in verdict.answer and "the direction you wanted" in verdict.answer
    )
    assert "Paired" in verdict.details["method"]
    assert list(verdict.summary.index) == ["before", "after", "change"]
    lower = plan.analyze(goal="lower")
    assert "opposite of the direction you wanted" in lower.answer
    yes_no = plan_before_after([f"p{i}" for i in range(12)])
    yes_no.record(["no"] * 12, ["yes"] * 11 + ["no"])
    verdict = yes_no.analyze()
    assert verdict.confidence == "clear" and "McNemar" in verdict.details["method"]
    assert (
        "Before: yes in 0 out of 12 (0%). After: yes in 11 out of 12 (92%)."
        in verdict.answer
    )


@pytest.mark.parametrize(
    "verdict_maker", ["comparison", "yes_no", "combinations", "before_after"]
)
def test_chart_draws_with_matplotlib(verdict_maker):
    if verdict_maker == "comparison":
        verdict = _clear_comparison().analyze(goal=8.0)
    elif verdict_maker == "yes_no":
        verdict = (
            plan_comparison(["a", "b"], 4, seed=1).record([True, False] * 4).analyze()
        )
    elif verdict_maker == "combinations":
        plan = plan_combinations({"x": ["p", "q"], "y": ["r", "s"]}, 2, seed=1)
        verdict = plan.record(list(range(8))).analyze()
    else:
        verdict = (
            plan_before_after(["a", "b", "c"]).record([1, 2, 3], [2, 4, 5]).analyze()
        )
    ax = verdict.chart()
    assert ax.get_title()


def test_analysis_errors():
    plan = plan_comparison(["tea", "coffee"], 2, seed=1)
    with pytest.raises(ValueError, match="no results yet"):
        plan.analyze()
    plan.record([1, 2, 3, 4])
    with pytest.raises(ValueError, match="'higher', 'lower' or a target"):
        plan.analyze(goal="bigger")
    with pytest.raises(TypeError):
        plan.analyze(goal=True)
    with pytest.raises(ValueError, match="positive number"):
        plan.analyze(noticeable_difference=0)
    with pytest.raises(TypeError):
        plan.analyze(noticeable_difference="2")
    with pytest.raises(TypeError, match="plan"):
        analyze_results("not a plan")
    yes_no = plan_comparison(["a", "b"], 2, seed=1).record([True, False, True, True])
    with pytest.raises(ValueError, match="yes/no results"):
        yes_no.analyze(goal=0.5)


def test_beginner_api_is_small_and_not_exported_from_the_main_package():
    import doe4all.personal as personal

    assert personal.__all__ == [
        "compare_before_after",
        "compare_options",
        "compare_settings",
        "how_many_trials",
    ]
    for name in ("Plan", "Verdict", "Suggestion", "load_plan"):
        assert not hasattr(personal, name)
        assert not hasattr(doe4all, name)
    assert not hasattr(doe4all, "compare_options")
