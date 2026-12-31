"""Tests for doe4all.personal.plans: planners, recording, saving and loading."""

from __future__ import annotations

import itertools
import re

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from doe4all.personal.plans import (
    Plan,
    load_plan,
    plan_before_after,
    plan_combinations,
    plan_comparison,
)

_words = st.text(alphabet="abcdefgh ", min_size=1, max_size=6)


# Feature: personal-experiments, Property 1
@given(
    options=st.lists(_words, min_size=2, max_size=6, unique=True),
    times=st.integers(2, 8),
)
def test_comparison_run_sheet_is_complete(options, times):
    """**Validates: Requirements 1.1, 1.4**"""
    plan = plan_comparison(options, times)
    sheet = plan.run_sheet
    n = len(options) * times
    assert list(sheet.columns) == ["trial", "option", "result"]
    assert list(sheet["trial"]) == list(range(1, n + 1))
    assert (sheet["option"].value_counts() == times).all()
    assert set(sheet["option"]) == set(options)
    assert sheet["result"].isna().all()


# Feature: personal-experiments, Property 4
@given(
    options=st.lists(_words, min_size=2, max_size=5, unique=True),
    times=st.integers(2, 6),
    seed=st.integers(0, 10_000),
)
def test_comparison_same_seed_same_sheet(options, times, seed):
    """**Validates: Requirements 1.3**"""
    a = plan_comparison(options, times, seed=seed).run_sheet
    b = plan_comparison(options, times, seed=seed).run_sheet
    pd.testing.assert_frame_equal(a, b)


def test_plan_fields():
    plan = plan_comparison(["tea", "coffee"], 3, question="Which?", seed=0)
    assert isinstance(plan, Plan)
    assert plan.kind == "comparison"
    assert plan.question == "Which?"
    assert plan.choices == {"option": ("tea", "coffee")}
    assert plan.run_sheet["result"].dtype == float


def test_different_seeds_give_different_order():
    orders = {
        tuple(plan_comparison(["a", "b"], 10, seed=s).run_sheet["option"])
        for s in range(5)
    }
    assert len(orders) > 1


@pytest.mark.parametrize("options", [["tea"], [], ["tea", "tea"]])
def test_too_few_distinct_options(options):
    with pytest.raises(ValueError, match="at least two different options"):
        plan_comparison(options, 3)


def test_repeated_option_names_rejected():
    with pytest.raises(ValueError, match="only once"):
        plan_comparison(["tea", "tea", "coffee"], 3)


@pytest.mark.parametrize("times", [1, 0, -3])
def test_times_below_two(times):
    with pytest.raises(ValueError, match="at least twice"):
        plan_comparison(["tea", "coffee"], times)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"options": "tea", "times": 3}, "list of words"),
        ({"options": ["tea", 3], "times": 3}, "word or a short phrase"),
        ({"options": ["a", "b"], "times": 2.5}, "whole number"),
        ({"options": ["a", "b"], "times": True}, "whole number"),
        ({"options": ["a", "b"], "times": 3, "seed": 1.5}, "whole number"),
        ({"options": ["a", "b"], "times": 3, "question": 5}, "text in quotes"),
    ],
)
def test_wrong_types(kwargs, match):
    with pytest.raises(TypeError, match=match):
        plan_comparison(**kwargs)


# ---------------------------------------------------------------- combinations
_MILK_SUGAR = {"milk": ["no milk", "milk"], "sugar": ["no sugar", "sugar"]}


# Feature: personal-experiments, Property 2
@given(
    n_settings=st.integers(2, 4),
    times=st.integers(2, 5),
    seed=st.integers(0, 1000),
)
def test_combinations_run_sheet_is_complete_grid(n_settings, times, seed):
    """**Validates: Requirements 2.1, 2.2, 2.3**"""
    settings = {f"s{i}": [f"a{i}", f"b{i}"] for i in range(n_settings)}
    sheet = plan_combinations(settings, times, seed=seed).run_sheet
    n = 2**n_settings * times
    assert list(sheet.columns) == ["trial", *settings, "result"]
    assert list(sheet["trial"]) == list(range(1, n + 1))
    assert sheet["result"].isna().all()
    for name, words in settings.items():
        assert set(sheet[name]) == set(words)
    counts = sheet.groupby(list(settings)).size()
    assert len(counts) == 2**n_settings
    assert (counts == times).all()


# Feature: personal-experiments, Property 4
@given(times=st.integers(2, 5), seed=st.integers(0, 1000))
def test_combinations_same_seed_same_sheet(times, seed):
    """**Validates: Requirements 1.3**"""
    a = plan_combinations(_MILK_SUGAR, times, seed=seed).run_sheet
    b = plan_combinations(_MILK_SUGAR, times, seed=seed).run_sheet
    pd.testing.assert_frame_equal(a, b)


def test_combinations_plan_fields():
    plan = plan_combinations(_MILK_SUGAR, 2, question="Which?", seed=0)
    assert plan.kind == "combinations"
    assert plan.question == "Which?"
    assert plan.choices == {
        "milk": ("no milk", "milk"),
        "sugar": ("no sugar", "sugar"),
    }
    assert plan.run_sheet["result"].dtype == float
    combos = set(itertools.product(*_MILK_SUGAR.values()))
    assert set(map(tuple, plan.run_sheet[["milk", "sugar"]].to_numpy())) == combos


def test_combinations_order_is_shuffled():
    orders = {
        tuple(plan_combinations(_MILK_SUGAR, 5, seed=s).run_sheet["milk"])
        for s in range(5)
    }
    assert len(orders) > 1


@pytest.mark.parametrize("n", [0, 1, 5])
def test_combinations_setting_count(n):
    settings = {f"s{i}": ["a", "b"] for i in range(n)}
    with pytest.raises(ValueError, match="two to four settings"):
        plan_combinations(settings, 2)


@pytest.mark.parametrize("words", [["a"], ["a", "b", "c"], ["a", "a"], []])
def test_combinations_each_setting_needs_two_words(words):
    with pytest.raises(ValueError, match="'sugar' needs exactly two"):
        plan_combinations({"milk": ["no", "yes"], "sugar": words}, 2)


@pytest.mark.parametrize("name", ["trial", "result"])
def test_combinations_reserved_names(name):
    with pytest.raises(ValueError, match="pick another name"):
        plan_combinations({name: ["a", "b"], "milk": ["no", "yes"]}, 2)


@pytest.mark.parametrize("times", [1, 0, -3])
def test_combinations_times_below_two(times):
    with pytest.raises(ValueError, match="at least twice"):
        plan_combinations(_MILK_SUGAR, times)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"settings": ["milk", "sugar"], "times": 2}, "dictionary"),
        ({"settings": {1: ["a", "b"], "x": ["a", "b"]}, "times": 2}, "setting name"),
        ({"settings": {"m": "ab", "x": ["a", "b"]}, "times": 2}, "list of two words"),
        ({"settings": {"m": ["a", 2], "x": ["a", "b"]}, "times": 2}, "two words"),
        ({"settings": _MILK_SUGAR, "times": 2.5}, "whole number"),
        ({"settings": _MILK_SUGAR, "times": 2, "seed": 1.5}, "whole number"),
        ({"settings": _MILK_SUGAR, "times": 2, "question": 5}, "text in quotes"),
    ],
)
def test_combinations_wrong_types(kwargs, match):
    with pytest.raises(TypeError, match=match):
        plan_combinations(**kwargs)


# -------------------------------------------------------------- before / after


# Feature: personal-experiments, Property 3
@given(subjects=st.lists(_words, min_size=3, max_size=12, unique=True))
def test_before_after_one_row_per_subject(subjects):
    """**Validates: Requirements 3.1**"""
    sheet = plan_before_after(subjects).run_sheet
    assert list(sheet.columns) == ["subject", "before", "after"]
    assert list(sheet["subject"]) == subjects
    assert sheet["before"].isna().all()
    assert sheet["after"].isna().all()


def test_before_after_plan_fields():
    plan = plan_before_after(
        ["Juanito", "Peranito", "Sultanita"], question="Did it work?"
    )
    assert plan.kind == "before_after"
    assert plan.question == "Did it work?"
    assert plan.choices == {"subject": ("Juanito", "Peranito", "Sultanita")}
    assert plan.run_sheet["before"].dtype == float
    assert plan.run_sheet["after"].dtype == float


@pytest.mark.parametrize(
    "subjects",
    [[], ["Juanito"], ["Juanito", "Peranito"], ["Juanito", "Juanito", "Peranito"]],
)
def test_before_after_needs_three_subjects(subjects):
    with pytest.raises(ValueError, match="at least three subjects"):
        plan_before_after(subjects)


def test_before_after_duplicate_subjects():
    with pytest.raises(ValueError, match="only once"):
        plan_before_after(["Juanito", "Juanito", "Peranito", "Sultanita"])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"subjects": "Juanito"}, "list of names"),
        ({"subjects": ["Juanito", "Peranito", 3]}, "name in quotes"),
        (
            {"subjects": ["Juanito", "Peranito", "Sultanita"], "question": 5},
            "text in quotes",
        ),
    ],
)
def test_before_after_wrong_types(kwargs, match):
    with pytest.raises(TypeError, match=match):
        plan_before_after(**kwargs)


# ---------------------------------------------------------------------------
# Recording, saving and loading (tasks 2.4 and 2.5)
# ---------------------------------------------------------------------------

_clean_words = _words.map(str.strip).filter(bool)
_numbers = st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False)
_BANNED = ("factor", "level", "p-value", "anova", "hypothesis", "significant")


@st.composite
def _plans(draw):
    """Any plan from the three planners, with safe words."""
    kind = draw(st.sampled_from(["comparison", "combinations", "before_after"]))
    seed = draw(st.integers(0, 1000))
    if kind == "comparison":
        options = draw(st.lists(_clean_words, min_size=2, max_size=4, unique=True))
        return plan_comparison(options, draw(st.integers(2, 4)), seed=seed)
    if kind == "combinations":
        n = draw(st.integers(2, 4))
        names = draw(st.lists(_clean_words, min_size=n, max_size=n, unique=True))
        settings = {}
        for name in names:
            settings["s_" + name] = draw(
                st.lists(_clean_words, min_size=2, max_size=2, unique=True)
            )
        return plan_combinations(settings, 2, seed=seed)
    subjects = draw(st.lists(_clean_words, min_size=3, max_size=6, unique=True))
    return plan_before_after(subjects)


def _record_random(plan, data, yes_no):
    """Record a random list of valid results; return what was recorded."""
    n = len(plan.run_sheet)
    values = st.booleans() if yes_no else _numbers
    if plan.kind == "before_after":
        before = data.draw(st.lists(values, min_size=n, max_size=n))
        after = data.draw(st.lists(values, min_size=n, max_size=n))
        plan.record(before, after)
        return before, after
    results = data.draw(st.lists(values, min_size=n, max_size=n))
    plan.record(results)
    return results, None


# Feature: personal-experiments, Property 6
@given(plan=_plans(), yes_no=st.booleans(), data=st.data())
def test_record_save_load_round_trip(plan, yes_no, data, tmp_path_factory):
    """**Validates: Requirements 5.3, 6.1, 6.2**"""
    first, second = _record_random(plan, data, yes_no)
    sheet = plan.run_sheet
    if plan.kind == "before_after":
        assert list(sheet["before"]) == [float(v) if not yes_no else v for v in first]
        assert list(sheet["after"]) == [float(v) if not yes_no else v for v in second]
    else:
        assert list(sheet["result"]) == [float(v) if not yes_no else v for v in first]
    assert plan.result_kind == ("yes/no" if yes_no else "number")

    path = plan.save(tmp_path_factory.mktemp("plan") / "plan.csv")
    loaded = load_plan(path)
    assert loaded.kind == plan.kind
    assert loaded.result_kind == plan.result_kind
    assert {k: set(v) for k, v in loaded.choices.items()} == {
        k: set(v) for k, v in plan.choices.items()
    }
    pd.testing.assert_frame_equal(
        loaded.run_sheet.reset_index(drop=True),
        plan.run_sheet.reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
    )


_yes_spellings = st.sampled_from(["yes", "YES", "Yes", " y ", "Y", "true", "True"])
_no_spellings = st.sampled_from(["no", "NO", "No", " n", "N", "false", "False"])


# Feature: personal-experiments, Property 7
@given(answers=st.lists(st.booleans(), min_size=4, max_size=4), data=st.data())
def test_yes_no_in_any_spelling(answers, data):
    """**Validates: Requirements 6.3**"""
    written = [
        data.draw(st.one_of(st.just(a), _yes_spellings if a else _no_spellings))
        for a in answers
    ]
    plan = plan_comparison(["tea", "coffee"], 2, seed=1).record(written)
    assert plan.result_kind == "yes/no"
    assert plan.run_sheet["result"].dtype == bool
    assert list(plan.run_sheet["result"]) == answers


@given(plan=_plans())
def test_instructions_stay_plain(plan):
    """Part of Property 12. **Validates: Requirements 5.4**"""
    text = plan.instructions().lower()
    for word in _BANNED:
        assert not re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", text), word


def test_record_returns_the_plan_and_replaces_results():
    plan = plan_comparison(["tea", "coffee"], 2, seed=1)
    assert plan.result_kind is None
    assert plan.record([1, 2, 3, 4]) is plan
    plan.record(["5", 6.5, 7, 8])
    assert list(plan.run_sheet["result"]) == [5.0, 6.5, 7.0, 8.0]


@pytest.mark.parametrize(
    "results, match",
    [
        ([1, 2, 3], "Expected 4 results"),
        ([1, 2, 3, 4, 5], "but got 5"),
        ([1, None, 3, 4], "Trial 2 has no value"),
        ([1, float("nan"), 3, 4], "Trial 2 has no value"),
        ([1, 2, "", 4], "Trial 3 has no value"),
        ([1, 2, 3, "abc"], "Trial 4 has a value that could not be read"),
        ([1, 2, 3, float("inf")], "Trial 4"),
        ([1, "yes", 3, 4], "mix numbers and yes/no"),
    ],
)
def test_record_errors(results, match):
    plan = plan_comparison(["tea", "coffee"], 2, seed=1)
    with pytest.raises(ValueError, match=match):
        plan.record(results)


@pytest.mark.parametrize("results", ["1234", 5, {"a": 1}])
def test_record_wrong_type(results):
    plan = plan_comparison(["tea", "coffee"], 2, seed=1)
    with pytest.raises(TypeError, match="as a list"):
        plan.record(results)


def test_record_before_after():
    plan = plan_before_after(["Juanito", "Peranito", "Sultanita"])
    with pytest.raises(TypeError, match="give both lists"):
        plan.record([1, 2, 3])
    with pytest.raises(
        ValueError, match="The 'before' value for Peranito has no value"
    ):
        plan.record([1, None, 3], [1, 2, 3])
    with pytest.raises(ValueError, match="Expected 3 'after' values"):
        plan.record([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="mix numbers and yes/no"):
        plan.record([1, 2, 3], ["yes", "no", "yes"])
    plan.record([1, 2, 3], [2, 2, 5])
    assert list(plan.run_sheet["after"]) == [2.0, 2.0, 5.0]
    comparison = plan_comparison(["tea", "coffee"], 2, seed=1)
    with pytest.raises(TypeError, match="Only before-and-after"):
        comparison.record([1, 2, 3, 4], [1, 2, 3, 4])


def test_record_accepts_arrays_and_series():
    import numpy as np

    plan = plan_comparison(["tea", "coffee"], 2, seed=1)
    plan.record(np.array([1, 2, 3, 4]))
    plan.record(pd.Series([True, False, True, True]))
    assert plan.result_kind == "yes/no"


def test_instructions_contents():
    comparison = plan_comparison(["tea", "coffee"], 3, question="Which?", seed=1)
    text = comparison.instructions()
    assert text.startswith("Your question: Which?")
    assert "1. Do the 6 trials in the order of the run sheet" in text
    assert "Keep everything else the same" in text
    assert "write the result in the 'result' column" in text
    combos = plan_combinations({"a": ["x", "y"], "b": ["u", "v"]}, 2, seed=1)
    assert (
        "set every setting to the choice written in its column" in combos.instructions()
    )
    before_after = plan_before_after(["Juanito", "Peranito", "Sultanita"])
    steps = before_after.instructions()
    assert "'before' column" in steps and "'after' column" in steps


def test_printing_shows_instructions_then_run_sheet():
    plan = plan_comparison(["tea", "coffee"], 2, seed=1)
    text = str(plan)
    assert text.index("1. Do the") < text.index("Run sheet:")
    assert text.index("Run sheet:") < text.index("trial option result")
    assert "nan" not in text.lower()


def test_save_writes_a_csv(tmp_path):
    plan = plan_comparison(["tea", "coffee"], 2, seed=1)
    path = plan.save(tmp_path / "tea.csv")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "trial,option,result"
    assert len(lines) == 5


def test_load_partially_filled_file_names_the_trial(tmp_path):
    plan = plan_comparison(["tea", "coffee"], 2, seed=1)
    path = plan.save(tmp_path / "tea.csv")
    text = path.read_text(encoding="utf-8").splitlines()
    text[1] += "7"  # trial 1 filled, the rest empty
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Trial 2 has no value"):
        load_plan(path)


def test_load_sorts_rows_by_trial(tmp_path):
    plan = plan_comparison(["tea", "coffee"], 2, seed=1).record([1, 2, 3, 4])
    path = tmp_path / "tea.csv"
    plan.run_sheet.iloc[::-1].to_csv(path, index=False)
    assert list(load_plan(path).run_sheet["trial"]) == [1, 2, 3, 4]
    assert list(load_plan(path).run_sheet["result"]) == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize(
    "content, match",
    [
        ("a,b\n1,2\n", "does not look like a saved plan"),
        ("trial,option,result\n1,tea,\n2,tea,\n", "at least two different options"),
        ("trial,x,y,result\n1,a,u,\n2,b,u,\n", "exactly two different choices"),
        ("trial,option,result\none,tea,\n2,coffee,\n", "whole numbers"),
    ],
)
def test_load_errors(tmp_path, content, match):
    path = tmp_path / "bad.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_plan(path)


def test_load_missing_file_and_wrong_type(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_plan(tmp_path / "nope.csv")
    with pytest.raises(TypeError):
        load_plan(123)
