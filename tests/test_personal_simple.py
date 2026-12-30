"""Tests for the small beginner-facing personal API."""

from __future__ import annotations

import re

import pytest

from doe4all.personal import (
    compare_before_after,
    compare_options,
    compare_settings,
    how_many_trials,
)

_BANNED = ("factor", "level", "p-value", "anova", "hypothesis", "significant")


def _assert_plain(text: str) -> None:
    lowered = text.lower()
    for word in _BANNED:
        assert not re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", lowered)


def test_compare_options_accepts_the_beginner_example() -> None:
    answer = compare_options({"coffee": [7, 8, 6, 7], "tea": [5, 6, 5, 6]})

    assert isinstance(answer, str)
    assert "coffee" in answer
    assert "1.5" in answer
    assert "Confidence:" in answer
    assert not any(
        word in answer.lower()
        for word in ("p-value", "interval", "welch", "fisher", "t-test")
    )
    _assert_plain(answer)


def test_compare_options_supports_lower_and_yes_no_results() -> None:
    lower = compare_options(
        {"new route": [31, 30, 32], "old route": [40, 41, 39]}, goal="lower"
    )
    yes_no = compare_options(
        {"without screens": [True, True, False, True], "with screens": [False] * 4}
    )

    assert "new route" in lower
    assert "without screens" in yes_no
    assert "out of" in yes_no


def test_compare_settings_accepts_simple_trial_records() -> None:
    rows = [
        {"rest": "60 s", "music": "no music", "result": 39},
        {"rest": "60 s", "music": "no music", "result": 40},
        {"rest": "60 s", "music": "music", "result": 40},
        {"rest": "60 s", "music": "music", "result": 41},
        {"rest": "120 s", "music": "no music", "result": 44},
        {"rest": "120 s", "music": "no music", "result": 45},
        {"rest": "120 s", "music": "music", "result": 45},
        {"rest": "120 s", "music": "music", "result": 46},
    ]

    answer = compare_settings(rows)

    assert "rest" in answer
    assert "120 s" in answer
    assert "music" in answer
    _assert_plain(answer)


def test_compare_before_after_accepts_two_lists() -> None:
    answer = compare_before_after(before=[50, 55, 60, 65], after=[56, 61, 66, 71])

    assert "went up" in answer
    assert "6" in answer
    assert "Confidence:" in answer


def test_how_many_trials_returns_a_plain_integer() -> None:
    trials = how_many_trials(2, 1.5)

    assert isinstance(trials, int)
    assert trials >= 2


@pytest.mark.parametrize(
    "call",
    [
        lambda: compare_options({"coffee": [1, 2]}),
        lambda: compare_before_after([1, 2], [2, 3]),
        lambda: compare_settings(
            [
                {"rest": "60 s", "music": "no", "result": 1},
                {"rest": "120 s", "music": "no", "result": 2},
            ]
        ),
    ],
)
def test_beginner_functions_explain_incomplete_data(call) -> None:
    with pytest.raises((TypeError, ValueError)):
        call()


def test_compare_settings_rejects_missing_combinations() -> None:
    rows = [
        {"rest": "60 s", "music": "no", "result": 1},
        {"rest": "60 s", "music": "no", "result": 2},
        {"rest": "60 s", "music": "music", "result": 3},
        {"rest": "60 s", "music": "music", "result": 4},
        {"rest": "120 s", "music": "no", "result": 5},
        {"rest": "120 s", "music": "no", "result": 6},
    ]

    with pytest.raises(ValueError, match="every one"):
        compare_settings(rows)
