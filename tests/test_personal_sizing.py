"""Tests for doe4all.personal.sizing."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from doe4all.personal.sizing import Suggestion, how_many_trials
from doe4all.personal.wording import BANNED
from doe4all.power import power_ttest


def _check_smallest(diff: float, var: float) -> None:
    n = int(how_many_trials(diff, var))
    d = diff / var
    assert n >= 2
    assert power_ttest(d, n) >= 0.8
    if n - 1 >= 2:
        assert power_ttest(d, n - 1) < 0.8


@pytest.mark.parametrize("diff,var", [(1, 1), (2, 1.5), (0.5, 1), (5, 1), (10, 1)])
def test_smallest_sufficient_n(diff, var):
    _check_smallest(diff, var)


@given(
    st.floats(0.2, 100, allow_nan=False),
    st.floats(0.2, 100, allow_nan=False),
)
def test_property_smallest_sufficient_n(diff, var):
    # Feature: personal-experiments, Property 5
    # **Validates: Requirements 4.1, 4.2**
    if not 0.2 <= diff / var <= 20:
        return
    _check_smallest(diff, var)


def test_never_fewer_than_two():
    assert how_many_trials(100, 1).trials_per_option == 2


def test_suggestion_object_and_text():
    s = how_many_trials(2, 1.5)
    assert isinstance(s, Suggestion)
    assert int(s) == s.trials_per_option
    assert str(s) == s.explanation
    assert f"Try each option {int(s)} times." in s.explanation
    assert "2 or more" in s.explanation and "1.5" in s.explanation
    assert not any(w in s.explanation.lower() for w in BANNED)


@pytest.mark.parametrize(
    "diff,var,name",
    [
        (0, 1, "noticeable difference"),
        (-1, 1, "noticeable difference"),
        (1, 0, "typical variation"),
        (1, -2, "typical variation"),
        (float("nan"), 1, "noticeable difference"),
        (1, float("inf"), "typical variation"),
    ],
)
def test_non_positive_values(diff, var, name):
    with pytest.raises(ValueError, match=name):
        how_many_trials(diff, var)


@pytest.mark.parametrize("diff,var", [("2", 1), (1, None), (True, 1), (1, [1])])
def test_wrong_types(diff, var):
    with pytest.raises(TypeError, match="must be a number"):
        how_many_trials(diff, var)


def test_tiny_ratio_gives_friendly_error():
    with pytest.raises(ValueError, match="too small"):
        how_many_trials(1e-9, 1)
