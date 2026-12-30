"""Tests for the plain-English wording helpers of doe4all.personal."""

from __future__ import annotations

import pytest

from doe4all.personal.wording import BANNED, _plain, fmt_number, out_of


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (3.14159, "3.14"),
        (1234.5, "1230"),
        (0.012345, "0.0123"),
        (100.0, "100"),
        (2.0, "2"),
        (2.50, "2.5"),
        (-0.0, "0"),
        (0, "0"),
        (-7.777, "-7.78"),
        (123456789.0, "123000000"),
        (1e-7, "0.0000001"),
        (999.9, "1000"),
    ],
)
def test_fmt_number(value: float, expected: str) -> None:
    assert fmt_number(value) == expected


def test_fmt_number_never_uses_scientific_notation() -> None:
    for value in (1e-9, 3.3e12, -4.4e-5):
        assert "e" not in fmt_number(value).lower()


def test_out_of() -> None:
    assert out_of(7, 10) == "7 out of 10 (70%)"
    assert out_of(0, 4) == "0 out of 4 (0%)"
    assert out_of(1, 3) == "1 out of 3 (33%)"
    assert out_of(2, 3) == "2 out of 3 (67%)"


@pytest.mark.parametrize(("count", "total"), [(1, 0), (-1, 5), (6, 5)])
def test_out_of_rejects_bad_counts(count: int, total: int) -> None:
    with pytest.raises(ValueError):
        out_of(count, total)


def test_plain_accepts_everyday_text() -> None:
    text = "Try each option twice and write down every result."
    assert _plain(text) == text
    assert _plain("The levelled floor is fine.") == "The levelled floor is fine."


@pytest.mark.parametrize("word", BANNED)
def test_plain_rejects_each_banned_word(word: str) -> None:
    for variant in (word, word.upper(), word.title()):
        with pytest.raises(AssertionError, match=word):
            _plain(f"This sentence uses {variant} here.")


def test_banned_list() -> None:
    assert set(BANNED) == {
        "factor",
        "level",
        "p-value",
        "anova",
        "hypothesis",
        "significant",
    }
