"""Plain-English wording helpers for :mod:`doe4all.personal`.

Every sentence the personal module shows to a user is built from small
templates that pass through :func:`_plain`, which rejects statistical jargon.
User-supplied words (option names, units) are inserted after the check and are
never inspected.
"""

from __future__ import annotations

import math
import re
from decimal import ROUND_HALF_EVEN, Decimal

BANNED: tuple[str, ...] = (
    "factor",
    "level",
    "p-value",
    "anova",
    "hypothesis",
    "significant",
)
"""Words that must never appear in template text shown to the user."""

_BANNED_RE = re.compile(
    "|".join(rf"(?<![\w-]){re.escape(word)}(?![\w-])" for word in BANNED),
    re.IGNORECASE,
)


def _plain(text: str) -> str:
    """Return ``text`` unchanged, or raise if it contains a banned word.

    The match is case-insensitive and on whole words, so "levelled" is fine
    but "Level" and "P-value" are not.

    Example:
        >>> _plain("Try each option twice.")
        'Try each option twice.'
    """
    match = _BANNED_RE.search(text)
    if match is not None:
        raise AssertionError(
            f"Banned word {match.group(0).lower()!r} in text: {text!r}"
        )
    return text


def fmt_number(value: float) -> str:
    """Format a number with at most three significant digits.

    Scientific notation is never used and there is no thousands separator, so
    ``1234.5`` becomes ``"1230"``. Trailing zeros after the decimal point are
    dropped, and negative zero is shown as ``"0"``.

    Example:
        >>> fmt_number(3.14159)
        '3.14'
        >>> fmt_number(1234.5)
        '1230'
    """
    value = float(value)
    if not math.isfinite(value):
        return str(value)
    if value == 0:
        return "0"
    d = Decimal(repr(value))
    exponent = d.adjusted()
    quantum = Decimal(1).scaleb(exponent - 2)
    rounded = d.quantize(quantum, rounding=ROUND_HALF_EVEN)
    text = format(rounded, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        return "0"
    return text


def out_of(count: int, total: int) -> str:
    """Return a "X out of N (P%)" phrase, with the percentage rounded to whole numbers.

    Example:
        >>> out_of(7, 10)
        '7 out of 10 (70%)'
    """
    if total <= 0:
        raise ValueError("The total must be a positive whole number.")
    if not 0 <= count <= total:
        raise ValueError("The count must be between 0 and the total.")
    percent = int(Decimal(100 * count) / Decimal(total) + Decimal("0.5"))
    return f"{count} out of {total} ({percent}%)"
