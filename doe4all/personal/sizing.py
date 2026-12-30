"""How many times should each option be tried?"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

from doe4all.personal.wording import _plain, fmt_number
from doe4all.power import sample_size_ttest

__all__ = ["Suggestion", "how_many_trials"]


@dataclass(frozen=True)
class Suggestion:
    """A suggested number of trials per option, with a plain explanation."""

    trials_per_option: int
    explanation: str

    def __int__(self) -> int:
        return self.trials_per_option

    def __str__(self) -> str:
        return self.explanation


def _positive_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"The {name} must be a number, such as 2 or 0.5, "
            f"but {value!r} was given."
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"The {name} must be a positive number, got {value!r}.")
    return number


def how_many_trials(
    noticeable_difference: float, typical_variation: float
) -> Suggestion:
    """Suggest how many times to try each option.

    The suggestion is the smallest number of tries per option (never fewer
    than 2) that gives about an 8 in 10 chance of noticing the difference
    you care about.

    Example:
        >>> how_many_trials(noticeable_difference=2, typical_variation=1.5).trials_per_option
        10
    """
    diff = _positive_number("noticeable difference", noticeable_difference)
    spread = _positive_number("typical variation", typical_variation)
    try:
        n = sample_size_ttest(effect_size=diff / spread, alpha=0.05, power=0.8)
    except (ValueError, OverflowError, RuntimeError, ArithmeticError) as exc:
        raise ValueError(
            "The noticeable difference is too small compared with the typical "
            "variation to be tested with a reasonable number of tries. "
            "Pick a larger noticeable difference."
        ) from exc
    n = max(2, int(n))
    text = _plain(
        f"Try each option {n} times. That gives you a good chance (about 8 in 10) "
        f"of noticing a difference of {fmt_number(diff)} or more, when results "
        f"usually vary by about {fmt_number(spread)} from one try to the next."
    )
    return Suggestion(trials_per_option=n, explanation=text)
