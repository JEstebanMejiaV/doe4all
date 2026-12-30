"""Small functions for answering everyday experiment questions.

The functions in this module accept ordinary lists and dictionaries. They return
plain text so a beginner can use them without learning the statistical machinery
behind the answer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .analysis import analyze_results
from .plans import Plan
from .sizing import how_many_trials as _how_many_trials
from .wording import _plain

__all__ = [
    "compare_before_after",
    "compare_options",
    "compare_settings",
    "how_many_trials",
]


def compare_options(
    results: Mapping[str, Sequence[object]],
    goal: str | float = "higher",
    noticeable_difference: float | None = None,
) -> str:
    """Compare options from a dictionary of recorded results.

    The dictionary keys are the option names and each value is a list of results
    from trying that option. The returned text names the better option, gives
    the average difference and says how sure the answer is.

    Example:
        >>> answer = compare_options(
        ...     {"coffee": [7, 8, 6, 7], "tea": [5, 6, 5, 6]}
        ... )
        >>> "coffee" in answer
        True
    """
    if not isinstance(results, Mapping) or isinstance(results, (str, bytes)):
        raise TypeError(
            _plain(
                "Please give results as a dictionary such as "
                "{'coffee': [7, 8, 6], 'tea': [5, 6, 5]}."
            )
        )
    names = list(results)
    if len(names) < 2:
        raise ValueError(_plain("Please compare at least two different options."))
    if not all(isinstance(name, str) and name for name in names):
        raise TypeError(_plain("Each option name must be a non-empty text label."))

    options: list[str] = []
    values: list[object] = []
    for name in names:
        option_values = _values(results[name], f"results for '{name}'", minimum=2)
        options.extend([name] * len(option_values))
        values.extend(option_values)

    plan = Plan(
        kind="comparison",
        run_sheet=pd.DataFrame(
            {
                "trial": np.arange(1, len(values) + 1),
                "option": np.asarray(options, dtype=object),
                "result": np.full(len(values), np.nan),
            }
        ),
        question=None,
        choices={"option": tuple(names)},
    )
    plan.record(values)
    return _answer(analyze_results(plan, goal, noticeable_difference))


def compare_settings(
    results: Sequence[Mapping[str, object]],
    goal: str | float = "higher",
    noticeable_difference: float | None = None,
) -> str:
    """Compare two-choice settings from a list of simple records.

    Each record contains one value for every setting and a ``"result"`` value.
    Every setting must have two choices and every complete combination should
    have at least two recorded results.

    Example:
        >>> rows = [
        ...     {"rest": "60 s", "music": "no", "result": 40},
        ...     {"rest": "120 s", "music": "no", "result": 46},
        ... ]
        >>> text = compare_settings(rows)
        >>> isinstance(text, str)
        True
    """
    rows = _rows(results)
    if not rows:
        raise ValueError(_plain("Please give at least four experiment results."))

    first_keys = list(rows[0])
    if "result" not in first_keys:
        raise ValueError(_plain("Each record needs a 'result' value."))
    names = [key for key in first_keys if key != "result"]
    if not all(isinstance(name, str) and name for name in names):
        raise TypeError(_plain("Each setting name must be non-empty text."))
    if not 2 <= len(names) <= 4:
        raise ValueError(_plain("Please compare two to four settings."))

    expected_keys = set(names) | {"result"}
    choices: dict[str, list[str]] = {name: [] for name in names}
    for row_number, row in enumerate(rows, start=1):
        if set(row) != expected_keys:
            raise ValueError(
                _plain(
                    "Every record must contain the same setting names and one "
                    "'result' value; row {row} is different."
                ).format(row=row_number)
            )
        for name in names:
            choice = row[name]
            if not isinstance(choice, str) or not choice:
                raise TypeError(
                    _plain(
                        "Each setting choice must be a non-empty text label; "
                        "check row {row}."
                    ).format(row=row_number)
                )
            if choice not in choices[name]:
                choices[name].append(choice)

    bad = [name for name in names if len(choices[name]) != 2]
    if bad:
        raise ValueError(
            _plain("Each setting needs exactly two choices: {names}.").format(
                names=", ".join(bad)
            )
        )

    frame = pd.DataFrame(rows)
    counts = frame.groupby(names, sort=False, dropna=False).size()
    expected_combinations = 2 ** len(names)
    if len(counts) != expected_combinations or int(counts.min()) < 2:
        raise ValueError(
            _plain(
                "Please give at least two results for every one of the {n} "
                "settings combinations."
            ).format(n=expected_combinations)
        )

    plan = Plan(
        kind="combinations",
        run_sheet=frame.assign(
            trial=np.arange(1, len(frame) + 1),
            result=np.full(len(frame), np.nan),
        )[["trial", *names, "result"]],
        question=None,
        choices={name: tuple(values) for name, values in choices.items()},
    )
    plan.record([row["result"] for row in rows])
    return _answer(analyze_results(plan, goal, noticeable_difference))


def compare_before_after(
    before: Sequence[object],
    after: Sequence[object],
    goal: str | float = "higher",
    noticeable_difference: float | None = None,
) -> str:
    """Compare measurements taken before and after a change.

    ``before`` and ``after`` contain one measurement per person or thing, in
    the same order. The returned text describes the average change and says how
    sure the result is.

    Example:
        >>> answer = compare_before_after([5, 6, 5], [7, 7, 6])
        >>> "Confidence:" in answer
        True
    """
    before_values = _values(before, "before", minimum=3)
    after_values = _values(after, "after", minimum=3)
    if len(before_values) != len(after_values):
        raise ValueError(
            _plain(
                "Please give the same number of before and after results "
                "({before} and {after})."
            ).format(before=len(before_values), after=len(after_values))
        )

    subjects = [f"person {i}" for i in range(1, len(before_values) + 1)]
    plan = Plan(
        kind="before_after",
        run_sheet=pd.DataFrame(
            {
                "subject": subjects,
                "before": np.full(len(subjects), np.nan),
                "after": np.full(len(subjects), np.nan),
            }
        ),
        question=None,
        choices={"subject": tuple(subjects)},
    )
    plan.record(before_values, after_values)
    return _answer(analyze_results(plan, goal, noticeable_difference))


def how_many_trials(noticeable_difference: float, typical_variation: float) -> int:
    """Return a simple suggested number of tries per option.

    Example:
        >>> isinstance(how_many_trials(2, 1.5), int)
        True
    """
    return int(_how_many_trials(noticeable_difference, typical_variation))


def _answer(verdict: Any) -> str:
    return f"{verdict.answer}\nConfidence: {verdict.confidence}"


def _rows(value: object) -> list[dict[str, object]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(
            _plain(
                "Please give settings results as a list of dictionaries, "
                "one dictionary per trial."
            )
        )
    rows = list(value)
    if not all(isinstance(row, Mapping) for row in rows):
        raise TypeError(_plain("Each settings result must be a dictionary."))
    return [dict(row) for row in rows]


def _values(value: object, name: str, minimum: int) -> list[object]:
    if isinstance(value, (str, bytes)) or not isinstance(
        value, (Sequence, np.ndarray, pd.Series)
    ):
        raise TypeError(
            _plain("Please give {name} as a list of results.").format(name=name)
        )
    values = list(value)
    if len(values) < minimum:
        raise ValueError(
            _plain("Please give at least {minimum} results for {name}.").format(
                minimum=minimum, name=name
            )
        )
    return values
