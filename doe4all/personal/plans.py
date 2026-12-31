"""Plans for everyday experiments.

A :class:`Plan` holds the run sheet (the list of trials, in the order they
must be done) and the words the user chose. Use :func:`plan_comparison` to
compare two or more options of one thing.

Example:
    >>> plan = plan_comparison(["tea", "coffee"], times=3, seed=1)
    >>> len(plan.run_sheet)
    6
"""

from __future__ import annotations

import math
import numbers
import os
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from doe4all.design import full_factorial

from .wording import _plain

if TYPE_CHECKING:  # pragma: no cover
    from .analysis import Verdict

__all__ = [
    "Plan",
    "load_plan",
    "plan_before_after",
    "plan_combinations",
    "plan_comparison",
]

_RESERVED_COLUMNS = ("trial", "result")


@dataclass(eq=False)
class Plan:
    """An experiment plan: the run sheet plus the user's own words.

    Attributes:
        kind: The shape of the experiment.
        run_sheet: One row per trial, with an empty result column.
        question: The question the user wants to answer, if given.
        choices: The option list (key ``"option"``), or the two words of each
            setting.
    """

    kind: Literal["comparison", "combinations", "before_after"]
    run_sheet: pd.DataFrame
    question: str | None
    choices: dict[str, tuple[str, ...]]

    @property
    def result_kind(self) -> Literal["number", "yes/no"] | None:
        """``"number"`` or ``"yes/no"`` once results are recorded, else ``None``."""
        column = self.run_sheet["before" if self.kind == "before_after" else "result"]
        if column.isna().all():
            return None
        return "yes/no" if column.dtype == bool else "number"

    def record(
        self, results: Sequence[object], after: Sequence[object] | None = None
    ) -> Plan:
        """Write down the results, in the order of the run sheet.

        Each result is a number (such as ``7`` or ``"12.5"``) or a yes/no answer
        (``True``/``False`` or ``"yes"``/``"no"``/``"y"``/``"n"``). For a
        before-and-after plan, give the "before" values and then the "after"
        values, one per subject in the order of the run sheet. Recording again
        replaces the earlier results. Returns the plan itself, so you can write
        ``plan.record([...]).analyze()``.

        Example:
            >>> plan = plan_comparison(["tea", "coffee"], times=2, seed=1)
            >>> plan.record([5, 7, 6, 8]).result_kind
            'number'
        """
        if self.kind == "before_after":
            if after is None:
                raise TypeError(
                    _plain(
                        "For a before-and-after plan, give both lists: "
                        "plan.record(before_values, after_values)."
                    )
                )
            subjects = list(self.run_sheet["subject"])
            before_vals = _parse_all(results, subjects, "subject", "'before' value")
            after_vals = _parse_all(after, subjects, "subject", "'after' value")
            kinds = {_kind_of(before_vals), _kind_of(after_vals)}
            if len(kinds) > 1:
                raise ValueError(_plain(_MIXED_MESSAGE))
            self.run_sheet["before"] = _as_column(before_vals)
            self.run_sheet["after"] = _as_column(after_vals)
            return self
        if after is not None:
            raise TypeError(
                _plain(
                    "Only before-and-after plans take a second list. "
                    "Please give one list of results."
                )
            )
        trials = list(self.run_sheet["trial"])
        values = _parse_all(results, trials, "trial", "result")
        self.run_sheet["result"] = _as_column(values)
        return self

    def instructions(self) -> str:
        """The steps to follow, as a numbered list in everyday English.

        Example:
            >>> plan = plan_comparison(["tea", "coffee"], times=2, seed=1)
            >>> plan.instructions().splitlines()[0]
            '1. Do the 4 trials in the order of the run sheet, from trial 1 to trial 4.'
        """
        steps = _instruction_steps(self)
        text = "\n".join(f"{i}. {step}" for i, step in enumerate(steps, start=1))
        if self.question:
            text = f"Your question: {self.question}\n\n" + text
        return text

    def save(self, path: str | os.PathLike[str]) -> pathlib.Path:
        """Save the run sheet as a CSV file that opens in any spreadsheet.

        Fill in the results there and read them back with :func:`load_plan`.

        Example:
            >>> import tempfile, pathlib
            >>> plan = plan_comparison(["tea", "coffee"], times=2, seed=1)
            >>> path = plan.save(pathlib.Path(tempfile.mkdtemp()) / "tea.csv")
            >>> path.name
            'tea.csv'
        """
        target = pathlib.Path(path)
        self.run_sheet.to_csv(target, index=False)
        return target

    def analyze(
        self, goal: str | float = "higher", noticeable_difference: float | None = None
    ) -> Verdict:
        """Analyze the recorded results; the same as :func:`analyze_results`.

        Args:
            goal: ``"higher"`` if bigger results are better, ``"lower"`` if smaller
                results are better, or a number if results close to it are best.
            noticeable_difference: The smallest difference you would care about
                (optional), in the units of your results.

        Example:
            >>> plan = plan_comparison(["tea", "coffee"], times=3, seed=1)
            >>> plan.record([6, 7, 9, 6, 9, 8]).analyze().confidence in ("clear", "likely", "unsure")
            True
        """
        from .analysis import analyze_results

        return analyze_results(self, goal, noticeable_difference)

    def __str__(self) -> str:
        sheet = self.run_sheet.astype(object).where(self.run_sheet.notna(), "")
        return self.instructions() + "\n\nRun sheet:\n" + sheet.to_string(index=False)


def _check_whole_number(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(_plain(f"Please give '{name}' as a whole number, such as 5."))
    return int(value)


def plan_comparison(
    options: Sequence[str],
    times: int,
    question: str | None = None,
    seed: int | None = None,
) -> Plan:
    """Plan a comparison of two or more options of one thing.

    Every option is tried ``times`` times, in a random order.

    Args:
        options: The words for the things to compare, for example
            ``["tea", "coffee"]``.
        times: How many times to try each option (at least 2).
        question: Your question in your own words (optional).
        seed: A number that makes the random order repeatable (optional).

    Returns:
        A :class:`Plan` whose run sheet has the columns ``trial``, ``option``
        and ``result`` (empty until you record it).

    Example:
        >>> plan = plan_comparison(["tea", "coffee"], times=3, seed=1)
        >>> sorted(plan.run_sheet["option"].unique())
        ['coffee', 'tea']
    """
    if isinstance(options, str) or not isinstance(options, Sequence):
        raise TypeError(
            _plain(
                "Please give the options as a list of words, "
                "such as ['tea', 'coffee']."
            )
        )
    if not all(isinstance(o, str) for o in options):
        raise TypeError(
            _plain(
                "Each option must be a word or a short phrase in quotes, "
                "such as ['tea', 'coffee']."
            )
        )
    if question is not None and not isinstance(question, str):
        raise TypeError(_plain("Please give the question as text in quotes."))
    if seed is not None:
        _check_whole_number(seed, "seed")
    n_times = _check_whole_number(times, "times")

    names = tuple(options)
    if len(set(names)) < 2:
        raise ValueError(
            _plain(
                "Please give at least two different options to compare, "
                "such as ['tea', 'coffee']."
            )
        )
    if len(set(names)) != len(names):
        raise ValueError(
            _plain("Please list each option only once, such as ['tea', 'coffee'].")
        )
    if n_times < 2:
        raise ValueError(
            _plain(
                "Please try each option at least twice, "
                f"so 'times' must be 2 or more (you gave {n_times})."
            )
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(np.repeat(np.array(names, dtype=object), n_times))
    run_sheet = pd.DataFrame(
        {
            "trial": np.arange(1, len(order) + 1),
            "option": order,
            "result": np.full(len(order), np.nan, dtype=float),
        }
    )
    return Plan(
        kind="comparison",
        run_sheet=run_sheet,
        question=question,
        choices={"option": names},
    )


def plan_combinations(
    settings: Mapping[str, Sequence[str]],
    times: int,
    question: str | None = None,
    seed: int | None = None,
) -> Plan:
    """Plan an experiment that changes two to four settings at the same time.

    Every combination of the settings' choices is tried ``times`` times, in a
    random order. The first word of each setting is the usual choice (the
    starting point for comparisons).

    Args:
        settings: Each setting's name mapped to its two choices, for example
            ``{"milk": ["no milk", "milk"], "sugar": ["no sugar", "sugar"]}``.
        times: How many times to try each combination (at least 2).
        question: Your question in your own words (optional).
        seed: A number that makes the random order repeatable (optional).

    Returns:
        A :class:`Plan` whose run sheet has the columns ``trial``, one column
        per setting (with your words) and ``result`` (empty until recorded).

    Example:
        >>> plan = plan_combinations(
        ...     {"milk": ["no milk", "milk"], "sugar": ["no sugar", "sugar"]},
        ...     times=2,
        ...     seed=1,
        ... )
        >>> len(plan.run_sheet)
        8
    """
    if not isinstance(settings, Mapping):
        raise TypeError(
            _plain(
                "Please give the settings as a dictionary, such as "
                "{'milk': ['no milk', 'milk'], 'sugar': ['no sugar', 'sugar']}."
            )
        )
    if question is not None and not isinstance(question, str):
        raise TypeError(_plain("Please give the question as text in quotes."))
    if seed is not None:
        _check_whole_number(seed, "seed")
    n_times = _check_whole_number(times, "times")

    for name, words in settings.items():
        if not isinstance(name, str):
            raise TypeError(
                _plain("Each setting name must be a word in quotes, such as 'milk'.")
            )
        if (
            isinstance(words, str)
            or not isinstance(words, Sequence)
            or not all(isinstance(w, str) for w in words)
        ):
            raise TypeError(
                _plain(
                    f"Please give the choices of '{name}' as a list of two words, "
                    "such as ['no milk', 'milk']."
                )
            )
    if not 2 <= len(settings) <= 4:
        raise ValueError(
            _plain("Please give two to four settings " f"(you gave {len(settings)}).")
        )
    for name, words in settings.items():
        if name in _RESERVED_COLUMNS:
            raise ValueError(
                _plain(
                    f"The setting name '{name}' is used for the run sheet itself. "
                    "Please pick another name."
                )
            )
        if len(words) != 2 or words[0] == words[1]:
            raise ValueError(
                _plain(
                    f"The setting '{name}' needs exactly two different choices, "
                    "such as ['no milk', 'milk']."
                )
            )
    if n_times < 2:
        raise ValueError(
            _plain(
                "Please try each combination at least twice, "
                f"so 'times' must be 2 or more (you gave {n_times})."
            )
        )

    grid = full_factorial(
        {name: list(words) for name, words in settings.items()}, replicates=n_times
    )
    rng = np.random.default_rng(seed)
    run_sheet = grid.iloc[rng.permutation(len(grid))].reset_index(drop=True)
    run_sheet.insert(0, "trial", np.arange(1, len(run_sheet) + 1))
    run_sheet["result"] = np.full(len(run_sheet), np.nan, dtype=float)
    return Plan(
        kind="combinations",
        run_sheet=run_sheet,
        question=question,
        choices={name: (words[0], words[1]) for name, words in settings.items()},
    )


def plan_before_after(
    subjects: Sequence[str],
    question: str | None = None,
) -> Plan:
    """Plan a before-and-after experiment on the same people or things.

    Measure each subject before the change and again after it. The order is
    the order you give, because every subject is compared with itself.

    Args:
        subjects: A name for each person or thing measured, for example
            ``["Juanito", "Peranito", "Sultanita"]`` (at least three, each listed once).
        question: Your question in your own words (optional).

    Returns:
        A :class:`Plan` whose run sheet has the columns ``subject``,
        ``before`` and ``after`` (both empty until you record them).

    Example:
        >>> plan = plan_before_after(["Juanito", "Peranito", "Sultanita"])
        >>> list(plan.run_sheet.columns)
        ['subject', 'before', 'after']
    """
    if isinstance(subjects, str) or not isinstance(subjects, Sequence):
        raise TypeError(
            _plain(
                "Please give the subjects as a list of names, "
                "such as ['Juanito', 'Peranito', 'Sultanita']."
            )
        )
    if not all(isinstance(s, str) for s in subjects):
        raise TypeError(
            _plain(
                "Each subject must be a name in quotes, "
                "such as ['Juanito', 'Peranito', 'Sultanita']."
            )
        )
    if question is not None and not isinstance(question, str):
        raise TypeError(_plain("Please give the question as text in quotes."))

    names = tuple(subjects)
    if len(set(names)) < 3:
        raise ValueError(
            _plain(
                "Please give at least three subjects to measure, "
                "such as ['Juanito', 'Peranito', 'Sultanita']."
            )
        )
    if len(set(names)) != len(names):
        raise ValueError(
            _plain(
                "Please list each subject only once, such as ['Juanito', 'Peranito', 'Sultanita']."
            )
        )

    run_sheet = pd.DataFrame(
        {
            "subject": np.array(names, dtype=object),
            "before": np.full(len(names), np.nan, dtype=float),
            "after": np.full(len(names), np.nan, dtype=float),
        }
    )
    return Plan(
        kind="before_after",
        run_sheet=run_sheet,
        question=question,
        choices={"subject": names},
    )


# ---------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------

_YES = frozenset({"yes", "y", "true"})
_NO = frozenset({"no", "n", "false"})
_MIXED_MESSAGE = (
    "The results mix numbers and yes/no answers. "
    "Please use only numbers, or only yes/no, for the whole experiment."
)


class _Unreadable(Exception):
    """A value that is neither a number nor a yes/no answer."""


def _parse_value(value: object) -> float | bool | None:
    """Turn one recorded value into a float, a bool, or ``None`` if missing."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or value is pd.NA:
        return None
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isnan(number):
            return None
        if not math.isfinite(number):
            raise _Unreadable
        return number
    if isinstance(value, str):
        text = value.strip()
        lowered = text.lower()
        if text == "" or lowered == "nan":
            return None
        if lowered in _YES:
            return True
        if lowered in _NO:
            return False
        try:
            number = float(text)
        except ValueError:
            raise _Unreadable from None
        if not math.isfinite(number):
            raise _Unreadable
        return number
    raise _Unreadable


def _kind_of(values: Sequence[float | bool]) -> str:
    return "yes/no" if isinstance(values[0], bool) else "number"


def _as_column(values: Sequence[float | bool]) -> np.ndarray:
    if _kind_of(values) == "yes/no":
        return np.array(values, dtype=bool)
    return np.array(values, dtype=float)


def _parse_all(
    values: object, labels: Sequence[object], label_word: str, what: str
) -> list[float | bool]:
    """Parse a list of recorded values, one per label (trial number or subject)."""
    if isinstance(values, (str, bytes)) or not isinstance(
        values, (Sequence, np.ndarray, pd.Series)
    ):
        raise TypeError(
            _plain(
                "Please give the results as a list, in the order of the run sheet, "
                "such as [7, 5, 8, 6]."
            )
        )
    items = list(values)
    if len(items) != len(labels):
        raise ValueError(
            _plain(
                "Expected {expected} {what}s (one per {label}), but got {got}."
            ).format(expected=len(labels), what=what, label=label_word, got=len(items))
        )
    parsed: list[float | bool] = []
    for label, item in zip(labels, items):
        where = f"Trial {label}" if label_word == "trial" else f"The {what} for {label}"
        try:
            value = _parse_value(item)
        except _Unreadable:
            raise ValueError(
                _plain(
                    "{where} has a value that could not be read ({item!r}). "
                    "Please use a number, or yes/no."
                ).format(where=where, item=item)
            ) from None
        if value is None:
            raise ValueError(
                _plain("{where} has no value yet. Please fill it in.").format(
                    where=where
                )
            )
        parsed.append(value)
    if len({isinstance(v, bool) for v in parsed}) > 1:
        raise ValueError(_plain(_MIXED_MESSAGE))
    return parsed


# ---------------------------------------------------------------------------
# Instructions
# ---------------------------------------------------------------------------


def _instruction_steps(plan: Plan) -> list[str]:
    """The numbered steps for a plan, in everyday English (numbers only filled in)."""
    finish = _plain(
        "When you are done, give the results to {call} in the same order, or fill "
        "in the saved file and read it back with load_plan(...). "
        "Then call plan.analyze() to get the answer."
    )
    if plan.kind == "before_after":
        n = len(plan.run_sheet)
        return [
            _plain(
                "Measure each of the {n} subjects before the change, and write the "
                "value in the 'before' column."
            ).format(n=n),
            _plain(
                "Make the change for every subject, and keep everything else as it was."
            ),
            _plain(
                "Measure each subject again, in the same way and under the same "
                "conditions, and write the value in the 'after' column."
            ),
            finish.format(call="plan.record(before, after)"),
        ]
    n = len(plan.run_sheet)
    steps = [
        _plain(
            "Do the {n} trials in the order of the run sheet, from trial 1 to trial {n}."
        ).format(n=n),
    ]
    if plan.kind == "combinations":
        steps.append(
            _plain(
                "For each trial, set every setting to the choice written in its column."
            )
        )
    steps += [
        _plain(
            "The order is random on purpose: it stops things like tiredness, the "
            "weather or the time of day from favouring one choice."
        ),
        _plain(
            "Keep everything else the same in every trial, and measure the result "
            "the same way each time."
        ),
        _plain(
            "After each trial, write the result in the 'result' column: a number "
            "(such as 7) or a yes/no answer."
        ),
        finish.format(call="plan.record([...])"),
    ]
    return steps


# ---------------------------------------------------------------------------
# Loading a saved plan
# ---------------------------------------------------------------------------


def load_plan(path: str | os.PathLike[str]) -> Plan:
    """Read a plan saved with :meth:`Plan.save`, with any results filled in.

    The kind of experiment is recognized from the columns of the file, so you
    can open it in a spreadsheet, type the results and save it again. If some
    results are filled in but others are not, the missing trial is named. The
    question is not stored in the file, and the choices of each setting are
    listed in the order they first appear in it.

    Example:
        >>> import tempfile, pathlib
        >>> plan = plan_comparison(["tea", "coffee"], times=2, seed=1)
        >>> path = plan.save(pathlib.Path(tempfile.mkdtemp()) / "tea.csv")
        >>> load_plan(path).kind
        'comparison'
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(
            _plain("Please give the file name as text, such as 'plan.csv'.")
        )
    source = pathlib.Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            _plain("Could not find the file {name}.").format(name=str(source))
        )
    table = pd.read_csv(source, dtype=str, keep_default_na=False)
    columns = [str(c) for c in table.columns]

    if set(columns) == {"subject", "before", "after"}:
        plan = plan_before_after([s.strip() for s in table["subject"]])
        if (table[["before", "after"]] != "").any().any():
            plan.record(list(table["before"]), list(table["after"]))
        return plan

    if "trial" not in columns or "result" not in columns:
        raise ValueError(_plain(_EXPECTED_COLUMNS))
    try:
        trials = [int(t) for t in table["trial"]]
    except ValueError:
        raise ValueError(
            _plain("The 'trial' column must contain whole numbers, such as 1, 2, 3.")
        ) from None
    table = table.assign(trial=trials).sort_values("trial").reset_index(drop=True)
    others = [c for c in columns if c not in ("trial", "result")]

    if others == ["option"]:
        options = tuple(dict.fromkeys(o.strip() for o in table["option"]))
        if len(options) < 2:
            raise ValueError(
                _plain("The file must compare at least two different options.")
            )
        kind: Literal["comparison", "combinations"] = "comparison"
        choices = {"option": options}
    elif 2 <= len(others) <= 4:
        choices = {}
        for name in others:
            words = tuple(dict.fromkeys(w.strip() for w in table[name]))
            if len(words) != 2:
                raise ValueError(
                    _plain(
                        "The column '{name}' should hold exactly two different choices, "
                        "but it has {count}."
                    ).format(name=name, count=len(words))
                )
            choices[name] = words
        kind = "combinations"
    else:
        raise ValueError(_plain(_EXPECTED_COLUMNS))

    run_sheet = table[["trial", *others]].copy()
    for name in others:
        run_sheet[name] = run_sheet[name].str.strip()
    run_sheet["result"] = np.full(len(run_sheet), np.nan, dtype=float)
    plan = Plan(kind=kind, run_sheet=run_sheet, question=None, choices=choices)
    if (table["result"] != "").any():
        plan.record(list(table["result"]))
    return plan


_EXPECTED_COLUMNS = (
    "This file does not look like a saved plan. Expected the columns "
    "'trial', 'option' and 'result' (a comparison); 'trial', two to four setting "
    "columns and 'result' (several settings); or 'subject', 'before' and 'after'."
)
