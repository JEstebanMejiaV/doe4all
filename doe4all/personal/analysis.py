"""Analysis of everyday experiments, with the answer in plain English.

:func:`analyze_results` (or :meth:`Plan.analyze`) turns recorded results into a
:class:`Verdict`: a short answer, a confidence word ("clear", "likely" or
"unsure"), a small table of averages and, for the curious, the technical details.

The confidence word follows one fixed rule. Each analysis reduces to one main
chance figure for the conclusion it states (the probability of seeing a gap
this large if the choices did not really differ): below 0.01 is "clear",
below 0.05 is "likely", anything else is "unsure".

Example:
    >>> from doe4all.personal import plan_comparison
    >>> plan = plan_comparison(["tea", "coffee"], times=4, seed=1)
    >>> verdict = plan.record([6, 6, 9, 9, 6, 9, 6, 9]).analyze()
    >>> verdict.best in ("tea", "coffee")
    True
"""

from __future__ import annotations

import itertools
import math
import numbers
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from .sizing import how_many_trials
from .wording import _plain, fmt_number, out_of

if TYPE_CHECKING:  # pragma: no cover
    from .plans import Plan

__all__ = ["Verdict", "analyze_results", "confidence_label"]

Confidence = Literal["clear", "likely", "unsure"]
_STRENGTH = {"unsure": 0, "likely": 1, "clear": 2}


def confidence_label(p_value: float) -> Confidence:
    """Map the main chance figure of an analysis to a confidence word.

    Below 0.01 is ``"clear"``, below 0.05 is ``"likely"``, otherwise ``"unsure"``.

    Example:
        >>> confidence_label(0.003), confidence_label(0.03), confidence_label(0.4)
        ('clear', 'likely', 'unsure')
    """
    if not math.isfinite(p_value) or p_value >= 0.05:
        return "unsure"
    return "clear" if p_value < 0.01 else "likely"


_CONFIDENCE_SENTENCE = {
    "clear": "This is a clear result: a gap this large is very unlikely to be luck.",
    "likely": (
        "This is likely, but not certain: a gap this large would be unusual by "
        "luck alone, and a few more trials would make it clearer."
    ),
}


@dataclass(frozen=True, eq=False)
class Verdict:
    """The outcome of an experiment, in everyday English.

    Attributes:
        answer: A short text with the conclusion and what to do next.
        confidence: ``"clear"``, ``"likely"`` or ``"unsure"``.
        best: The best option of a comparison, or ``None`` for other experiments.
        summary: A small table of the results of each option or choice.
        details: The technical side: the ``method`` used, the ``estimates`` with
            95 % intervals, the test ``statistic`` and the main ``p_value``.

    Example:
        >>> from doe4all.personal import plan_comparison
        >>> plan = plan_comparison(["tea", "coffee"], times=3, seed=1)
        >>> verdict = plan.record([6, 7, 9, 6, 9, 8]).analyze()
        >>> verdict.confidence in ("clear", "likely", "unsure")
        True
    """

    answer: str
    confidence: Confidence
    best: str | None
    summary: pd.DataFrame
    details: dict[str, Any]
    _chart: dict[str, Any] = field(default_factory=dict, repr=False)

    def __str__(self) -> str:
        table = self.summary.copy()
        for column in table.columns:
            if pd.api.types.is_float_dtype(table[column]):
                table[column] = table[column].map(fmt_number)
        return (
            f"{self.answer}\n\nConfidence: {self.confidence}\n\n" f"{table.to_string()}"
        )

    def chart(self, ax: Any = None) -> Any:
        """Draw the results, with the averages marked (needs matplotlib).

        Returns the matplotlib ``Axes``.

        Example:
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from doe4all.personal import plan_comparison
            >>> plan = plan_comparison(["tea", "coffee"], times=3, seed=1)
            >>> ax = plan.record([6, 7, 9, 6, 9, 8]).analyze().chart()
        """
        from doe4all.plots import _axes

        ax = _axes(ax)
        info = self._chart
        kind = info.get("kind")
        if kind == "groups":
            _chart_groups(ax, info)
        elif kind == "settings":
            _chart_settings(ax, info)
        else:
            _chart_before_after(ax, info)
        return ax


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def analyze_results(
    plan: Plan,
    goal: str | float = "higher",
    noticeable_difference: float | None = None,
) -> Verdict:
    """Analyze a plan whose results are recorded and answer in everyday English.

    Args:
        plan: A plan made with one of the ``plan_*`` functions, with results.
        goal: ``"higher"`` if bigger results are better, ``"lower"`` if smaller
            results are better, or a number if results close to it are best.
        noticeable_difference: The smallest difference you would care about, in
            the units of your results (optional). For yes/no results give it as
            a share, for example ``0.1`` for 10 percentage points.

    Returns:
        A :class:`Verdict`.

    Example:
        >>> from doe4all.personal import plan_comparison
        >>> plan = plan_comparison(["tea", "coffee"], times=3, seed=1)
        >>> _ = plan.record([6, 7, 9, 6, 9, 8])
        >>> analyze_results(plan, goal="higher").best in ("tea", "coffee")
        True
    """
    from .plans import Plan

    if not isinstance(plan, Plan):
        raise TypeError(
            _plain(
                "Please give a plan made with plan_comparison or a similar function."
            )
        )
    kind = plan.result_kind
    if kind is None:
        raise ValueError(
            _plain(
                "There are no results yet. Please record them first with "
                "plan.record([...]), then analyze."
            )
        )
    target = _check_goal(goal)
    if target is not None and kind == "yes/no":
        raise ValueError(
            _plain(
                "For yes/no results, please use goal='higher' (more yes is better) "
                "or goal='lower' (fewer yes is better)."
            )
        )
    nd = _check_noticeable(noticeable_difference)
    direction = goal if isinstance(goal, str) else "target"
    if plan.kind == "comparison":
        return _analyze_comparison(plan, direction, target, nd)
    if plan.kind == "combinations":
        return _analyze_combinations(plan, direction, target, nd)
    return _analyze_before_after(plan, direction, target, nd)


def _check_goal(goal: object) -> float | None:
    if isinstance(goal, str):
        if goal not in ("higher", "lower"):
            raise ValueError(
                _plain(
                    "Please give the goal as 'higher', 'lower' or a target number, "
                    "such as goal=8."
                )
            )
        return None
    if isinstance(goal, bool) or not isinstance(goal, numbers.Real):
        raise TypeError(
            _plain("Please give the goal as 'higher', 'lower' or a target number.")
        )
    if not math.isfinite(float(goal)):
        raise ValueError(_plain("Please give the target as an ordinary number."))
    return float(goal)


def _check_noticeable(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            _plain("Please give the noticeable difference as a number, such as 2.")
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(_plain("The noticeable difference must be a positive number."))
    return number


# ---------------------------------------------------------------------------
# Small statistics helpers
# ---------------------------------------------------------------------------


def _mean_gap_test(
    a: np.ndarray, b: np.ndarray
) -> tuple[float, float, float, float, float]:
    """Welch comparison of ``mean(a) - mean(b)``: (gap, low, high, t, p)."""
    gap = float(np.mean(a) - np.mean(b))
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return gap, gap, gap, (math.inf if gap else 0.0), (0.0 if gap else 1.0)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    t = gap / se
    p = float(2 * stats.t.sf(abs(t), df))
    half = float(stats.t.ppf(0.975, df)) * se
    return gap, gap - half, gap + half, float(t), p


def _paired_test(change: np.ndarray) -> tuple[float, float, float, float, float]:
    """Paired comparison of the mean change: (mean, low, high, t, p)."""
    mean = float(np.mean(change))
    se = float(np.std(change, ddof=1)) / math.sqrt(len(change))
    if se == 0:
        return mean, mean, mean, (math.inf if mean else 0.0), (0.0 if mean else 1.0)
    df = len(change) - 1
    t = mean / se
    half = float(stats.t.ppf(0.975, df)) * se
    return mean, mean - half, mean + half, t, float(2 * stats.t.sf(abs(t), df))


def _wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _share_gap(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float, float]:
    """Difference of shares p1 - p2 with Newcombe's interval and Fisher's test."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = _wilson(k1, n1)
    l2, u2 = _wilson(k2, n2)
    gap = p1 - p2
    low = gap - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    high = gap + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    p = float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])
    return gap, low, high, p


def _equivalence_p(gap: float, low: float, high: float, nd: float) -> float:
    """Chance figure of the 'practically the same' check (two one-sided tests)."""
    half = (high - low) / 2
    if half == 0:
        return 0.0 if abs(gap) < nd else 1.0
    se = half / 1.959963984540054
    lower = stats.norm.sf((gap + nd) / se)
    upper = stats.norm.cdf((gap - nd) / se)
    return float(max(lower, upper))


def _extra_trials(
    gap: float, spread: float, nd: float | None, done: int, per_group: int = 1
) -> int:
    """How many more trials per option (or per combination) would likely help."""
    target = nd if nd is not None else abs(gap)
    if target > 0 and spread > 0:
        try:
            needed = int(how_many_trials(target, spread))
        except ValueError:
            return max(done * 4 // per_group, 2)
        return max(math.ceil(needed / per_group) - done, 2)
    return max(done, 2)


_MANY_TRIALS = 50


def _unsure_sentence(extra: int, unit: str) -> str:
    text = _plain(
        "The results cannot tell them apart yet: the gap could just be chance. "
        "Try {unit} about {extra} more times, then analyze again."
    ).format(unit=unit, extra=extra)
    if extra > _MANY_TRIALS:
        text += " " + _plain(
            "That many trials are needed because the gap is so small; if a gap this "
            "small does not matter to you, they are as good as each other."
        )
    return text


def _more_subjects_sentence(extra: int) -> str:
    text = _plain(
        "The results cannot tell yet whether the change made a difference: the "
        "gap could just be chance. Measure about {extra} more subjects before and "
        "after, then analyze again."
    ).format(extra=extra)
    if extra > _MANY_TRIALS:
        text += " " + _plain(
            "That many are needed because the change is so small; if a change this "
            "small does not matter to you, the change made no real difference."
        )
    return text


def _practically_same_sentence(nd: float, low: float, high: float) -> str:
    return _plain(
        "In practice they are the same: the gap is somewhere between {low} and "
        "{high}, smaller than the {nd} you said you would notice."
    ).format(low=fmt_number(low), high=fmt_number(high), nd=fmt_number(nd))


def _estimates(rows: list[dict[str, Any]]) -> pd.DataFrame:
    table = pd.DataFrame(rows).set_index("comparison")
    return table[["estimate", "lower", "upper", "p_value"]]


# ---------------------------------------------------------------------------
# Comparison of options
# ---------------------------------------------------------------------------


def _analyze_comparison(
    plan: Plan, direction: str, target: float | None, nd: float | None
) -> Verdict:
    sheet = plan.run_sheet
    options = [o for o in plan.choices["option"] if (sheet["option"] == o).any()]
    groups = {o: sheet.loc[sheet["option"] == o, "result"].to_numpy() for o in options}
    if any(len(v) < 2 for v in groups.values()):
        raise ValueError(_plain("Each option needs at least two results to compare."))
    if plan.result_kind == "yes/no":
        return _comparison_yes_no(groups, options, direction, nd)
    return _comparison_numbers(groups, options, direction, target, nd)


def _comparison_numbers(
    groups: dict[str, np.ndarray],
    options: list[str],
    direction: str,
    target: float | None,
    nd: float | None,
) -> Verdict:
    values = {o: groups[o].astype(float) for o in options}
    scores = {
        o: (np.abs(v - target) if target is not None else v) for o, v in values.items()
    }
    means = {o: float(np.mean(scores[o])) for o in options}
    reverse = direction == "higher"
    ranked = sorted(options, key=lambda o: means[o], reverse=reverse)
    best, runner = ranked[0], ranked[1]
    # gap > 0 means best is better than the runner-up, in the original units
    if direction == "higher":
        gap, low, high, t, p = _mean_gap_test(scores[best], scores[runner])
    else:
        gap, low, high, t, p = _mean_gap_test(scores[runner], scores[best])

    summary = pd.DataFrame(
        {
            "trials": [len(values[o]) for o in options],
            "average": [float(np.mean(values[o])) for o in options],
        },
        index=pd.Index(options, name="option"),
    )
    if target is not None:
        summary["average distance to target"] = [means[o] for o in options]

    same = nd is not None and -nd < low and high < nd
    p_main = _equivalence_p(gap, low, high, nd) if same and nd is not None else p
    label = confidence_label(p_main)

    avg = {o: fmt_number(float(np.mean(values[o]))) for o in options}
    if same and nd is not None:
        lines = [_practically_same_sentence(nd, low, high)]
        lines.insert(
            0,
            _plain(
                "{best} and {runner} gave about the same results ({a} and {b} on average)."
            ).format(best=best, runner=runner, a=avg[best], b=avg[runner]),
        )
    else:
        if direction == "higher":
            head = _plain(
                "{best} gave the highest results: {a} on average, {gap} more than {runner} ({b})."
            )
        elif direction == "lower":
            head = _plain(
                "{best} gave the lowest results: {a} on average, {gap} less than {runner} ({b})."
            )
        else:
            head = _plain(
                "{best} came closest to the target of {target}: its results were "
                "{gap} closer to it on average than those of {runner} (averages {a} and {b})."
            )
        lines = [
            head.format(
                best=best,
                runner=runner,
                a=avg[best],
                b=avg[runner],
                gap=fmt_number(gap),
                target=fmt_number(target) if target is not None else "",
            )
        ]
        if len(options) > 2:
            lines.append(_plain("The other options were further behind."))
        if label == "unsure":
            spread = _pooled_sd([scores[best], scores[runner]])
            done = min(len(scores[best]), len(scores[runner]))
            lines.append(
                _unsure_sentence(_extra_trials(gap, spread, nd, done), "each option")
            )
        else:
            lines.append(_plain(_CONFIDENCE_SENTENCE[label]))

    details = {
        "method": (
            "Welch two-sample t-test, best option against the runner-up"
            + (" (on the distance to the target)" if target is not None else "")
            + ("; equivalence check against the noticeable difference" if same else "")
        ),
        "estimates": _estimates(
            [
                {
                    "comparison": f"{best} vs {runner}",
                    "estimate": gap,
                    "lower": low,
                    "upper": high,
                    "p_value": p,
                }
            ]
        ),
        "difference": gap,
        "statistic": t,
        "p_value": p_main,
    }
    chart = {"kind": "groups", "groups": values, "yes_no": False, "target": target}
    return Verdict(" ".join(lines), label, best, summary, details, chart)


def _pooled_sd(samples: list[np.ndarray]) -> float:
    num = sum((len(s) - 1) * np.var(s, ddof=1) for s in samples)
    den = sum(len(s) - 1 for s in samples)
    return float(math.sqrt(num / den)) if den > 0 else 0.0


def _comparison_yes_no(
    groups: dict[str, np.ndarray], options: list[str], direction: str, nd: float | None
) -> Verdict:
    counts = {o: int(np.sum(groups[o])) for o in options}
    totals = {o: len(groups[o]) for o in options}
    shares = {o: counts[o] / totals[o] for o in options}
    ranked = sorted(options, key=lambda o: shares[o], reverse=direction == "higher")
    best, runner = ranked[0], ranked[1]
    a, b = (best, runner) if direction == "higher" else (runner, best)
    gap, low, high, p = _share_gap(counts[a], totals[a], counts[b], totals[b])

    summary = pd.DataFrame(
        {
            "trials": [totals[o] for o in options],
            "yes": [counts[o] for o in options],
            "share of yes": [shares[o] for o in options],
        },
        index=pd.Index(options, name="option"),
    )
    same = nd is not None and -nd < low and high < nd
    p_main = _equivalence_p(gap, low, high, nd) if same and nd is not None else p
    label = confidence_label(p_main)

    tally = "; ".join(f"{o}: yes in {out_of(counts[o], totals[o])}" for o in options)
    lines = [tally + "."]
    if same and nd is not None:
        lines.append(_practically_same_sentence(nd, low, high))
    else:
        word = "most" if direction == "higher" else "fewest"
        lines.append(
            _plain("{best} had the {word} yes answers.").format(best=best, word=word)
        )
        if label == "unsure":
            pbar = (counts[best] + counts[runner]) / (totals[best] + totals[runner])
            spread = math.sqrt(pbar * (1 - pbar))
            done = min(totals[best], totals[runner])
            lines.append(
                _unsure_sentence(_extra_trials(gap, spread, nd, done), "each option")
            )
        else:
            lines.append(_plain(_CONFIDENCE_SENTENCE[label]))

    details = {
        "method": "Fisher exact test, best option against the runner-up; Newcombe interval",
        "estimates": _estimates(
            [
                {
                    "comparison": f"{best} vs {runner} (share of yes)",
                    "estimate": gap,
                    "lower": low,
                    "upper": high,
                    "p_value": p,
                }
            ]
        ),
        "difference": gap,
        "statistic": gap,
        "p_value": p_main,
    }
    chart = {"kind": "groups", "groups": groups, "yes_no": True, "target": None}
    return Verdict(" ".join(lines), label, best, summary, details, chart)


# ---------------------------------------------------------------------------
# Several settings at once
# ---------------------------------------------------------------------------


def _analyze_combinations(
    plan: Plan, direction: str, target: float | None, nd: float | None
) -> Verdict:
    sheet = plan.run_sheet
    names = list(plan.choices)
    codes = pd.DataFrame(
        {
            f"s{i}": np.where(sheet[name] == plan.choices[name][1], 1.0, -1.0)
            for i, name in enumerate(names)
        }
    )
    yes_no = plan.result_kind == "yes/no"
    y = sheet["result"].to_numpy().astype(float)
    score = np.abs(y - target) if target is not None else y
    better_high = direction == "higher"

    rows: list[dict[str, Any]] = []
    settings_text: list[tuple[str, dict[str, Any], float, float, float, float]] = []
    for i, name in enumerate(names):
        first, second = plan.choices[name]
        mask = codes[f"s{i}"].to_numpy() > 0
        effect = float(np.mean(y[mask]) - np.mean(y[~mask]))
        rows.append(
            {"setting": name, "first": first, "second": second, "effect": effect}
        )

    if yes_no:
        method, tests = _settings_tests_yes_no(codes, y, names)
    else:
        method, tests = _settings_tests_numbers(codes, score, names)

    estimates = []
    labels: dict[str, Confidence] = {}
    for i, row in enumerate(rows):
        name = row["setting"]
        est, low, high, p = tests[f"s{i}"]
        labels[name] = confidence_label(p)
        estimates.append(
            {
                "comparison": f"{name}: {row['second']} vs {row['first']}",
                "estimate": est,
                "lower": low,
                "upper": high,
                "p_value": p,
            }
        )
        settings_text.append((name, row, est, low, high, p))

    changing, steady = [], []
    for name, row, est, low, high, p in settings_text:
        # est is the change of the score when going from the first to the second choice
        if direction == "higher":
            second_better = est > 0
        else:
            second_better = est < 0
        better, worse = (
            (row["second"], row["first"])
            if second_better
            else (row["first"], row["second"])
        )
        size = fmt_number(abs(row["effect"]))
        if labels[name] != "unsure":
            if yes_no:
                share = {
                    w: float(np.mean(y[(sheet[name] == w).to_numpy()]))
                    for w in (better, worse)
                }
                phrase = _plain(
                    "'{better}' gives {more} yes answers than '{worse}' ({pb}% against {pw}%)"
                ).format(
                    better=better,
                    worse=worse,
                    more="more" if better_high else "fewer",
                    pb=round(100 * share[better]),
                    pw=round(100 * share[worse]),
                )
                changing.append(f"- {name}: {phrase} ({labels[name]}).")
                continue
            if target is not None:
                phrase = _plain(
                    "'{better}' brings the results closer to the target than '{worse}'"
                )
            elif better_high:
                phrase = _plain(
                    "'{better}' gives higher results than '{worse}', by {size} on average"
                )
            else:
                phrase = _plain(
                    "'{better}' gives lower results than '{worse}', by {size} on average"
                )
            changing.append(
                f"- {name}: "
                + phrase.format(better=better, worse=worse, size=size)
                + f" ({labels[name]})."
            )
        elif nd is not None and -nd < low and high < nd:
            steady.append(
                f"- {name}: "
                + _plain("'{a}' and '{b}' are practically the same.").format(
                    a=row["first"], b=row["second"]
                )
            )
        else:
            steady.append(
                f"- {name}: "
                + _plain(
                    "no clear difference between '{a}' and '{b}' (gap {size})."
                ).format(a=row["first"], b=row["second"], size=size)
            )

    interactions = []
    for key, (est, low, high, p) in tests.items():
        if ":" in key and confidence_label(p) == "clear":
            i, j = (int(k[1:]) for k in key.split(":"))
            interactions.append(
                _plain("The effect of '{a}' depends on the choice of '{b}'.").format(
                    a=names[i], b=names[j]
                )
            )

    cells = sheet.assign(_score=score).groupby(names, sort=False)["_score"].mean()
    best_cell = tuple(cells.idxmax() if direction == "higher" else cells.idxmin())
    cell_avg = sheet.assign(_y=y).groupby(names, sort=False)["_y"].mean()

    reported = [
        p for (_, _, _, _, _, p) in settings_text if confidence_label(p) != "unsure"
    ]
    all_p = [p for (_, _, _, _, _, p) in settings_text]
    p_main = max(reported) if reported else min(all_p)
    label = confidence_label(p_main)

    lines = []
    if changing:
        lines.append(_plain("What changes the result:"))
        lines += changing
    if steady:
        lines.append(_plain("What makes no clear difference:"))
        lines += steady
    lines += interactions
    best_value = float(cell_avg.loc[best_cell])
    lines.append(
        _plain("Best combination you tried: {cell} ({value}).").format(
            cell=", ".join(str(c) for c in best_cell),
            value=(
                f"yes in {round(100 * best_value)}% of its trials"
                if yes_no
                else f"average {fmt_number(best_value)}"
            ),
        )
    )
    if label == "unsure":
        resid = _residual_sd(codes, score)
        biggest = max(abs(r["effect"]) for r in rows)
        times = int(sheet.groupby(names).size().min())
        k = 2 ** (len(names) - 1)
        lines.append(
            _unsure_sentence(
                _extra_trials(biggest, resid, nd, times, per_group=k),
                "each combination",
            )
        )
    else:
        lines.append(_plain(_CONFIDENCE_SENTENCE[label]))

    summary_rows = []
    for name in names:
        for word in plan.choices[name]:
            part = y[(sheet[name] == word).to_numpy()]
            summary_rows.append(
                {
                    "setting": name,
                    "choice": word,
                    "trials": len(part),
                    ("share of yes" if yes_no else "average"): float(np.mean(part)),
                }
            )
    summary = pd.DataFrame(summary_rows).set_index(["setting", "choice"])
    details = {
        "method": method,
        "estimates": _estimates(estimates),
        "statistic": None,
        "p_value": p_main,
    }
    chart = {"kind": "settings", "summary": summary, "yes_no": yes_no}
    return Verdict("\n".join(lines), label, None, summary, details, chart)


def _settings_tests_numbers(
    codes: pd.DataFrame, score: np.ndarray, names: list[str]
) -> tuple[str, dict[str, tuple[float, float, float, float]]]:
    from doe4all.analysis import conf_int, fit

    data = codes.assign(_y=score)
    keys = list(codes.columns)
    pairs = [f"{a}:{b}" for a, b in itertools.combinations(keys, 2)]
    formula = " + ".join(keys + pairs)
    if len(data) - (1 + len(keys) + len(pairs)) < 2:
        formula = " + ".join(keys)
        pairs = []
    model = fit(data, "_y", formula)
    ci = conf_int(model)
    out = {}
    for key in keys + pairs:
        coef = model.coefficients.loc[key]
        p = float(coef["p_value"]) if math.isfinite(coef["p_value"]) else 1.0
        # two times the coefficient is the change from the first to the second choice
        out[key] = (
            2 * float(coef["estimate"]),
            2 * float(ci.loc[key, "lower"]),
            2 * float(ci.loc[key, "upper"]),
            p,
        )
    method = (
        "Least-squares model on -1/+1 codes with "
        + (
            "each setting and every two-setting interaction"
            if pairs
            else "each setting"
        )
        + "; t-test of each coefficient"
    )
    return method, out


def _settings_tests_yes_no(
    codes: pd.DataFrame, y: np.ndarray, names: list[str]
) -> tuple[str, dict[str, tuple[float, float, float, float]]]:
    # Fisher's exact test per setting; a logistic Wald test breaks down when an
    # effect is strong (Hauck-Donner effect) and would report p close to 1.
    out: dict[str, tuple[float, float, float, float]] = {}
    for key in codes.columns:
        mask = codes[key].to_numpy() > 0
        k1, n1 = int(y[mask].sum()), int(mask.sum())
        k0, n0 = int(y[~mask].sum()), int((~mask).sum())
        out[key] = _share_gap(k1, n1, k0, n0)
    method = "Fisher exact test of each setting on its yes/no counts; Newcombe interval"
    return method, out


def _residual_sd(codes: pd.DataFrame, score: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(codes)), codes.to_numpy()])
    beta, *_ = np.linalg.lstsq(X, score, rcond=None)
    resid = score - X @ beta
    dof = len(score) - X.shape[1]
    return float(math.sqrt(resid @ resid / dof)) if dof > 0 else float(np.std(score))


# ---------------------------------------------------------------------------
# Before and after
# ---------------------------------------------------------------------------


def _analyze_before_after(
    plan: Plan, direction: str, target: float | None, nd: float | None
) -> Verdict:
    sheet = plan.run_sheet
    before = sheet["before"].to_numpy()
    after = sheet["after"].to_numpy()
    n = len(sheet)
    if plan.result_kind == "yes/no":
        return _before_after_yes_no(
            before.astype(bool), after.astype(bool), direction, sheet
        )
    before, after = before.astype(float), after.astype(float)
    raw = after - before
    if target is not None:
        score_change = np.abs(before - target) - np.abs(after - target)  # >0 = closer
        mean, low, high, t, p = _paired_test(score_change)
    else:
        mean, low, high, t, p = _paired_test(raw)
    raw_mean = float(np.mean(raw))
    same = nd is not None and -nd < low and high < nd
    p_main = _equivalence_p(mean, low, high, nd) if same and nd is not None else p
    label = confidence_label(p_main)

    b_avg, a_avg = fmt_number(float(before.mean())), fmt_number(float(after.mean()))
    lines = []
    if same and nd is not None:
        lines.append(
            _plain(
                "After the change the result stayed about the same (from {b} to {a} on average)."
            ).format(b=b_avg, a=a_avg)
        )
        lines.append(_practically_same_sentence(nd, low, high))
    elif label == "unsure":
        lines.append(
            _plain(
                "After the change the result stayed about the same: it moved by {m} on "
                "average (from {b} to {a})."
            ).format(m=fmt_number(raw_mean), b=b_avg, a=a_avg)
        )
        spread = float(np.std(raw, ddof=1))
        extra = _extra_trials(raw_mean, spread / math.sqrt(2), nd, n)
        lines.append(_more_subjects_sentence(extra))
    else:
        word = "went up" if raw_mean > 0 else "went down"
        lines.append(
            _plain(
                "After the change the result {word} by {m} on average (from {b} to {a})."
            ).format(word=word, m=fmt_number(abs(raw_mean)), b=b_avg, a=a_avg)
        )
        if target is not None:
            lines.append(
                _plain("The results moved {how} the target of {t}.").format(
                    how="closer to" if mean > 0 else "further from",
                    t=fmt_number(target),
                )
            )
        elif (raw_mean > 0) == (direction == "higher"):
            lines.append(_plain("That is the direction you wanted."))
        else:
            lines.append(_plain("That is the opposite of the direction you wanted."))
        lines.append(_plain(_CONFIDENCE_SENTENCE[label]))
        ups = int(np.sum(raw > 0))
        lines.append(
            _plain(
                "It went up for {ups} and down for {downs} of the {n} subjects."
            ).format(ups=ups, downs=int(np.sum(raw < 0)), n=n)
        )

    summary = pd.DataFrame(
        {"average": [float(before.mean()), float(after.mean()), raw_mean]},
        index=pd.Index(["before", "after", "change"], name="measurement"),
    )
    details = {
        "method": "Paired t-test of the change"
        + (" in the distance to the target" if target is not None else "")
        + ("; equivalence check against the noticeable difference" if same else ""),
        "estimates": _estimates(
            [
                {
                    "comparison": (
                        "after - before" if target is None else "closer to target"
                    ),
                    "estimate": mean,
                    "lower": low,
                    "upper": high,
                    "p_value": p,
                }
            ]
        ),
        "difference": raw_mean,
        "statistic": t,
        "p_value": p_main,
    }
    chart = {
        "kind": "before_after",
        "before": before,
        "after": after,
        "subjects": list(sheet["subject"]),
        "yes_no": False,
    }
    return Verdict(" ".join(lines), label, None, summary, details, chart)


def _before_after_yes_no(
    before: np.ndarray, after: np.ndarray, direction: str, sheet: pd.DataFrame
) -> Verdict:
    n = len(before)
    became_no = int(np.sum(before & ~after))
    became_yes = int(np.sum(~before & after))
    changed = became_no + became_yes
    p = float(stats.binomtest(became_yes, changed, 0.5).pvalue) if changed else 1.0
    label = confidence_label(p)
    kb, ka = int(before.sum()), int(after.sum())
    gap = (ka - kb) / n
    lines = [
        _plain("Before: yes in {b}. After: yes in {a}.").format(
            b=out_of(kb, n), a=out_of(ka, n)
        )
    ]
    if label == "unsure":
        lines.append(_more_subjects_sentence(max(n, 2)))
    else:
        word = "went up" if gap > 0 else "went down"
        lines.append(
            _plain("The share of yes {word} after the change.").format(word=word)
        )
        lines.append(_plain(_CONFIDENCE_SENTENCE[label]))
    summary = pd.DataFrame(
        {"yes": [kb, ka], "subjects": [n, n], "share of yes": [kb / n, ka / n]},
        index=pd.Index(["before", "after"], name="measurement"),
    )
    details = {
        "method": "Exact McNemar test on the subjects who changed their answer",
        "estimates": pd.DataFrame(
            {"estimate": [gap], "lower": [np.nan], "upper": [np.nan], "p_value": [p]},
            index=pd.Index(["after - before (share of yes)"], name="comparison"),
        ),
        "difference": gap,
        "statistic": became_yes,
        "p_value": p,
    }
    chart = {
        "kind": "before_after",
        "before": before.astype(float),
        "after": after.astype(float),
        "subjects": list(sheet["subject"]),
        "yes_no": True,
    }
    return Verdict(" ".join(lines), label, None, summary, details, chart)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def _chart_groups(ax: Any, info: dict[str, Any]) -> None:
    groups = info["groups"]
    names = list(groups)
    rng = np.random.default_rng(0)
    if info["yes_no"]:
        shares = [float(np.mean(groups[o])) for o in names]
        ax.bar(names, [100 * s for s in shares], color="C0", alpha=0.7)
        ax.set_ylabel("share of yes (%)")
    else:
        for i, o in enumerate(names):
            values = np.asarray(groups[o], dtype=float)
            ax.scatter(
                i + rng.uniform(-0.08, 0.08, len(values)), values, alpha=0.7, zorder=3
            )
            ax.hlines(
                values.mean(), i - 0.3, i + 0.3, colors="k", linewidth=2.5, zorder=4
            )
        if info.get("target") is not None:
            ax.axhline(info["target"], color="red", linestyle="--", label="target")
            ax.legend()
        ax.set_xticks(range(len(names)), names)
        ax.set_ylabel("result (black line: average)")
    ax.set_title("Results of each option")


def _chart_settings(ax: Any, info: dict[str, Any]) -> None:
    summary = info["summary"]
    column = "share of yes" if info["yes_no"] else "average"
    labels, values, colors = [], [], []
    for i, (setting, choice) in enumerate(summary.index):
        labels.append(f"{setting}:\n{choice}")
        values.append(float(summary.loc[(setting, choice), column]))
        colors.append(
            f"C{list(summary.index.get_level_values(0).unique()).index(setting)}"
        )
    ax.bar(range(len(values)), values, color=colors, alpha=0.8)
    ax.set_xticks(range(len(values)), labels)
    ax.set_ylabel(column)
    ax.set_title("Average result for each choice of each setting")


def _chart_before_after(ax: Any, info: dict[str, Any]) -> None:
    before, after = info["before"], info["after"]
    for b, a in zip(before, after):
        ax.plot([0, 1], [b, a], color="0.6", marker="o", alpha=0.7)
    ax.plot(
        [0, 1],
        [np.mean(before), np.mean(after)],
        color="C3",
        marker="o",
        linewidth=3,
        label="average",
    )
    ax.set_xticks([0, 1], ["before", "after"])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel("share of yes" if info["yes_no"] else "result")
    ax.legend()
    ax.set_title("Each line is one subject")
