"""Information criteria and hierarchical model selection for factorial designs."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from doe4all._validate import (
    check_dataframe,
    check_int,
    check_open_unit,
    require_columns,
)
from doe4all.analysis import FitResult, fit


def loglik(fit_result: FitResult) -> float:
    """Gaussian log-likelihood at the least-squares fit."""
    n = len(fit_result.residuals)
    rss = max(float(fit_result.residuals @ fit_result.residuals), 1e-300)
    return float(-0.5 * n * (np.log(2 * np.pi) + np.log(rss / n) + 1.0))


def aic(fit_result: FitResult) -> float:
    """Akaike information criterion (the error variance counts as a parameter)."""
    k = fit_result.coefficients.shape[0] + 1
    return float(-2.0 * loglik(fit_result) + 2.0 * k)


def bic(fit_result: FitResult) -> float:
    """Bayesian information criterion."""
    k = fit_result.coefficients.shape[0] + 1
    n = len(fit_result.residuals)
    return float(-2.0 * loglik(fit_result) + k * np.log(n))


@dataclass(frozen=True, eq=False)
class SelectionResult:
    """Chosen terms, the path of steps taken, and the final fit."""

    formula: str
    terms: list[str]
    path: pd.DataFrame
    fit: FitResult

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.selection_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def _gauss_crit(rss: float, n: int, p: int, criterion: str) -> float:
    ll = -0.5 * n * (np.log(2 * np.pi) + np.log(max(rss, 1e-300) / n) + 1.0)
    penalty = 2.0 if criterion == "aic" else np.log(n)
    return float(-2.0 * ll + penalty * (p + 1))


def select_model(
    data: pd.DataFrame,
    response: str,
    factors: Sequence[str],
    max_order: int = 2,
    direction: str = "backward",
    criterion: str = "aic",
    alpha_in: float = 0.05,
    alpha_out: float = 0.10,
    hierarchy: bool = True,
    start: Sequence[str] | None = None,
    min_resid_df: int = 3,
) -> SelectionResult:
    """Stepwise selection of main effects and interactions.

    ``direction`` is ``"backward"``, ``"forward"`` or ``"both"``. ``criterion`` is
    ``"aic"``, ``"bic"`` or ``"pvalue"`` (partial F tests with ``alpha_in`` /
    ``alpha_out``). With ``hierarchy=True`` an interaction is only added when all
    its lower-order parents are in the model, and a term is only dropped when no
    remaining term contains it. Factors must be numeric (for example coded -1/+1).

    Models with fewer than ``min_resid_df`` residual degrees of freedom are never
    chosen: near saturation the likelihood criteria reward any extra term, so the
    search would otherwise keep adding noise. Terms that are exactly aliased with
    the current model (for example in a fold-over design) cannot be added.
    """
    check_dataframe("data", data)
    check_int("max_order", max_order, 1)
    check_int("min_resid_df", min_resid_df, 1)
    check_open_unit("alpha_in", alpha_in)
    check_open_unit("alpha_out", alpha_out)
    if direction not in ("backward", "forward", "both"):
        raise ValueError("direction must be 'backward', 'forward' or 'both'")
    if criterion not in ("aic", "bic", "pvalue"):
        raise ValueError("criterion must be 'aic', 'bic' or 'pvalue'")
    factors = list(factors)
    require_columns(data, [response, *factors])
    df = data[[response, *factors]].dropna().reset_index(drop=True)
    for f in factors:
        if not pd.api.types.is_numeric_dtype(df[f]):
            raise ValueError(f"factor {f!r} must be numeric")
    y = df[response].to_numpy(float)
    n = len(y)

    universe = [
        c
        for r in range(1, min(max_order, len(factors)) + 1)
        for c in itertools.combinations(factors, r)
    ]
    cols = {t: np.prod([df[v].to_numpy(float) for v in t], axis=0) for t in universe}
    name = lambda t: ":".join(t)  # noqa: E731

    def rss_of(terms):
        X = np.column_stack([np.ones(n)] + [cols[t] for t in terms])
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ coef
        return float(r @ r), int(np.linalg.matrix_rank(X))

    def score(terms):
        rss, rank = rss_of(terms)
        if n - rank < min_resid_df:
            return float("inf")  # too few residual df to judge the model
        return _gauss_crit(rss, n, rank, "bic" if criterion == "bic" else "aic")

    def removable(current):
        out = []
        for t in current:
            if hierarchy and any(set(t) < set(u) for u in current):
                continue
            out.append(t)
        return out

    def addable(current):
        out = []
        base_rank = rss_of(current)[1]
        for t in universe:
            if t in current:
                continue
            if hierarchy and len(t) > 1:
                parents = [
                    tuple(sorted(c, key=factors.index))
                    for c in itertools.combinations(t, len(t) - 1)
                ]
                if not all(p in current for p in parents):
                    continue
            new_rank = rss_of(current + [t])[1]
            if new_rank <= base_rank or n - new_rank < min_resid_df:
                continue  # aliased with the current model, or too few df left
            out.append(t)
        return out

    def parse_start():
        if start is None:
            return None
        terms = []
        for s in start:
            t = tuple(s.split(":"))
            if t not in cols:
                raise ValueError(f"unknown start term {s!r}")
            terms.append(t)
        return terms

    given = parse_start()
    if given is not None:
        current = list(given)
    elif direction == "backward":
        current = list(universe)
    else:
        current = []
    if current and rss_of(current)[1] < len(current) + 1:
        raise ValueError(
            "the starting model is rank deficient (some terms are aliased); "
            "start from fewer terms or use direction='forward'"
        )
    rows: list[tuple] = [(0, "start", "", None, len(current))]

    def partial_p(terms, extra=None, drop=None):
        """Partial F-test p-value for adding ``extra`` or dropping ``drop``."""
        big = terms + [extra] if extra is not None else list(terms)
        small = [t for t in terms if t != drop] if drop is not None else list(terms)
        rss_big, rank_big = rss_of(big)
        rss_small, rank_small = rss_of(small)
        df_res = n - rank_big
        if df_res <= 0:
            raise ValueError(
                "no residual degrees of freedom for p-value based selection"
            )
        num = max(rss_small - rss_big, 0.0) / max(rank_big - rank_small, 1)
        f = num / (rss_big / df_res) if rss_big > 0 else np.inf
        return float(stats.f.sf(f, max(rank_big - rank_small, 1), df_res))

    step = 0
    while step < 10 * (len(universe) + 1):
        move = None
        if criterion == "pvalue":
            if direction in ("backward", "both") and current:
                cands = [(partial_p(current, drop=t), t) for t in removable(current)]
                if cands:
                    p, t = max(cands, key=lambda x: x[0])
                    if p > alpha_out:
                        move = ("drop", t, p)
            if move is None and direction in ("forward", "both"):
                cands = [(partial_p(current, extra=t), t) for t in addable(current)]
                if cands:
                    p, t = min(cands, key=lambda x: x[0])
                    if p < alpha_in:
                        move = ("add", t, p)
        else:
            base = score(current)
            best: tuple[float, tuple[str, tuple[str, ...]] | None] = (base, None)
            if direction in ("backward", "both"):
                for t in removable(current):
                    s = score([u for u in current if u != t])
                    if s < best[0] - 1e-9:
                        best = (s, ("drop", t))
            if direction in ("forward", "both"):
                for t in addable(current):
                    s = score(current + [t])
                    if s < best[0] - 1e-9:
                        best = (s, ("add", t))
            if best[1] is not None:
                move = (best[1][0], best[1][1], best[0])
        if move is None:
            break
        action, t, val = move
        current = current + [t] if action == "add" else [u for u in current if u != t]
        step += 1
        rows.append((step, action, name(t), float(val), len(current)))
    names = [name(t) for t in current]
    formula = " + ".join(names) if names else "1"
    path = pd.DataFrame(rows, columns=["step", "action", "term", "value", "n_terms"])
    path["value"] = path["value"].astype(float)
    return SelectionResult(formula, names, path, fit(df, response, formula))
