"""Taguchi robust parameter design: signal-to-noise ratios and crossed arrays."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from doe4all._validate import check_dataframe

KINDS = ("larger", "smaller", "nominal")


def signal_to_noise(y: ArrayLike, kind: str = "larger") -> np.ndarray:
    """Signal-to-noise ratio (dB) of each row of ``y`` (runs by replicates).

    * ``"larger"`` (larger is better): ``-10 log10(mean(1 / y^2))``, needs ``y > 0``.
    * ``"smaller"`` (smaller is better): ``-10 log10(mean(y^2))``.
    * ``"nominal"`` (nominal is best): ``10 log10(mean^2 / variance)`` with the
      sample variance; needs at least 2 replicates.

    A larger ratio is always better. A zero-variance row gives ``inf`` for
    ``"nominal"`` and a zero mean square gives ``inf`` for ``"smaller"``.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    a = np.asarray(y, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.size == 0:
        raise ValueError("y must be a 2-D array of runs by replicates")
    if not np.isfinite(a).all():
        raise ValueError("y must not contain NaN or infinite values")
    with np.errstate(divide="ignore"):
        if kind == "larger":
            if (a <= 0).any():
                raise ValueError("'larger' requires strictly positive responses")
            return -10.0 * np.log10(np.mean(1.0 / a**2, axis=1))
        if kind == "smaller":
            return -10.0 * np.log10(np.mean(a**2, axis=1))
        if a.shape[1] < 2:
            raise ValueError("'nominal' needs at least 2 replicates per run")
        var = a.var(axis=1, ddof=1)
        return 10.0 * np.log10(a.mean(axis=1) ** 2 / var)


def crossed_array(inner: pd.DataFrame, outer: pd.DataFrame) -> pd.DataFrame:
    """Cross an inner (control factor) array with an outer (noise factor) array.

    Returns every inner run combined with every outer run, with ``inner_run`` and
    ``outer_run`` columns (1-based).
    """
    check_dataframe("inner", inner)
    check_dataframe("outer", outer)
    clash = set(inner.columns) & set(outer.columns)
    if clash:
        raise ValueError(f"inner and outer share column names: {sorted(clash)}")
    rows = []
    for (i, ri), (o, ro) in itertools.product(inner.iterrows(), outer.iterrows()):
        rows.append(
            {**ri.to_dict(), **ro.to_dict(), "inner_run": i + 1, "outer_run": o + 1}
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True, eq=False)
class TaguchiResult:
    """Taguchi analysis.

    ``sn`` and ``mean`` are per inner run. ``level_means`` has the mean S/N ratio
    and mean response of every factor level. ``importance`` ranks the factors by
    the range (delta) of their level S/N means and gives each factor's percent
    contribution to the S/N sum of squares. ``best_levels`` maximizes the S/N
    ratio and ``predicted_sn`` is the additive prediction at those levels.
    """

    sn: pd.Series
    mean: pd.Series
    level_means: pd.DataFrame
    importance: pd.DataFrame
    best_levels: dict
    predicted_sn: float
    kind: str

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.taguchi_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def taguchi_analysis(
    inner: pd.DataFrame, responses: ArrayLike, kind: str = "larger"
) -> TaguchiResult:
    """Analyze an experiment run on a crossed array.

    ``inner`` holds the control-factor settings (one row per inner run) and
    ``responses`` is an array with one row per inner run and one column per outer
    (noise) run or replicate.
    """
    check_dataframe("inner", inner)
    resp = np.asarray(responses, dtype=float)
    if resp.ndim != 2 or resp.shape[0] != len(inner):
        raise ValueError("responses must have one row per inner run")
    sn = pd.Series(signal_to_noise(resp, kind), index=inner.index, name="sn")
    mean = pd.Series(resp.mean(axis=1), index=inner.index, name="mean")
    if not np.isfinite(sn).all():
        raise ValueError(
            "S/N ratio is infinite for some run (zero variance or zero response)"
        )
    grand = float(sn.mean())
    ss_total = float(((sn - grand) ** 2).sum())
    rows, imp, best = [], [], {}
    for f in inner.columns:
        g = pd.DataFrame({"sn": sn, "mean": mean, "level": inner[f]}).groupby("level")
        lm = g[["sn", "mean"]].mean()
        for level, r in lm.iterrows():
            rows.append((f, level, float(r["sn"]), float(r["mean"])))
        ss = float((g.size() * (lm["sn"] - grand) ** 2).sum())
        imp.append(
            (
                f,
                float(lm["sn"].max() - lm["sn"].min()),
                100 * ss / ss_total if ss_total > 0 else 0.0,
            )
        )
        best[f] = lm["sn"].idxmax()
    level_means = pd.DataFrame(
        rows, columns=["factor", "level", "mean_sn", "mean_response"]
    )
    importance = pd.DataFrame(imp, columns=["factor", "delta_sn", "pct_contribution"])
    importance["rank"] = (
        importance["delta_sn"].rank(ascending=False, method="min").astype(int)
    )
    importance = importance.set_index("factor")
    predicted = grand
    for f, lv in best.items():
        sub = level_means[(level_means["factor"] == f) & (level_means["level"] == lv)]
        predicted += float(sub["mean_sn"].iloc[0]) - grand
    return TaguchiResult(
        sn, mean, level_means, importance, best, float(predicted), kind
    )
