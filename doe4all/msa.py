"""Measurement system analysis (gauge R&R) and process capability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats

from doe4all._validate import (
    check_dataframe,
    check_open_unit,
    check_positive,
    require_columns,
)

_D2_INDIVIDUALS = 1.128  # d2 for moving ranges of length 2


@dataclass(frozen=True, eq=False)
class GaugeRRResult:
    """Crossed gauge R&R study.

    ``anova`` is the two-way ANOVA table. ``components`` has the variance, percent
    contribution, standard deviation, study variation (``study_factor`` standard
    deviations) and percent study variation of each source. ``ndc`` is the number
    of distinct categories ``1.41 * sigma_part / sigma_grr``. ``interaction_pooled``
    is True when the part-by-operator term was not significant and was pooled into
    the error.
    """

    anova: pd.DataFrame
    components: pd.DataFrame
    ndc: float
    interaction_pooled: bool

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.grr_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def gauge_rr(
    data: pd.DataFrame,
    response: str,
    part: str,
    operator: str,
    alpha_interaction: float = 0.25,
    study_factor: float = 6.0,
) -> GaugeRRResult:
    """Crossed gauge R&R by the ANOVA method.

    Every part must be measured by every operator the same number of times
    (at least 2). Negative variance estimates are set to zero.
    """
    check_dataframe("data", data)
    check_open_unit("alpha_interaction", alpha_interaction)
    check_positive("study_factor", study_factor)
    require_columns(data, [response, part, operator])
    df = data[[response, part, operator]].dropna()
    cell = df.groupby([part, operator])[response]
    sizes = cell.size()
    a, b = df[part].nunique(), df[operator].nunique()
    if a < 2 or b < 2:
        raise ValueError("need at least 2 parts and 2 operators")
    if len(sizes) != a * b or sizes.nunique() != 1:
        raise ValueError(
            "the study must be balanced: same replicates for every part and operator"
        )
    r = int(sizes.iloc[0])
    if r < 2:
        raise ValueError("need at least 2 replicates per part and operator")
    y = df[response].to_numpy(float)
    grand = y.mean()
    pm = df.groupby(part)[response].mean()
    om = df.groupby(operator)[response].mean()
    cm = cell.mean().unstack()
    ss_p = b * r * float(((pm - grand) ** 2).sum())
    ss_o = a * r * float(((om - grand) ** 2).sum())
    inter = cm.sub(pm, axis=0).sub(om, axis=1) + grand
    ss_po = r * float((inter**2).to_numpy().sum())
    ss_e = float(((df[response] - cell.transform("mean")) ** 2).sum())
    dfs = {"p": a - 1, "o": b - 1, "po": (a - 1) * (b - 1), "e": a * b * (r - 1)}
    ms = {
        "p": ss_p / dfs["p"],
        "o": ss_o / dfs["o"],
        "po": ss_po / dfs["po"],
        "e": ss_e / dfs["e"],
    }
    f_po = ms["po"] / ms["e"] if ms["e"] > 0 else np.inf
    p_po = float(stats.f.sf(f_po, dfs["po"], dfs["e"]))
    pooled = p_po > alpha_interaction
    if pooled:
        ms_err = (ss_po + ss_e) / (dfs["po"] + dfs["e"])
        s_e, s_po = ms_err, 0.0
        s_o = max(0.0, (ms["o"] - ms_err) / (a * r))
        s_p = max(0.0, (ms["p"] - ms_err) / (b * r))
    else:
        s_e = ms["e"]
        s_po = max(0.0, (ms["po"] - ms["e"]) / r)
        s_o = max(0.0, (ms["o"] - ms["po"]) / (a * r))
        s_p = max(0.0, (ms["p"] - ms["po"]) / (b * r))
    s_reprod = s_o + s_po
    s_grr = s_e + s_reprod
    s_tot = s_grr + s_p
    if s_tot <= 0:
        raise ValueError("total variation is zero")

    def fp(num, den, dn, dd):
        f = num / den if den > 0 else np.inf
        return f, float(stats.f.sf(f, dn, dd))

    rows = [
        (part, ss_p, dfs["p"], ms["p"], *fp(ms["p"], ms["po"], dfs["p"], dfs["po"])),
        (
            operator,
            ss_o,
            dfs["o"],
            ms["o"],
            *fp(ms["o"], ms["po"], dfs["o"], dfs["po"]),
        ),
        (f"{part}*{operator}", ss_po, dfs["po"], ms["po"], f_po, p_po),
        ("Repeatability", ss_e, dfs["e"], ms["e"], np.nan, np.nan),
        ("Total", ss_p + ss_o + ss_po + ss_e, a * b * r - 1, np.nan, np.nan, np.nan),
    ]
    table = pd.DataFrame(
        rows, columns=["source", "sum_sq", "df", "mean_sq", "F", "p_value"]
    )
    var = {
        "Total Gauge R&R": s_grr,
        "Repeatability": s_e,
        "Reproducibility": s_reprod,
        operator: s_o,
        f"{operator}*{part}": s_po,
        "Part-to-Part": s_p,
        "Total Variation": s_tot,
    }
    comp = pd.DataFrame({"variance": pd.Series(var)})
    comp["pct_contribution"] = 100 * comp["variance"] / s_tot
    comp["std_dev"] = np.sqrt(comp["variance"])
    comp["study_var"] = study_factor * comp["std_dev"]
    comp["pct_study_var"] = 100 * comp["std_dev"] / np.sqrt(s_tot)
    ndc = float(1.41 * np.sqrt(s_p) / np.sqrt(s_grr)) if s_grr > 0 else float("inf")
    return GaugeRRResult(table.set_index("source"), comp, ndc, pooled)


@dataclass(frozen=True)
class CapabilityResult:
    """Process capability indices.

    ``cp``/``cpk`` use the within-subgroup sigma, ``pp``/``ppk`` the overall sigma.
    ``ppm_expected`` is the expected parts per million outside the specification
    under a normal model with the overall sigma. Indices that need a missing
    specification limit are NaN.
    """

    n: int
    mean: float
    sigma_within: float
    sigma_overall: float
    cp: float
    cpk: float
    pp: float
    ppk: float
    cpm: float
    ppm_expected: float

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.capability_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def capability(
    x: ArrayLike,
    lsl: float | None = None,
    usl: float | None = None,
    target: float | None = None,
    subgroup_size: int = 1,
) -> CapabilityResult:
    """Process capability from data in time order.

    With ``subgroup_size=1`` the within sigma is the average moving range divided
    by 1.128. With larger subgroups (consecutive blocks of that size) it is the
    pooled standard deviation of the subgroups. ``target`` defaults to the middle
    of the specification limits when both are given.
    """
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError(
            "x must be a finite one-dimensional array with at least 3 values"
        )
    if lsl is None and usl is None:
        raise ValueError("at least one specification limit is required")
    if lsl is not None and usl is not None and not lsl < usl:
        raise ValueError("lsl must be less than usl")
    if not isinstance(subgroup_size, (int, np.integer)) or subgroup_size < 1:
        raise ValueError("subgroup_size must be a positive integer")
    mean = float(a.mean())
    s_all = float(a.std(ddof=1))
    if subgroup_size == 1:
        s_within = float(np.mean(np.abs(np.diff(a))) / _D2_INDIVIDUALS)
    else:
        m = len(a) // subgroup_size
        if m < 2:
            raise ValueError("need at least 2 complete subgroups")
        groups = a[: m * subgroup_size].reshape(m, subgroup_size)
        s_within = float(np.sqrt(groups.var(axis=1, ddof=1).mean()))
    if s_within <= 0 or s_all <= 0:
        raise ValueError("the data have no variation")
    nan = float("nan")

    def indices(sigma):
        cpu = (usl - mean) / (3 * sigma) if usl is not None else nan
        cpl = (mean - lsl) / (3 * sigma) if lsl is not None else nan
        c = (usl - lsl) / (6 * sigma) if lsl is not None and usl is not None else nan
        ck = float(np.nanmin([cpu, cpl]))
        return c, ck

    cp, cpk = indices(s_within)
    pp, ppk = indices(s_all)
    t = (
        target
        if target is not None
        else ((lsl + usl) / 2 if lsl is not None and usl is not None else None)
    )
    cpm: float = nan
    if t is not None and lsl is not None and usl is not None:
        cpm = float((usl - lsl) / (6 * np.sqrt(s_all**2 + (mean - t) ** 2)))
    ppm = 0.0
    if lsl is not None:
        ppm += stats.norm.cdf((lsl - mean) / s_all)
    if usl is not None:
        ppm += stats.norm.sf((usl - mean) / s_all)
    return CapabilityResult(
        len(a), mean, s_within, s_all, cp, cpk, pp, ppk, float(cpm), float(ppm * 1e6)
    )
