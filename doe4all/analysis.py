"""Analysis of designed experiments."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats

from doe4all import _linmodel
from doe4all._formula import ModelSpec, build_model_matrix
from doe4all._validate import (
    check_dataframe,
    check_int,
    check_open_unit,
    require_columns,
)

# --------------------------------------------------------------------------
# ANOVA
# --------------------------------------------------------------------------


def anova_oneway(data: pd.DataFrame, response: str, factor: str) -> pd.DataFrame:
    """One-way ANOVA table (SS, df, MS, F, p-value)."""
    check_dataframe("data", data)
    require_columns(data, (response, factor))
    df = data[[response, factor]].dropna()
    groups = [g[response].to_numpy(float) for _, g in df.groupby(factor, observed=True)]
    if len(groups) < 2:
        raise ValueError(f"factor {factor!r} needs at least 2 levels")
    n = sum(len(g) for g in groups)
    if n <= len(groups):
        raise ValueError("not enough observations for residual degrees of freedom")
    # Remove the common offset before summation, even for a constant like 0.1.
    groups = [g - groups[0][0] for g in groups]
    grand = sum(g.sum() for g in groups) / n
    ss_b = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_w = sum(((g - g.mean()) ** 2).sum() for g in groups)
    df_b, df_w = len(groups) - 1, n - len(groups)
    ms_w = ss_w / df_w
    ms_b, f, p = _f_test(ss_b, df_b, ms_w, df_w)
    return pd.DataFrame(
        {
            "sum_sq": [ss_b, ss_w],
            "df": [df_b, df_w],
            "mean_sq": [ms_b, ms_w],
            "F": [f, np.nan],
            "p_value": [p, np.nan],
        },
        index=[factor, "Residual"],
    )


def _f_test(ss, df, ms_den, df_den):
    ms = ss / df
    if df_den <= 0 or not np.isfinite(ms_den) or not np.isfinite(ms):
        return ms, np.nan, np.nan
    if ms == ms_den == 0:
        warnings.warn(
            "F test undefined (0/0): no variation in the contrast or its error.",
            stacklevel=3,
        )
        return ms, np.nan, np.nan
    f = ms / ms_den if ms_den > 0 else np.inf
    return ms, f, float(stats.f.sf(f, df, df_den))


def _anova_marginal(df, y, terms, block, cat, typ) -> pd.DataFrame:
    """ANOVA table with Type II or Type III sums of squares."""
    n = len(y)
    base = [np.ones((n, 1))]
    if block:
        base.append(
            build_model_matrix(df, f"{block} - 1", categorical=cat, coding="sum")[
                0
            ].to_numpy(float)
        )
    mats = {
        t: build_model_matrix(df, ":".join(t) + " - 1", categorical=cat, coding="sum")[
            0
        ].to_numpy(float)
        for t in terms
    }

    def rss_of(ts):
        return _linmodel.rss(np.hstack(base + [mats[t] for t in ts]), y)

    rss_full, rank_full = rss_of(terms)
    df_res = n - rank_full
    if df_res <= 0:
        raise ValueError(
            "no residual degrees of freedom; reduce max_order or replicate runs"
        )
    ms_res = rss_full / df_res
    rows, index = [], []
    for t in terms:
        if typ == 3:
            m0 = [u for u in terms if u != t]
        else:
            m0 = [u for u in terms if not set(t) <= set(u)]
        rss0, r0 = rss_of(m0)
        rss1, r1 = rss_of(m0 + [t])
        d = r1 - r0
        if d <= 0:
            continue
        ss = max(rss0 - rss1, 0.0)
        ms, f, p = _f_test(ss, d, ms_res, df_res)
        rows.append([ss, d, ms, f, p])
        index.append(":".join(t))
    rows.append([rss_full, df_res, ms_res, np.nan, np.nan])
    index.append("Residual")
    total = float(((y - y.mean()) ** 2).sum())
    rows.append([total, n - 1, np.nan, np.nan, np.nan])
    index.append("Total")
    return pd.DataFrame(
        rows, index=index, columns=["sum_sq", "df", "mean_sq", "F", "p_value"]
    )


def effect_sizes(table: pd.DataFrame) -> pd.DataFrame:
    """Add eta squared, partial eta squared and omega squared to an ANOVA table.

    ``table`` is the output of :func:`anova` or :func:`anova_oneway` (it must
    contain a ``Residual`` row; a ``Total`` row is used when present). Rows for
    ``Residual``, ``Total`` and ``Whole-plot error`` are not scored. Partial eta
    squared and omega squared use each term's own error stratum and are
    undefined if that stratum has no degrees of freedom.
    """
    check_dataframe("table", table)
    for col in ("sum_sq", "df", "mean_sq"):
        if col not in table.columns:
            raise KeyError(col)
    if "Residual" not in table.index:
        raise KeyError("Residual")
    skip = {"Residual", "Total", "Whole-plot error"}
    if "Whole-plot error" in table.index and "error_term" not in table:
        raise ValueError("missing error_term for split plots; rerun anova")
    if "Total" in table.index:
        ss_tot = float(table.loc["Total", "sum_sq"])
    else:
        ss_tot = float(table["sum_sq"].sum())
    out = table.loc[[i for i in table.index if i not in skip]].copy()
    ss, dfs = out["sum_sq"], out["df"]
    errors = out.get("error_term", pd.Series("Residual", index=out.index))
    error_rows = table.loc[errors].set_axis(out.index)
    valid = error_rows["df"] > 0
    ss_res = error_rows["sum_sq"].where(valid)
    ms_res = error_rows["mean_sq"].where(valid)
    out["eta_sq"] = ss / ss_tot
    out["partial_eta_sq"] = ss / (ss + ss_res)
    out["omega_sq"] = ((ss - dfs * ms_res) / (ss_tot + ms_res)).clip(lower=0.0)
    return out[["eta_sq", "partial_eta_sq", "omega_sq"]]


def anova(
    data: pd.DataFrame,
    response: str,
    factors: Sequence[str],
    block: str | None = None,
    max_order: int = 2,
    whole_plot: str | None = None,
    typ: int = 1,
) -> pd.DataFrame:
    """Multi-factor ANOVA with Type I, II or III sums of squares.

    Factors are treated as categorical. ``block`` adds a blocking term that is
    always adjusted for. ``typ=1`` (default) uses sequential sums of squares in
    the order main effects, then interactions. ``typ=2`` adjusts each term for
    all terms that do not contain it. ``typ=3`` adjusts each term for all other
    terms (sum-to-zero coding). For balanced data the three types agree. For
    types 2 and 3 the term sums of squares need not add up to the total.

    With ``whole_plot`` (an identifier column), factors that are constant within
    each whole plot are tested against the whole-plot error term and the
    remaining terms against the residual (type 1 only). The ``error_term``
    column identifies each denominator. With no whole-plot error degrees
    of freedom, whole-plot F statistics and p-values are missing.
    """
    check_dataframe("data", data)
    check_int("max_order", max_order, 1)
    if typ not in (1, 2, 3):
        raise ValueError(f"typ must be 1, 2 or 3, got {typ!r}")
    if typ != 1 and whole_plot:
        raise ValueError("whole_plot is only supported with typ=1")
    factors = list(factors)
    extra = [c for c in (block, whole_plot) if c]
    require_columns(data, [response, *factors, *extra])
    df = data[[response, *factors, *extra]].dropna().reset_index(drop=True)
    for f in factors:
        if df[f].nunique() < 2:
            raise ValueError(f"factor {f!r} needs at least 2 levels")
    y = df[response].to_numpy(float)
    y = y - y[:1]
    n = len(y)
    cat = set(factors) | set(extra)

    terms: list[tuple[str, ...]] = []
    for r in range(1, min(max_order, len(factors)) + 1):
        terms.extend(itertools.combinations(factors, r))

    if typ != 1:
        return _anova_marginal(df, y, terms, block, cat, typ)

    wp_factors: set[str] = set()
    if whole_plot:
        wp_factors = {
            f
            for f in factors + ([block] if block else [])
            if (df.groupby(whole_plot, observed=True)[f].nunique() == 1).all()
        }

    def is_wp(t):
        return all(v in wp_factors for v in t)

    ordered: list[tuple[str, tuple[str, ...]]] = []
    if block:
        ordered.append(("wp_term" if block in wp_factors else "term", (block,)))
    ordered += [("wp_term", t) for t in terms if is_wp(t)]
    if whole_plot:
        ordered.append(("wp_error", (whole_plot,)))
    ordered += [("term", t) for t in terms if not is_wp(t)]

    X = np.ones((n, 1))
    prev_rss, prev_rank = _linmodel.rss(X, y)
    rows: list[list] = []
    for kind, t in ordered:
        Xt, _ = build_model_matrix(df, ":".join(t), categorical=cat)
        cand = np.hstack([X, Xt.to_numpy(float)])
        cur_rss, cur_rank = _linmodel.rss(cand, y)
        d = cur_rank - prev_rank
        if d > 0 or kind == "wp_error":
            name = "Whole-plot error" if kind == "wp_error" else ":".join(t)
            rows.append([kind, name, max(prev_rss - cur_rss, 0.0) if d else 0.0, d])
            if d > 0:
                X, prev_rss, prev_rank = cand, cur_rss, cur_rank
    df_res = n - prev_rank
    if df_res <= 0:
        raise ValueError(
            "no residual degrees of freedom; reduce max_order or replicate runs"
        )
    ms_res = prev_rss / df_res
    wp_row = next((r for r in rows if r[0] == "wp_error"), None)
    df_wp = wp_row[3] if wp_row else 0
    ms_wp = wp_row[2] / df_wp if wp_row and df_wp > 0 else np.nan

    out_rows: list[list] = []
    index: list[str] = []
    errors: dict[str, str] = {}
    for kind, name, ss, d in rows:
        if kind == "wp_error":
            out_rows.append([ss, d, ms_wp, np.nan, np.nan])
        else:
            if kind == "wp_term":
                errors[name] = "Whole-plot error"
                ms, f, p = _f_test(ss, d, ms_wp, df_wp)
            else:
                errors[name] = "Residual"
                ms, f, p = _f_test(ss, d, ms_res, df_res)
            out_rows.append([ss, d, ms, f, p])
        index.append(name)
    out_rows.append([prev_rss, df_res, ms_res, np.nan, np.nan])
    index.append("Residual")
    total = float(((y - y.mean()) ** 2).sum())
    out_rows.append([total, n - 1, np.nan, np.nan, np.nan])
    index.append("Total")
    table = pd.DataFrame(
        out_rows, index=index, columns=["sum_sq", "df", "mean_sq", "F", "p_value"]
    )
    if whole_plot:
        table["error_term"] = [errors.get(name, "") for name in index]
    return table


# --------------------------------------------------------------------------
# Effects and post-hoc comparisons
# --------------------------------------------------------------------------


def factorial_effects(
    design: pd.DataFrame, y: Sequence[float], max_order: int = 2
) -> pd.DataFrame:
    """Effect estimates for a two-level design coded -1/+1.

    Returns main effects and interactions up to ``max_order``, sorted by
    absolute size (useful for normal/half-normal plots). Each row represents
    one contrast. For example, ``A:B = C:D`` means these two columns coincide.
    Repeating the runs with only D reversed separates this pair.

    Balanced orthogonal designs use signed sums. Otherwise effects are twice
    the coefficients of a joint least-squares fit with an intercept. If the
    selected contrasts cannot be estimated jointly, reduce ``max_order`` or
    add independent runs.
    """
    check_dataframe("design", design)
    check_int("max_order", max_order, 1)
    yv = np.asarray(y, dtype=float)
    if yv.ndim != 1 or len(yv) != len(design):
        raise ValueError("y and design must have the same length")
    if design.empty or not design.columns.is_unique:
        raise ValueError("design must contain runs and uniquely named factors")
    if not np.isfinite(yv).all():
        raise ValueError("y must be finite")
    if not np.isin(design.to_numpy(), [-1, 1]).all():
        raise ValueError("design must be coded with -1/+1")
    labels: list[str] = []
    contrasts: list[np.ndarray] = []
    seen: dict[bytes, int] = {}
    for order in range(1, min(max_order, len(design.columns)) + 1):
        for cols in itertools.combinations(design.columns, order):
            name = ":".join(cols)
            contrast = np.prod([design[c].to_numpy(float) for c in cols], axis=0)
            # Normalize by the first sign so opposite columns share a key.
            same = contrast == contrast[0]
            if same.all():
                raise ValueError(f"{name} is not estimable: aliased with the intercept")
            key = same.tobytes()
            if key in seen:
                i = seen[key]
                sign = "" if contrasts[i][0] == contrast[0] else "-"
                labels[i] += f" = {sign}{name}"
            else:
                seen[key] = len(labels)
                labels.append(name)
                contrasts.append(contrast)

    n = len(yv)
    yv = yv - yv[0]
    X = np.column_stack([np.ones(n), *contrasts])
    # Orthogonality to the intercept is the balance check.
    if X.shape[1] <= n and np.array_equal(X.T @ X, n * np.eye(X.shape[1])):
        effects = 2.0 * (X[:, 1:].T @ yv) / n
    else:
        coef, _, rank, _ = np.linalg.lstsq(X, yv, rcond=None)
        if rank < X.shape[1]:
            raise ValueError(
                "factorial effects are not estimable together; reduce max_order or add runs"
            )
        effects = 2.0 * coef[1:]
    out = pd.DataFrame({"effect": effects}, index=labels)
    return out.reindex(
        out["effect"].abs().sort_values(ascending=False, kind="stable").index
    )


@dataclass(frozen=True)
class LenthResult:
    pse: float
    margin_of_error: float
    simultaneous_margin: float
    active: list[str]

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.lenth_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def lenth(effects: pd.Series, alpha: float = 0.05) -> LenthResult:
    """Screen independent effects on a common scale, assuming most are inactive.

    If the pseudo standard error is zero, no threshold is available. Both
    margins are NaN and no effects are flagged.
    """
    check_open_unit("alpha", alpha)
    eff = pd.Series(effects, dtype=float)
    m = len(eff)
    if m < 3:
        raise ValueError("at least 3 effects are required")
    if not np.isfinite(eff).all():
        raise ValueError("effects must be finite")
    a = eff.abs()
    s0 = 1.5 * float(np.median(a))
    trimmed = a[a < 2.5 * s0]
    pse = 1.5 * float(np.median(trimmed)) if len(trimmed) else 0.0
    if pse == 0.0:
        warnings.warn(
            "Lenth's pseudo standard error is zero. Screening is unavailable.",
            stacklevel=2,
        )
        return LenthResult(pse, np.nan, np.nan, [])
    d = m / 3.0
    me = float(stats.t.ppf(1 - alpha / 2, d)) * pse
    gamma = (1 + (1 - alpha) ** (1.0 / m)) / 2
    sme = float(stats.t.ppf(gamma, d)) * pse
    active = [k for k, v in a.items() if v > me]
    return LenthResult(pse, me, sme, active)


def _groups(data, response, factor):
    require_columns(data, (response, factor))
    df = data[[response, factor]].dropna()
    names, arrays = [], []
    for k, g in df.groupby(factor):
        names.append(k)
        arrays.append(g[response].to_numpy(float))
    if len(arrays) < 2:
        raise ValueError(f"factor {factor!r} needs at least 2 levels")
    return names, arrays


def tukey(
    data: pd.DataFrame, response: str, factor: str, alpha: float = 0.05
) -> pd.DataFrame:
    """Tukey HSD pairwise comparisons: diff, confidence interval, adjusted p."""
    check_open_unit("alpha", alpha)
    names, arrays = _groups(data, response, factor)
    res = stats.tukey_hsd(*arrays)
    ci = res.confidence_interval(confidence_level=1 - alpha)
    rows = []
    for i, j in itertools.combinations(range(len(names)), 2):
        rows.append(
            (
                names[i],
                names[j],
                res.statistic[i, j],
                ci.low[i, j],
                ci.high[i, j],
                res.pvalue[i, j],
            )
        )
    return pd.DataFrame(
        rows, columns=["group1", "group2", "diff", "lower", "upper", "p_value"]
    )


def dunnett(
    data: pd.DataFrame, response: str, factor: str, control: object, alpha: float = 0.05
) -> pd.DataFrame:
    """Dunnett comparisons of every level against ``control``."""
    check_open_unit("alpha", alpha)
    names, arrays = _groups(data, response, factor)
    if control not in names:
        raise ValueError(f"control level {control!r} not found in factor {factor!r}")
    ci_idx = names.index(control)
    others = [i for i in range(len(names)) if i != ci_idx]
    res = stats.dunnett(
        *[arrays[i] for i in others],
        control=arrays[ci_idx],
        rng=np.random.default_rng(0),
    )
    ci = res.confidence_interval(confidence_level=1 - alpha)
    return pd.DataFrame(
        {
            "group": [names[i] for i in others],
            "control": control,
            "diff": [arrays[i].mean() - arrays[ci_idx].mean() for i in others],
            "lower": ci.low,
            "upper": ci.high,
            "p_value": res.pvalue,
        }
    )


# --------------------------------------------------------------------------
# Model fitting and diagnostics
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FitResult:
    formula: str
    coefficients: pd.DataFrame
    r_squared: float
    adj_r_squared: float
    residuals: np.ndarray
    fitted: np.ndarray
    model_matrix: pd.DataFrame
    df_resid: int
    sigma2: float
    data: pd.DataFrame
    response: str
    leverage: np.ndarray
    model_spec: ModelSpec | None = None
    row_index: pd.Index | None = None

    def _prediction_matrix(self, newdata: pd.DataFrame) -> np.ndarray:
        # Results saved before 0.2.1 retain the original data.
        spec = self.model_spec or ModelSpec.from_data(self.data, self.formula)
        return spec.matrix(newdata)[0].to_numpy(float)

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.fit_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def fit(data: pd.DataFrame, response: str, formula: str) -> FitResult:
    """Fit a linear model ``response ~ formula`` by least squares.

    Categorical predictors use the first observed level in string-sorted
    order as the reference. Missing levels are rejected.
    """
    check_dataframe("data", data)
    require_columns(data, [response])
    spec = ModelSpec.from_data(data, formula)
    X, _ = spec.matrix(data)
    y = data[response].to_numpy(float)
    res = _linmodel.ols(X.to_numpy(float), y, list(X.columns))
    intercept = spec.intercept
    sse = float(res.resid @ res.resid)
    sst = float(((y - y.mean()) ** 2).sum()) if intercept else float(y @ y)
    r2 = 1.0 - sse / sst if sst > 0 else 1.0
    n, p = X.shape
    adj = (
        1.0 - (1.0 - r2) * ((n - 1) if intercept else n) / res.df_resid
        if res.df_resid > 0
        else np.nan
    )
    t = res.coef / res.std_err if res.df_resid > 0 else np.full(p, np.nan)
    pv = (
        2 * stats.t.sf(np.abs(t), res.df_resid)
        if res.df_resid > 0
        else np.full(p, np.nan)
    )
    coefs = pd.DataFrame(
        {"estimate": res.coef, "std_error": res.std_err, "t": t, "p_value": pv},
        index=X.columns,
    )
    return FitResult(
        formula, coefs, float(r2), float(adj), res.resid, res.fitted, X,
        res.df_resid, res.sigma2, data.reset_index(drop=True), response, res.leverage,
        model_spec=spec, row_index=data.index.copy(),
    )  # fmt: skip


def predict(fit_result: FitResult, newdata: pd.DataFrame) -> np.ndarray:
    """Predict with the fitted contrasts. Unknown factor levels raise ValueError."""
    X = fit_result._prediction_matrix(newdata)
    return X @ fit_result.coefficients["estimate"].to_numpy()


def conf_int(fit_result: FitResult, level: float = 0.95) -> pd.DataFrame:
    """Confidence intervals for the model coefficients (t distribution)."""
    check_open_unit("level", level)
    if fit_result.df_resid <= 0:
        raise ValueError("no residual degrees of freedom for confidence intervals")
    tcrit = float(stats.t.ppf(1 - (1 - level) / 2, fit_result.df_resid))
    est = fit_result.coefficients["estimate"]
    se = fit_result.coefficients["std_error"]
    return pd.DataFrame({"lower": est - tcrit * se, "upper": est + tcrit * se})


def predict_interval(
    fit_result: FitResult,
    newdata: pd.DataFrame,
    level: float = 0.95,
    kind: str = "prediction",
) -> pd.DataFrame:
    """Predictions with ``"confidence"`` (mean response) or ``"prediction"`` intervals."""
    check_open_unit("level", level)
    if kind not in ("confidence", "prediction"):
        raise ValueError("kind must be 'confidence' or 'prediction'")
    if fit_result.df_resid <= 0:
        raise ValueError("no residual degrees of freedom for intervals")
    Xn = fit_result._prediction_matrix(newdata)
    Xf = fit_result.model_matrix.to_numpy(float)
    xtx_inv = np.linalg.inv(Xf.T @ Xf)
    var_mean = fit_result.sigma2 * np.einsum("ij,jk,ik->i", Xn, xtx_inv, Xn)
    var = var_mean + (fit_result.sigma2 if kind == "prediction" else 0.0)
    tcrit = float(stats.t.ppf(1 - (1 - level) / 2, fit_result.df_resid))
    mean = Xn @ fit_result.coefficients["estimate"].to_numpy()
    half = tcrit * np.sqrt(var)
    return pd.DataFrame({"fit": mean, "lower": mean - half, "upper": mean + half})


def diagnostics(fit_result: FitResult) -> pd.DataFrame:
    """Residuals, standardized residuals, leverage and Cook's distance."""
    r, h = fit_result.residuals, fit_result.leverage
    p = fit_result.coefficients.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        std = r / np.sqrt(fit_result.sigma2 * (1.0 - h))
        cook = std**2 * h / (p * (1.0 - h))
    return pd.DataFrame(
        {
            "residual": r,
            "standardized_residual": std,
            "leverage": h,
            "cooks_distance": cook,
        }
    )


def check_assumptions(
    fit_result: FitResult, groups: Sequence | None = None
) -> pd.DataFrame:
    """Shapiro-Wilk test of residual normality and Levene test across ``groups``."""
    rows = []
    if len(fit_result.residuals) >= 3:
        s = stats.shapiro(fit_result.residuals)
        rows.append(("shapiro_wilk", float(s.statistic), float(s.pvalue)))
    if groups is not None:
        g = pd.Series(list(groups))
        if len(g) != len(fit_result.residuals):
            raise ValueError("groups must have the same length as the residuals")
        arrays = [fit_result.residuals[(g == k).to_numpy()] for k in g.unique()]
        lv = stats.levene(*arrays)
        rows.append(("levene", float(lv.statistic), float(lv.pvalue)))
    return pd.DataFrame(rows, columns=["test", "statistic", "p_value"]).set_index(
        "test"
    )


def curvature_test(
    data: pd.DataFrame, response: str, factors: Sequence[str]
) -> pd.DataFrame:
    """Curvature test comparing factorial points with center points (coded 0)."""
    check_dataframe("data", data)
    require_columns(data, [response, *factors])
    X = data[list(factors)].to_numpy(float)
    y = data[response].to_numpy(float)
    center = np.all(X == 0, axis=1)
    cube = np.all(np.abs(X) == 1, axis=1)
    nc, nf = int(center.sum()), int(cube.sum())
    if nc < 2:
        raise ValueError("at least 2 center points are required")
    if nf < 1:
        raise ValueError("no factorial points found")
    y = y - y[center][0]
    ss_pe = float(((y[center] - y[center].mean()) ** 2).sum())
    ms_pe = ss_pe / (nc - 1)
    ss_curv = nf * nc * (y[cube].mean() - y[center].mean()) ** 2 / (nf + nc)
    _, f, p = _f_test(ss_curv, 1, ms_pe, nc - 1)
    return pd.DataFrame(
        {"sum_sq": [ss_curv], "df": [1], "F": [f], "p_value": [p]}, index=["Curvature"]
    )


def lack_of_fit(fit_result: FitResult) -> pd.DataFrame:
    """Lack-of-fit F test using replicated runs (identical model-matrix rows)."""
    X = fit_result.model_matrix.round(10)
    key = X.apply(tuple, axis=1)
    y = pd.Series(fit_result.data[fit_result.response].to_numpy(float))
    grp = y.groupby(key.to_numpy())
    n, n_groups = len(y), grp.ngroups
    df_pe = n - n_groups
    if df_pe <= 0:
        raise ValueError("lack of fit requires replicated runs")
    ss_pe = float(grp.var(ddof=0).dot(grp.size()))
    sse = float(fit_result.residuals @ fit_result.residuals)
    # A perfect least-squares fit can leave machine-size residuals. With
    # exactly zero pure error these must not turn 0/0 into an infinite F.
    if ss_pe == 0 and sse <= (max(X.shape) * np.finfo(float).eps) ** 2 * (y @ y):
        sse = 0.0
    ss_lof = max(sse - ss_pe, 0.0)
    df_lof = fit_result.df_resid - df_pe
    ms_pe = ss_pe / df_pe
    if df_lof > 0:
        ms_lof, f, p = _f_test(ss_lof, df_lof, ms_pe, df_pe)
    else:
        ms_lof = f = p = np.nan
    return pd.DataFrame(
        {
            "sum_sq": [ss_lof, ss_pe, sse],
            "df": [df_lof, df_pe, fit_result.df_resid],
            "mean_sq": [ms_lof, ms_pe, sse / fit_result.df_resid],
            "F": [f, np.nan, np.nan],
            "p_value": [p, np.nan, np.nan],
        },
        index=["Lack of fit", "Pure error", "Residual"],
    )


# --------------------------------------------------------------------------
# Response surface analysis
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RSMResult:
    fit: FitResult
    stationary_point: pd.Series
    predicted_response: float
    nature: Literal["maximum", "minimum", "saddle"]
    eigenvalues: np.ndarray

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.rsm_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def rsm_formula(factors: Sequence[str]) -> str:
    f = list(factors)
    terms = list(f)
    terms += [f"{a}:{b}" for a, b in itertools.combinations(f, 2)]
    terms += [f"I({a}**2)" for a in f]
    return " + ".join(terms)


def rsm_fit(data: pd.DataFrame, response: str, factors: Sequence[str]) -> RSMResult:
    """Fit a second-order model and characterize its stationary point."""
    factors = list(factors)
    if len(factors) < 1:
        raise ValueError("factors must not be empty")
    fr = fit(data, response, rsm_formula(factors))
    est = fr.coefficients["estimate"]
    k = len(factors)
    b = np.array([est[f] for f in factors])
    B = np.zeros((k, k))
    for i, a in enumerate(factors):
        B[i, i] = est[f"I({a}**2)"]
    for i, j in itertools.combinations(range(k), 2):
        B[i, j] = B[j, i] = est[f"{factors[i]}:{factors[j]}"] / 2.0
    try:
        xs = -0.5 * np.linalg.solve(B, b)
    except np.linalg.LinAlgError as e:
        raise ValueError(
            "quadratic coefficient matrix is singular; no stationary point"
        ) from e
    eig = np.linalg.eigvalsh(B)
    tol = 1e-12 * max(1.0, np.abs(eig).max())
    nature = (
        "maximum"
        if (eig < -tol).all()
        else "minimum" if (eig > tol).all() else "saddle"
    )
    y0 = est["Intercept"] + 0.5 * float(b @ xs)
    return RSMResult(fr, pd.Series(xs, index=factors), float(y0), nature, eig)  # type: ignore[arg-type]


def steepest_path(
    fit_result: FitResult, steps: int, step_size: float = 1.0, ascent: bool = True
) -> pd.DataFrame:
    """Points along the path of steepest ascent (or descent) from the origin.

    Uses the linear coefficients of the fitted model as the gradient at the
    center of the design.
    """
    check_int("steps", steps, 1)
    est = fit_result.coefficients["estimate"]
    factors = [c for c in est.index if c != "Intercept" and c.isidentifier()]
    g = np.array([est[f] for f in factors], dtype=float)
    norm = np.linalg.norm(g)
    if norm == 0:
        raise ValueError("gradient is zero; no direction of improvement")
    direction = (g / norm) * (1 if ascent else -1)
    pts = np.outer(np.arange(steps + 1) * step_size, direction)
    path = pd.DataFrame(pts, columns=factors)
    path.insert(0, "step", np.arange(steps + 1))
    path["predicted"] = predict(fit_result, path[factors])
    return path


@dataclass(frozen=True)
class Target:
    kind: Literal["max", "min", "target"]
    low: float
    high: float
    target: float | None = None
    weight: float = 1.0


def _individual_desirability(y: np.ndarray, t: Target) -> np.ndarray:
    w = t.weight
    if t.kind == "max":
        d = np.clip((y - t.low) / (t.high - t.low), 0, 1)
    elif t.kind == "min":
        d = np.clip((t.high - y) / (t.high - t.low), 0, 1)
    elif t.kind == "target":
        if t.target is None or not t.low < t.target < t.high:
            raise ValueError("target must satisfy low < target < high")
        left = np.clip((y - t.low) / (t.target - t.low), 0, 1)
        right = np.clip((t.high - y) / (t.high - t.target), 0, 1)
        d = np.where(y <= t.target, left, right)
    else:
        raise ValueError(f"unknown target kind {t.kind!r}")
    return d**w


def desirability(
    fits: Mapping[str, FitResult],
    targets: Mapping[str, Target],
    bounds: Mapping[str, tuple[float, float]],
    seed: int | None = 0,
    grid: int = 9,
) -> pd.DataFrame:
    """Maximize overall (geometric mean) desirability within factor ``bounds``."""
    if set(fits) != set(targets):
        raise ValueError("fits and targets must have the same response names")
    names = list(bounds)
    lo = np.array([bounds[n][0] for n in names], float)
    hi = np.array([bounds[n][1] for n in names], float)
    if not (lo < hi).all():
        raise ValueError("each bound must have low < high")

    def evaluate(X: np.ndarray):
        df = pd.DataFrame(X, columns=names)
        ds = {
            r: _individual_desirability(predict(f, df), targets[r])
            for r, f in fits.items()
        }
        D = np.prod(list(ds.values()), axis=0) ** (1.0 / len(ds))
        return D, ds, {r: predict(f, df) for r, f in fits.items()}

    axes = [np.linspace(l, h, grid) for l, h in zip(lo, hi)]
    G = np.array(list(itertools.product(*axes)))
    D, _, _ = evaluate(G)
    order = np.argsort(-D)[:5]
    rng = np.random.default_rng(seed)
    starts = list(G[order]) + [rng.uniform(lo, hi) for _ in range(5)]
    best_x, best_d = G[order[0]], float(D[order[0]])
    for s in starts:
        r = optimize.minimize(
            lambda x: -evaluate(x[None, :])[0][0],
            s,
            bounds=list(zip(lo, hi)),
            method="L-BFGS-B",
        )
        x = np.clip(r.x, lo, hi)
        d = float(evaluate(x[None, :])[0][0])
        if d > best_d:
            best_x, best_d = x, d
    Dv, ds, ys = evaluate(best_x[None, :])
    row = {n: best_x[i] for i, n in enumerate(names)}
    row.update({f"{r}_predicted": float(v[0]) for r, v in ys.items()})
    row.update({f"{r}_desirability": float(v[0]) for r, v in ds.items()})
    row["desirability"] = float(Dv[0])
    return pd.DataFrame([row])
