"""Scheffe models for mixture experiments (no intercept, proportions sum to 1)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats

from doe4all import _linmodel
from doe4all._validate import check_dataframe, require_columns

MODELS = ("linear", "quadratic", "special_cubic", "cubic")
_TOL = 1e-6


def _check_mixture(df: pd.DataFrame, components: Sequence[str]) -> np.ndarray:
    x = df[list(components)].to_numpy(float)
    if (x < -_TOL).any():
        raise ValueError("mixture proportions must be non-negative")
    if not np.allclose(x.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("mixture proportions must sum to 1 in every row")
    return x


def _product(indices: tuple[int, ...]) -> Callable[[np.ndarray], np.ndarray]:
    def f(x: np.ndarray) -> np.ndarray:
        return np.prod(x[:, list(indices)], axis=1)

    return f


def extreme_vertices(
    bounds: Mapping[str, tuple[float, float]],
    constraints: Sequence[tuple[Mapping[str, float], str, float]] = (),
) -> pd.DataFrame:
    """Enumerate vertices of a constrained mixture polytope.

    ``bounds`` gives lower and upper component proportions. Additional
    constraints are ``(coefficients, sense, rhs)`` with sense ``"<="``,
    ``">="`` or ``"="``. Every returned row sums to one.
    """
    names = list(bounds)
    if len(names) < 2:
        raise ValueError("at least two mixture components are required")
    lower, upper = [], []
    for name in names:
        lo, hi = bounds[name]
        if not np.isfinite(lo) or not np.isfinite(hi) or lo > hi:
            raise ValueError(f"invalid bounds for {name!r}")
        lower.append(float(lo))
        upper.append(float(hi))
    q = len(names)
    active: list[tuple[np.ndarray, float, str]] = []
    for i, name in enumerate(names):
        row = np.zeros(q)
        row[i] = 1
        active.extend(
            [(row, lower[i], f"{name}=lower"), (row, upper[i], f"{name}=upper")]
        )
    inequalities = []
    for coeffs, sense, rhs in constraints:
        if sense not in {"<=", ">=", "="}:
            raise ValueError("constraint sense must be <=, >= or =")
        row = np.array([float(coeffs.get(name, 0.0)) for name in names])
        if not np.isfinite(row).all() or not np.isfinite(rhs):
            raise ValueError("mixture constraints must be finite")
        inequalities.append((row, sense, float(rhs)))
        active.append((row, float(rhs), "constraint"))
    vertices = []
    for selected in itertools.combinations(active, q - 1):
        matrix = np.vstack([np.ones(q), *[row for row, _, _ in selected]])
        rhs_vector = np.array([1.0, *[value for _, value, _ in selected]])
        if np.linalg.matrix_rank(matrix) < q:
            continue
        point = np.linalg.solve(matrix, rhs_vector)
        if (point < np.asarray(lower) - _TOL).any() or (
            point > np.asarray(upper) + _TOL
        ).any():
            continue
        if any(
            (sense == "<=" and row @ point > value + _TOL)
            or (sense == ">=" and row @ point < value - _TOL)
            or (sense == "=" and abs(row @ point - value) > _TOL)
            for row, sense, value in inequalities
        ):
            continue
        vertices.append(point)
    if not vertices:
        raise ValueError("constraints define an empty or non-vertex mixture region")
    out = pd.DataFrame(np.unique(np.round(vertices, 12), axis=0), columns=names)
    return out.reset_index(drop=True)


def _gamma(i: int, j: int) -> Callable[[np.ndarray], np.ndarray]:
    def f(x: np.ndarray) -> np.ndarray:
        return x[:, i] * x[:, j] * (x[:, i] - x[:, j])

    return f


def _terms(components: Sequence[str], model: str):
    """Return (names, functions) of the Scheffe model terms for ``model``."""
    idx = range(len(components))
    names: list[str] = []
    funcs: list[Callable[[np.ndarray], np.ndarray]] = []
    for i in idx:
        names.append(components[i])
        funcs.append(_product((i,)))
    if model in ("quadratic", "special_cubic", "cubic"):
        for i, j in itertools.combinations(idx, 2):
            names.append(f"{components[i]}:{components[j]}")
            funcs.append(_product((i, j)))
    if model == "cubic":
        for i, j in itertools.combinations(idx, 2):
            names.append(
                f"{components[i]}:{components[j]}({components[i]}-{components[j]})"
            )
            funcs.append(_gamma(i, j))
    if model in ("special_cubic", "cubic"):
        for i, j, k in itertools.combinations(idx, 3):
            names.append(f"{components[i]}:{components[j]}:{components[k]}")
            funcs.append(_product((i, j, k)))
    return names, funcs


@dataclass(frozen=True, eq=False)
class MixtureFit:
    """Fitted Scheffe model.

    ``r_squared`` is computed on the centered total sum of squares, as is usual
    for Scheffe models, which have no explicit intercept.
    """

    model: str
    components: list[str]
    coefficients: pd.DataFrame
    r_squared: float
    adj_r_squared: float
    sigma2: float
    df_resid: int
    anova: pd.DataFrame
    fitted: np.ndarray
    residuals: np.ndarray
    response: str

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.mixture_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def mixture_fit(
    data: pd.DataFrame,
    response: str,
    components: Sequence[str],
    model: str = "quadratic",
) -> MixtureFit:
    """Fit a Scheffe ``"linear"``, ``"quadratic"``, ``"special_cubic"`` or ``"cubic"`` model."""
    check_dataframe("data", data)
    components = list(components)
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    if len(components) < 2:
        raise ValueError("at least 2 components are required")
    if model in ("special_cubic", "cubic") and len(components) < 3:
        raise ValueError(f"model {model!r} needs at least 3 components")
    require_columns(data, [response, *components])
    df = data[[response, *components]].dropna().reset_index(drop=True)
    x = _check_mixture(df, components)
    y = df[response].to_numpy(float)
    names, funcs = _terms(components, model)
    X = np.column_stack([f(x) for f in funcs])
    n, p = X.shape
    res = _linmodel.ols(X, y, names)
    t = res.coef / res.std_err if res.df_resid > 0 else np.full(p, np.nan)
    pv = (
        2 * stats.t.sf(np.abs(t), res.df_resid)
        if res.df_resid > 0
        else np.full(p, np.nan)
    )
    coefs = pd.DataFrame(
        {"estimate": res.coef, "std_error": res.std_err, "t": t, "p_value": pv},
        index=names,
    )
    sse = float(res.resid @ res.resid)
    sst = float(((y - y.mean()) ** 2).sum())
    ssr = sst - sse
    flat = sst <= 1e-12 * max(1.0, float(np.sum(y**2)))  # constant response
    r2 = 1.0 - sse / sst if not flat else 1.0
    adj = 1.0 - (1.0 - r2) * (n - 1) / res.df_resid if res.df_resid > 0 else np.nan
    df_reg = p - 1
    if res.df_resid > 0 and df_reg > 0:
        ms_r, ms_e = ssr / df_reg, sse / res.df_resid
        f = ms_r / ms_e if ms_e > 0 else np.inf
        pf = float(stats.f.sf(f, df_reg, res.df_resid))
    else:
        ms_r = ssr / df_reg if df_reg else np.nan
        ms_e = sse / res.df_resid if res.df_resid > 0 else np.nan
        f = pf = np.nan
    table = pd.DataFrame(
        {
            "sum_sq": [ssr, sse, sst],
            "df": [df_reg, res.df_resid, n - 1],
            "mean_sq": [ms_r, ms_e, np.nan],
            "F": [f, np.nan, np.nan],
            "p_value": [pf, np.nan, np.nan],
        },
        index=["Model", "Residual", "Total"],
    )
    return MixtureFit(
        model, components, coefs, float(r2), float(adj), res.sigma2, res.df_resid,
        table, res.fitted, res.resid, response,
    )  # fmt: skip


def predict_mixture(fit: MixtureFit, newdata: pd.DataFrame) -> np.ndarray:
    """Predict the response at new mixture compositions."""
    check_dataframe("newdata", newdata)
    require_columns(newdata, fit.components)
    x = _check_mixture(newdata, fit.components)
    _, funcs = _terms(fit.components, fit.model)
    X = np.column_stack([f(x) for f in funcs])
    return X @ fit.coefficients["estimate"].to_numpy()


def mixture_optimum(
    fit: MixtureFit,
    maximize: bool = True,
    lower: Mapping[str, float] | None = None,
    upper: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Best composition within optional component bounds.

    Returns one row with the proportions and the predicted response.
    """
    comps = fit.components
    lo = np.array([(lower or {}).get(c, 0.0) for c in comps], float)
    hi = np.array([(upper or {}).get(c, 1.0) for c in comps], float)
    if (lo > hi).any() or lo.sum() > 1 + 1e-9 or hi.sum() < 1 - 1e-9:
        raise ValueError("bounds are infeasible for a mixture that sums to 1")
    sign = -1.0 if maximize else 1.0

    _, funcs = _terms(comps, fit.model)
    beta = fit.coefficients["estimate"].to_numpy()

    def f(x: np.ndarray) -> float:
        # Evaluate the polynomial directly; SLSQP may probe points off the simplex.
        row = x[None, :]
        return sign * float(sum(b * g(row)[0] for b, g in zip(beta, funcs)))

    rng = np.random.default_rng(0)
    starts = [np.full(len(comps), 1.0 / len(comps))]
    starts += [rng.dirichlet(np.ones(len(comps))) for _ in range(10)]
    starts += [np.eye(len(comps))[i] for i in range(len(comps))]
    best, best_val = None, np.inf
    for s in starts:
        s = np.clip(s, lo, hi)
        s = s / s.sum() if s.sum() > 0 else np.full(len(comps), 1 / len(comps))
        r = optimize.minimize(
            f,
            s,
            method="SLSQP",
            bounds=list(zip(lo, hi)),
            constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1.0}],
        )
        if r.success and abs(r.x.sum() - 1) < 1e-6 and r.fun < best_val:
            best, best_val = np.clip(r.x, lo, hi), r.fun
    if best is None:
        raise ValueError("optimization failed to find a feasible composition")
    row = {c: float(v) for c, v in zip(comps, best)}
    row["predicted"] = float(sign * best_val)
    return pd.DataFrame([row])


def to_pseudo(design: pd.DataFrame, lower: Mapping[str, float]) -> pd.DataFrame:
    """Convert actual proportions to L-pseudo-components ``(x - L) / (1 - sum L)``."""
    check_dataframe("design", design)
    cols = list(design.columns)
    low = np.array([lower.get(c, 0.0) for c in cols], float)
    if (low < 0).any() or low.sum() >= 1:
        raise ValueError("lower bounds must be non-negative and sum to less than 1")
    return pd.DataFrame((design.to_numpy(float) - low) / (1 - low.sum()), columns=cols)


def from_pseudo(design: pd.DataFrame, lower: Mapping[str, float]) -> pd.DataFrame:
    """Convert L-pseudo-components back to actual proportions."""
    check_dataframe("design", design)
    cols = list(design.columns)
    low = np.array([lower.get(c, 0.0) for c in cols], float)
    if (low < 0).any() or low.sum() >= 1:
        raise ValueError("lower bounds must be non-negative and sum to less than 1")
    return pd.DataFrame(low + design.to_numpy(float) * (1 - low.sum()), columns=cols)
