"""Generalized linear models fitted by iteratively reweighted least squares.

Families: ``binomial`` (logit, probit, cloglog), ``poisson`` (log, identity, sqrt)
and ``gamma`` (inverse, log, identity).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import special, stats

from doe4all import _linmodel
from doe4all._formula import ModelSpec
from doe4all._validate import check_dataframe, check_int, require_columns

_EPS = np.finfo(float).eps


@dataclass(frozen=True)
class _Link:
    fun: Callable[[np.ndarray], np.ndarray]
    inv: Callable[[np.ndarray], np.ndarray]
    mu_eta: Callable[[np.ndarray], np.ndarray]


def _logit_inv(eta):
    return np.clip(special.expit(eta), _EPS, 1 - _EPS)


_LINKS = {
    "logit": _Link(
        lambda mu: np.log(mu / (1 - mu)),
        _logit_inv,
        lambda eta: np.maximum(_logit_inv(eta) * (1 - _logit_inv(eta)), _EPS),
    ),
    "probit": _Link(
        lambda mu: stats.norm.ppf(mu),
        lambda eta: np.clip(stats.norm.cdf(eta), _EPS, 1 - _EPS),
        lambda eta: np.maximum(stats.norm.pdf(eta), _EPS),
    ),
    "cloglog": _Link(
        lambda mu: np.log(-np.log1p(-mu)),
        lambda eta: np.clip(-np.expm1(-np.exp(eta)), _EPS, 1 - _EPS),
        lambda eta: np.maximum(np.exp(eta) * np.exp(-np.exp(eta)), _EPS),
    ),
    "log": _Link(
        np.log,
        lambda eta: np.maximum(np.exp(np.clip(eta, -700, 700)), _EPS),
        lambda eta: np.maximum(np.exp(np.clip(eta, -700, 700)), _EPS),
    ),
    "identity": _Link(lambda mu: mu, lambda eta: eta, lambda eta: np.ones_like(eta)),
    "sqrt": _Link(np.sqrt, lambda eta: eta**2, lambda eta: 2 * eta),
    "inverse": _Link(
        lambda mu: 1.0 / mu, lambda eta: 1.0 / eta, lambda eta: -1.0 / eta**2
    ),
}

_FAMILIES = {
    "binomial": ("logit", ("logit", "probit", "cloglog")),
    "poisson": ("log", ("log", "identity", "sqrt")),
    "gamma": ("inverse", ("inverse", "log", "identity")),
}


def _variance(family: str, mu: np.ndarray) -> np.ndarray:
    if family == "binomial":
        return mu * (1 - mu)
    if family == "poisson":
        return mu
    return mu**2


def _valid_mu(family: str, mu: np.ndarray) -> bool:
    if not np.isfinite(mu).all():
        return False
    if family == "binomial":
        return bool(((mu > 0) & (mu < 1)).all())
    return bool((mu > 0).all())


def _unit_deviance(family: str, y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    if family == "binomial":
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(y > 0, y * np.log(y / mu), 0.0)
            b = np.where(y < 1, (1 - y) * np.log((1 - y) / (1 - mu)), 0.0)
        return 2 * (a + b)
    if family == "poisson":
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(y > 0, y * np.log(y / mu), 0.0)
        return 2 * (t - (y - mu))
    return 2 * (-np.log(y / mu) + (y - mu) / mu)


def _loglik(family: str, y, mu, w, dev: float, n: int) -> float:
    if family == "binomial":
        m = w
        k = np.round(m * y)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = special.xlogy(k, mu) + special.xlogy(m - k, 1 - mu)
        return float(
            np.sum(
                special.gammaln(m + 1)
                - special.gammaln(k + 1)
                - special.gammaln(m - k + 1)
                + term
            )
        )
    if family == "poisson":
        return float(np.sum(w * (special.xlogy(y, mu) - mu - special.gammaln(y + 1))))
    disp = dev / n
    shape = 1.0 / disp
    return float(np.sum(w * stats.gamma.logpdf(y, a=shape, scale=mu * disp)))


@dataclass(frozen=True, eq=False)
class GLMResult:
    """Fitted generalized linear model."""

    formula: str
    family: str
    link: str
    coefficients: pd.DataFrame
    deviance: float
    null_deviance: float
    df_resid: int
    dispersion: float
    log_likelihood: float
    aic: float
    bic: float
    n_iter: int
    converged: bool
    fitted: np.ndarray
    linear_predictor: np.ndarray
    model_matrix: pd.DataFrame
    response: str
    y: np.ndarray
    weights: np.ndarray
    cov: np.ndarray
    dispersion_estimated: bool = False
    model_spec: ModelSpec | None = None

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.glm_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def _as_vector(name: str, value, data: pd.DataFrame | None, n: int, default: float):
    if value is None:
        return np.full(n, default)
    if isinstance(value, str):
        if data is None:
            raise ValueError(f"{name} given as a column name needs data")
        require_columns(data, [value])
        value = data[value]
    arr = np.asarray(value, dtype=float)
    if arr.shape != (n,):
        raise ValueError(f"{name} must have length {n}")
    return arr


def glm(
    data: pd.DataFrame,
    response: str,
    formula: str,
    family: str = "binomial",
    link: str | None = None,
    weights: str | ArrayLike | None = None,
    offset: str | ArrayLike | None = None,
    estimate_dispersion: bool | None = None,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> GLMResult:
    """Fit ``response ~ formula`` as a GLM.

    ``response`` is 0/1 (or a proportion with ``weights`` = number of trials) for
    ``binomial``, non-negative counts for ``poisson`` and positive values for
    ``gamma``. ``weights`` and ``offset`` may be column names or arrays.
    The dispersion is fixed at 1 for binomial and Poisson, and estimated from the
    Pearson statistic for gamma, unless ``estimate_dispersion`` says otherwise.
    """
    check_dataframe("data", data)
    check_int("max_iter", max_iter, 1)
    if family not in _FAMILIES:
        raise ValueError(f"family must be one of {tuple(_FAMILIES)}, got {family!r}")
    default_link, allowed = _FAMILIES[family]
    link = link or default_link
    if link not in allowed:
        raise ValueError(
            f"link {link!r} is not available for {family}; use one of {allowed}"
        )
    lk = _LINKS[link]
    require_columns(data, [response])
    spec = ModelSpec.from_data(data, formula)
    X_df, _ = spec.matrix(data)
    X = X_df.to_numpy(float)
    y = data[response].to_numpy(float)
    n, p = X.shape
    if np.isnan(y).any():
        raise ValueError("response contains missing values")
    w = _as_vector("weights", weights, data, n, 1.0)
    off = _as_vector("offset", offset, data, n, 0.0)
    if (w < 0).any():
        raise ValueError("weights must be non-negative")
    if family == "binomial" and ((y < 0) | (y > 1)).any():
        raise ValueError("binomial response must lie in [0, 1]")
    if family == "poisson" and (y < 0).any():
        raise ValueError("poisson response must be non-negative")
    if family == "gamma" and (y <= 0).any():
        raise ValueError("gamma response must be strictly positive")
    if n <= p:
        raise ValueError("not enough observations for the model")
    rank, dropped = _linmodel.rank_info(X)
    if rank < p:
        raise ValueError(
            f"model matrix is rank deficient; aliased terms: {[X_df.columns[i] for i in dropped]}"
        )

    if family == "binomial":
        mu = (w * y + 0.5) / (w + 1.0)
    elif family == "poisson":
        mu = y + 0.1
    else:
        mu = y.copy()

    def deviance(m):
        return float(np.sum(w * _unit_deviance(family, y, m)))

    eta = lk.fun(mu)
    dev = deviance(mu)
    beta = np.zeros(p)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        me = lk.mu_eta(eta)
        W = w * me**2 / _variance(family, mu)
        z = eta - off + (y - mu) / me
        sw = np.sqrt(W)
        beta_new = np.linalg.lstsq(X * sw[:, None], z * sw, rcond=None)[0]
        eta_new = X @ beta_new + off
        step = 1.0
        while True:
            eta_try = eta + step * (eta_new - eta)
            mu_try = lk.inv(eta_try)
            if _valid_mu(family, mu_try):
                dev_try = deviance(mu_try)
                if np.isfinite(dev_try) and (
                    it == 1 or dev_try <= dev + 1e-8 * (abs(dev) + 1)
                ):
                    break
            step /= 2
            if step < 1e-8:
                hint = (
                    "; the inverse link needs a positive linear predictor, "
                    "try link='log'"
                    if link == "inverse"
                    else ""
                )
                raise ValueError(
                    f"IRLS failed to improve the fit; check the data and link{hint}"
                )
        converged = step == 1.0 and abs(dev - dev_try) / (abs(dev_try) + 0.1) < tol
        beta, eta, mu, dev = beta_new, eta_try, mu_try, dev_try
        if converged:
            break
    eta_final = X @ beta + off
    mu_final = lk.inv(eta_final)
    if _valid_mu(family, mu_final):
        eta, mu, dev = eta_final, mu_final, deviance(mu_final)
    if not converged:
        warnings.warn(
            "GLM did not converge; results may be unreliable",
            RuntimeWarning,
            stacklevel=2,
        )

    me = lk.mu_eta(eta)
    var = _variance(family, mu)
    W = w * me**2 / var
    xtwx_inv = np.linalg.inv(X.T @ (X * W[:, None]))
    df_resid = n - p
    pearson = float(np.sum(w * (y - mu) ** 2 / var))
    estimate = (
        (family == "gamma") if estimate_dispersion is None else estimate_dispersion
    )
    dispersion = pearson / df_resid if estimate else 1.0
    cov = dispersion * xtwx_inv
    se = np.sqrt(np.diag(cov))
    stat = beta / se
    if estimate:
        pv = 2 * stats.t.sf(np.abs(stat), df_resid)
        stat_name = "t"
    else:
        pv = 2 * stats.norm.sf(np.abs(stat))
        stat_name = "z"
    coefs = pd.DataFrame(
        {"estimate": beta, "std_error": se, stat_name: stat, "p_value": pv},
        index=X_df.columns,
    )

    if spec.intercept:
        mu0 = np.full(n, np.sum(w * y) / np.sum(w))
        if off.any():
            mu0 = _null_with_offset(family, lk, y, w, off)
    else:
        mu0 = lk.inv(off)
    null_dev = float(
        np.sum(
            w
            * _unit_deviance(
                family,
                y,
                (
                    np.clip(mu0, _EPS, None)
                    if family != "binomial"
                    else np.clip(mu0, _EPS, 1 - _EPS)
                ),
            )
        )
    )
    ll = _loglik(family, y, mu, w, dev, n)
    k = p + (1 if family == "gamma" else 0)
    return GLMResult(
        formula, family, link, coefs, dev, null_dev, df_resid, float(dispersion), ll,
        float(-2 * ll + 2 * k), float(-2 * ll + k * np.log(n)), it, converged,
        mu, eta, X_df, response, y, w, cov, dispersion_estimated=bool(estimate),
        model_spec=spec,
    )  # fmt: skip


def _null_with_offset(family, lk, y, w, off):
    """Intercept-only fit with an offset, by a few IRLS steps."""
    a = float(lk.fun(np.array([np.sum(w * y) / np.sum(w)]))[0])
    for _ in range(50):
        eta = a + off
        mu = lk.inv(eta)
        me = lk.mu_eta(eta)
        var = _variance(family, mu)
        W = w * me**2 / var
        z = eta - off + (y - mu) / me
        new = float(np.sum(W * z) / np.sum(W))
        if abs(new - a) < 1e-12:
            a = new
            break
        a = new
    return lk.inv(a + off)


def predict_glm(
    result: GLMResult, newdata: pd.DataFrame, kind: str = "response"
) -> np.ndarray:
    """Predict a GLM mean (``"response"``) or linear predictor (``"link"``).

    Factor levels must have been observed in the original fit.
    """
    if kind not in ("response", "link"):
        raise ValueError("kind must be 'response' or 'link'")
    spec = result.model_spec
    if spec is None:
        # Older GLM results do not retain the original categorical predictors.
        spec = ModelSpec.from_data(newdata, result.formula)
        if spec.levels or any("[" in name for name in result.coefficients.index):
            raise ValueError("refit the GLM to recover the original factor levels")
    X, _ = spec.matrix(newdata)
    eta = X.to_numpy(float) @ result.coefficients["estimate"].to_numpy()
    return eta if kind == "link" else _LINKS[result.link].inv(eta)


def glm_residuals(result: GLMResult, kind: str = "deviance") -> np.ndarray:
    """Residuals: ``"deviance"``, ``"pearson"`` or ``"response"``."""
    y, mu, w = result.y, result.fitted, result.weights
    if kind == "response":
        return y - mu
    if kind == "pearson":
        return (y - mu) / np.sqrt(
            _variance(result.family, mu) / np.where(w > 0, w, np.nan)
        )
    if kind == "deviance":
        d = w * _unit_deviance(result.family, y, mu)
        return np.sign(y - mu) * np.sqrt(np.maximum(d, 0.0))
    raise ValueError("kind must be 'deviance', 'pearson' or 'response'")


def compare_glm(reduced: GLMResult, full: GLMResult) -> pd.DataFrame:
    """Deviance test of a nested ``reduced`` model against ``full``.

    Uses a chi-square test when the dispersion is fixed and an F test when it is
    estimated.
    """
    if reduced.family != full.family or reduced.link != full.link:
        raise ValueError("models must share the same family and link")
    d_df = reduced.df_resid - full.df_resid
    if d_df <= 0:
        raise ValueError("full must have more parameters than reduced")
    d_dev = reduced.deviance - full.deviance
    if full.dispersion_estimated:
        stat = (d_dev / d_df) / full.dispersion
        p = float(stats.f.sf(stat, d_df, full.df_resid))
        name = "F"
    else:
        stat = d_dev
        p = float(stats.chi2.sf(stat, d_df))
        name = "chi2"
    return pd.DataFrame(
        {
            "resid_df": [reduced.df_resid, full.df_resid],
            "deviance": [reduced.deviance, full.deviance],
            "df": [np.nan, d_df],
            name: [np.nan, stat],
            "p_value": [np.nan, p],
        },
        index=["reduced", "full"],
    )
