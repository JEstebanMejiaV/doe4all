"""Text summaries for the result objects (used by their ``summary()`` methods)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from doe4all._format import format_table, key_values, section


def _n(x: Any) -> int:
    return int(len(x))


def fit_summary(r: Any, digits: int = 4) -> str:
    stats = key_values(
        [
            ("Observations", _n(r.residuals)),
            ("Residual df", r.df_resid),
            ("R-squared", r.r_squared),
            ("Adj. R-squared", r.adj_r_squared),
            (
                "Residual std. error",
                float(np.sqrt(r.sigma2)) if r.df_resid > 0 else np.nan,
            ),
        ],
        digits,
    )
    return section(
        f"Linear model: {r.response} ~ {r.formula}",
        stats,
        format_table(r.coefficients, digits),
    )


def glm_summary(r: Any, digits: int = 4) -> str:
    stats = key_values(
        [
            ("Family / link", f"{r.family} / {r.link}"),
            ("Observations", _n(r.y)),
            ("Residual df", r.df_resid),
            ("Deviance", r.deviance),
            ("Null deviance", r.null_deviance),
            ("Dispersion", r.dispersion),
            ("Log-likelihood", r.log_likelihood),
            ("AIC", r.aic),
            ("BIC", r.bic),
            ("IRLS iterations", r.n_iter),
            ("Converged", r.converged),
        ],
        digits,
    )
    return section(
        f"Generalized linear model: {r.response} ~ {r.formula}",
        stats,
        format_table(r.coefficients, digits),
    )


def mixed_summary(r: Any, digits: int = 4) -> str:
    groups = ", ".join(f"{k}: {v}" for k, v in r.n_groups.items())
    stats = key_values(
        [
            ("Observations", r.n_obs),
            ("Groups", groups),
            ("REML deviance", r.reml_deviance),
        ],
        digits,
    )
    comps = r.variance_components.to_frame("variance")
    return section(
        "Linear mixed model (random intercepts, REML)",
        stats,
        "Fixed effects\n" + format_table(r.fixed_effects, digits),
        "Variance components\n" + format_table(comps, digits),
    )


def mixture_summary(r: Any, digits: int = 4) -> str:
    stats = key_values(
        [
            ("Model", r.model),
            ("R-squared", r.r_squared),
            ("Adj. R-squared", r.adj_r_squared),
            ("Residual df", r.df_resid),
        ],
        digits,
    )
    return section(
        f"Scheffe mixture model: {r.response}",
        stats,
        format_table(r.coefficients, digits),
        "ANOVA\n" + format_table(r.anova, digits),
    )


def rsm_summary(r: Any, digits: int = 4) -> str:
    stats = key_values(
        [
            ("Stationary point", r.nature),
            ("Predicted response", r.predicted_response),
        ],
        digits,
    )
    point = r.stationary_point.to_frame("coded value")
    eig = pd.DataFrame({"eigenvalue": r.eigenvalues})
    return section(
        "Response surface analysis",
        stats,
        "Stationary point\n" + format_table(point, digits),
        "Eigenvalues of the quadratic form\n" + format_table(eig, digits),
        "Second-order model\n" + format_table(r.fit.coefficients, digits),
    )


def lenth_summary(r: Any, digits: int = 4) -> str:
    active = ", ".join(map(str, r.active)) or "none"
    if r.pse == 0:
        active = "unavailable (zero pseudo standard error)"
    stats = key_values(
        [
            ("Pseudo standard error", r.pse),
            ("Margin of error", r.margin_of_error),
            ("Simultaneous margin", r.simultaneous_margin),
            ("Active effects", active),
        ],
        digits,
    )
    return section("Lenth's method", stats)


def selection_summary(r: Any, digits: int = 4) -> str:
    return section(
        f"Model selection: {r.formula}",
        key_values([("Terms", ", ".join(r.terms) or "(intercept only)")], digits),
        "Path\n" + format_table(r.path, digits, index=False),
    )


def optimal_summary(r: Any, digits: int = 4) -> str:
    stats = key_values(
        [
            ("Criterion", r.criterion),
            ("Runs", _n(r.design)),
            ("D-efficiency", r.d_efficiency),
            ("A value (trace of inverse)", r.a_value),
            ("I value (mean SPV)", r.i_value),
            ("G-efficiency", r.g_efficiency),
        ],
        digits,
    )
    return section(
        f"{r.criterion}-optimal design", stats, format_table(r.design, digits)
    )


def report_summary(r: Any, digits: int = 4) -> str:
    return section(
        "Design report",
        key_values(
            [
                ("Runs", r.n_runs),
                ("Max |column correlation|", r.max_abs_correlation),
                (
                    "D-efficiency",
                    r.d_efficiency if r.d_efficiency is not None else np.nan,
                ),
            ],
            digits,
        ),
    )


def doptimal_summary(r: Any, digits: int = 4) -> str:
    return section(
        "D-optimal design",
        key_values(
            [
                ("Runs", _n(r.design)),
                ("D-efficiency", r.d_efficiency),
                ("log det", r.log_det),
            ],
            digits,
        ),
        format_table(r.design, digits),
    )


def taguchi_summary(r: Any, digits: int = 4) -> str:
    best = ", ".join(f"{k}={v}" for k, v in r.best_levels.items())
    stats = key_values(
        [
            ("S/N type", r.kind),
            ("Best levels", best),
            ("Predicted S/N at best levels", r.predicted_sn),
        ],
        digits,
    )
    return section(
        "Taguchi analysis",
        stats,
        "Factor importance\n" + format_table(r.importance, digits),
        "Level means\n" + format_table(r.level_means, digits, index=False),
    )


def grr_summary(r: Any, digits: int = 4) -> str:
    stats = key_values(
        [
            ("Distinct categories (ndc)", r.ndc),
            ("Interaction pooled into error", r.interaction_pooled),
        ],
        digits,
    )
    return section(
        "Gauge R&R (crossed ANOVA method)",
        stats,
        "ANOVA\n" + format_table(r.anova, digits),
        "Variance components\n" + format_table(r.components, digits),
    )


def capability_summary(r: Any, digits: int = 4) -> str:
    return section(
        "Process capability",
        key_values(
            [
                ("N", r.n),
                ("Mean", r.mean),
                ("Sigma (within)", r.sigma_within),
                ("Sigma (overall)", r.sigma_overall),
                ("Cp", r.cp),
                ("Cpk", r.cpk),
                ("Pp", r.pp),
                ("Ppk", r.ppk),
                ("Cpm", r.cpm),
                ("Expected PPM outside spec", r.ppm_expected),
            ],
            digits,
        ),
    )


def power_summary(r: Any, digits: int = 4) -> str:
    return section(
        "Simulated power",
        key_values(
            [
                ("Power", r.power),
                ("95% CI (Wilson)", f"({r.ci[0]:.{digits}g}, {r.ci[1]:.{digits}g})"),
                ("Simulations (denominator)", r.n_sim),
                ("Valid tests", r.n_valid),
                ("Failed tests", r.n_failed),
                ("Alpha", r.alpha),
            ],
            digits,
        ),
    )


def transform_summary(r: Any, digits: int = 4) -> str:
    ci = "n/a" if r.ci is None else f"({r.ci[0]:.{digits}g}, {r.ci[1]:.{digits}g})"
    return section(
        "Power transformation",
        key_values(
            [("Lambda", r.lmbda), ("Lambda CI", ci), ("Values", _n(r.values))], digits
        ),
    )
