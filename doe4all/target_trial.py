"""Protocol, comparability and sensitivity for observational mean contrasts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from doe4all._validate import (
    check_dataframe,
    check_int,
    check_open_unit,
    require_columns,
)
from doe4all.observational import (
    _binary,
    _difference,
    _ess,
    _nonnegative,
    _numeric,
    _scores,
    _support_mask,
    crossfit_aipw,
    ipw_effect,
    match_nearest,
    propensity_scores,
)
from doe4all.report import _table_markdown


@dataclass(frozen=True)
class TargetTrial:
    """Design card for an eligible cohort with a common time zero.

    Treatment is the 0/1 column. Record the date or alignment rule in baseline.
    Include only pre-treatment covariates. Names in post_treatment are recorded
    for audit and excluded from adjustment. Contrast is ATE or ATT.
    """

    eligibility: str
    baseline: str
    treatment: str
    intervention: str
    alternative: str
    covariates: Sequence[str]
    follow_up: str
    outcome: str
    losses: str
    contrast: str = "ATE"
    post_treatment: Sequence[str] = ()
    assignment: str = "Observed treatment choice at baseline"

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if name in ("covariates", "post_treatment"):
                if (
                    isinstance(value, str)
                    or any(not isinstance(c, str) or not c.strip() for c in value)
                    or len(set(value)) != len(value)
                ):
                    raise ValueError(f"{name} requires distinct column names")
                object.__setattr__(self, name, tuple(value))
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be nonempty")
        if self.contrast not in ("ATE", "ATT"):
            raise ValueError("contrast must be ATE or ATT")
        if self.treatment == self.outcome or self.intervention == self.alternative:
            raise ValueError("specify distinct arms and outcome")
        forbidden = {self.outcome, self.treatment, *self.post_treatment}
        if not self.covariates or forbidden.intersection(self.covariates):
            raise ValueError(
                "adjustment requires baseline covariates only, excluding treatment and post-treatment variables"
            )


_ASSUMPTIONS = (
    "Consistency requires a well-defined intervention and alternative. "
    "No residual confounding under the adjustment requires measuring the common causes of treatment and outcome. "
    "Positivity requires comparable alternatives throughout the target population. "
    "Observable balance alone does not demonstrate these assumptions. "
    "Check alignment at time zero, interference, missing outcomes and model adequacy. "
    "Intervals assume independent units and do not account for choosing a population after inspecting the data."
)


@dataclass(frozen=True, eq=False)
class ObservationalReport:
    """Results for one explicit population. Matching has its own ATT table."""

    protocol: TargetTrial
    population: str
    status: str
    overlap: pd.DataFrame
    units: pd.DataFrame
    diagnostics: pd.DataFrame
    balance: pd.DataFrame
    effects: pd.DataFrame
    matching: pd.DataFrame
    pairs: pd.DataFrame
    sensitivity: pd.DataFrame
    losses: pd.DataFrame
    missing: pd.DataFrame
    settings: dict
    notes: tuple[str, ...]

    def to_markdown(self, path: str | Path | None = None, *, digits: int = 4) -> str:
        """Render the population diagnostic first and identification assumptions last."""
        blocks = [
            "# Who is comparable?",
            self.population,
            f"Arm 1 — {self.protocol.intervention}. Arm 0 — {self.protocol.alternative}.",
            f"Status — {self.status}",
            *self.notes,
        ]

        def table(title, frame):
            if not frame.empty:
                visible = frame.dropna(axis=1, how="all").round(digits)
                blocks.extend(["## " + title, _table_markdown(visible)])

        table("Propensity overlap before restriction", self.overlap)
        table(
            "Protocol",
            pd.DataFrame(
                [
                    (key, ", ".join(value) if isinstance(value, tuple) else value)
                    for key, value in asdict(self.protocol).items()
                ],
                columns=["item", "value"],
            ),
        )
        table(
            "Analysis settings",
            pd.DataFrame(list(self.settings.items()), columns=["item", "value"]),
        )
        table("Losses by group and visit", self.losses)
        table("Weights and effective sample size", self.diagnostics)
        table("Balance with the original pooled SD", self.balance)
        table("Effect for the declared population", self.effects)
        if self.effects.empty:
            blocks.append("No effect estimated for the requested population.")
        else:
            blocks.append(
                f"The decision requires a point estimate above {self.settings['decision_threshold']:g} units. "
                "Interpret the interval and sensitivity results before taking action."
            )
        table("Separate matched treated populations", self.matching)
        if not self.matching.empty:
            blocks.append(
                "Nearest absolute propensity distance, with replacement. Changes compare each subset with unrestricted matching. "
                "No automatic interval or ordinary bootstrap for fixed-neighbor matching."
            )
        table("Sensitivity to weighting and hidden confounding", self.sensitivity)
        if not self.sensitivity.empty:
            blocks.append(
                "Caps limit weights while keeping everyone. Trimming excludes people outside the symmetric score bounds. "
                "An empty estimate means the remaining groups cannot be compared."
            )
            if "impact" in self.sensitivity:
                blocks.append(
                    "Hidden bias equals the treated minus control prevalence times the assumed additive impact."
                )
        table("Missing outcome assumptions", self.missing)
        if not self.missing.empty:
            blocks.append(
                "Shifts apply only to missing outcomes, relative to the predictions in each arm. "
                "A zero shift assumes the same conditional mean for observed and missing users."
            )
            changed = self.missing.loc[self.missing.decision_changed]
            for (d1, d0), group in changed.groupby(
                ["treated_shift", "control_shift"], sort=False
            ):
                methods = " and ".join(group.method)
                blocks.append(
                    f"- Shifting missing outcomes by {d1:+g} in arm 1 and {d0:+g} in arm 0 changes the decision for {methods}."
                )
        blocks.extend(
            [
                "## Assumptions that could invalidate the comparison",
                _ASSUMPTIONS,
                "Further reading in [Causal Inference: What If by Hernán and Robins](https://miguelhernan.org/whatifbook).",
            ]
        )
        result = "\n\n".join(blocks) + "\n"
        if path is not None:
            Path(path).write_text(result, encoding="utf8")
        return result

    def summary(self, digits: int = 4) -> str:
        """Readable report using the stored estimates."""
        return self.to_markdown(digits=digits)

    def plot(self, method: str = "IPW"):
        """Plot score overlap and fixed-scale balance from stored analysis weights."""
        from doe4all.plots import _plt

        plt = _plt()
        weight = f"weight_{method}"
        score = f"score_{method}"
        if weight not in self.units and (method != "IPW" or not self.effects.empty):
            raise ValueError("method unavailable for this report")
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for arm, color in ((0, "#bd632e"), (1, "#157a78")):
            group = self.units[self.units.treated == arm]
            x = group[score] if score in group else group.propensity
            bins = np.linspace(0, 1, 21)
            ax.hist(
                x,
                bins,
                density=True,
                histtype="step",
                color=color,
                ls="--",
                label=f"Arm {arm} before",
            )
            if weight in group:
                ax.hist(
                    x,
                    bins,
                    density=True,
                    weights=group[weight],
                    histtype="step",
                    lw=2,
                    color=color,
                    label=f"Arm {arm} adjusted",
                )
        ax.set(xlabel="Propensity", ylabel="Density")
        ax.legend(fontsize=8)
        if self.balance.empty:
            bx.text(0.5, 0.5, "No supported estimate", ha="center")
            bx.set_axis_off()
        else:
            frame = self.balance[self.balance.method == method]
            for key in ("before", "after"):
                bx.scatter(frame[key].abs(), frame.covariate, label=key)
            bx.axvline(0.1, ls=":", color="grey")
            bx.set_xlabel("Absolute standardized mean difference")
            bx.legend()
        return fig


def _diagnose(
    x: pd.DataFrame, t: np.ndarray, w: np.ndarray, method: str
) -> tuple[list, list]:
    stats = []
    for arm in (0, 1):
        weights = w[t == arm]
        stats.append(
            dict(
                method=method,
                arm=arm,
                n=len(weights),
                used=int((weights > 0).sum()),
                discarded=int((weights == 0).sum()),
                ess=_ess(weights),
                max_weight=weights.max(),
                p99_weight=np.quantile(weights, 0.99),
                above_10=int((weights > 10).sum()),
            )
        )
    rows = []
    for name in x:
        col = x[name].to_numpy(float)
        a, b = (col[t == arm] for arm in (1, 0))
        scale = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)

        def std(diff):
            return diff / scale if scale else (0.0 if diff == 0 else np.nan)

        rows.append(
            dict(
                method=method,
                covariate=name,
                pooled_sd=scale,
                before=std(a.mean() - b.mean()),
                after=std(_difference(col, t, w)),
            )
        )
    return stats, rows


def _losses(
    data: pd.DataFrame, t: np.ndarray, trial: TargetTrial, visits: Mapping[str, str]
) -> pd.DataFrame:
    rows = []
    for label, col in [*visits.items(), (trial.follow_up, trial.outcome)]:
        for arm in (0, 1):
            group = data.loc[t == arm, col]
            lost = int(group.isna().sum())
            rows.append(
                dict(
                    time=label,
                    arm=arm,
                    total=len(group),
                    observed=len(group) - lost,
                    missing=lost,
                    missing_rate=lost / len(group),
                )
            )
    return pd.DataFrame(rows)


def _impute(y: np.ndarray, t: np.ndarray, x: pd.DataFrame) -> np.ndarray:
    filled = y.copy()
    a = np.column_stack([np.ones(len(t)), x.to_numpy(float)])
    for arm in (0, 1):
        available = (t == arm) & np.isfinite(y)
        missing = (t == arm) & np.isnan(y)
        if missing.any():
            if not available.any():
                raise ValueError("no outcomes observed in one arm")
            coef = np.linalg.lstsq(a[available], y[available], rcond=None)[0]
            filled[missing] = a[missing] @ coef
    return filled


def _comparable(
    p: np.ndarray, t: np.ndarray, x: pd.DataFrame, caliper: float | None
) -> np.ndarray:
    common = _support_mask(p, t)
    # A supplied or misspecified score can hide complete separation in X.
    for name in x:
        col = x[name].to_numpy()
        if (
            col[t == 1].min() > col[t == 0].max()
            or col[t == 0].min() > col[t == 1].max()
        ):
            return np.zeros(len(t), dtype=bool)
    if caliper is not None:
        for arm in (t, 1 - t):
            neighbors = match_nearest(p, arm)
            common[neighbors.treated_idx.to_numpy()] &= (
                neighbors.distance.to_numpy() <= caliper
            )
    return common


def observational_report(
    data: pd.DataFrame,
    protocol: TargetTrial,
    *,
    ps: ArrayLike | None = None,
    restrict_to_overlap: bool = False,
    support_caliper: float | None = None,
    calipers: Sequence[float] = (0.01, 0.05, 0.1),
    weight_caps: Sequence[float] = (5.0, 10.0),
    trim: Sequence[float] = (0.05, 0.1),
    hidden: Sequence[tuple[float, float, float]] = (),
    visits: Mapping[str, str] | None = None,
    missing_deltas: Sequence[tuple[float, float]] = (
        (-1.0, 0.0),
        (1.0, 0.0),
        (0.0, -1.0),
        (0.0, 1.0),
    ),
    threshold: float = 0.0,
    level: float = 0.95,
    n_folds: int = 2,
    n_boot: int = 0,
    seed: int = 0,
) -> ObservationalReport:
    """Assess the already eligible cohort, one independent unit per unique index.

    Pass known ps or fit logistic scores. The empirical support screen precedes
    all caps and excludes no rows silently. Restriction explicitly changes the
    question. Optional support_caliper requires a nearby opposite-arm score
    in addition to the range screen. ATE includes cross-fitted AIPW. ATT matching is always separate.
    Each hidden triple is treated prevalence, control prevalence, additive impact.
    Each missing pair shifts predicted missing outcomes in treated, control order.
    Decisions compare point effects to threshold, with higher values preferred.
    """
    check_dataframe("data", data)
    if not data.index.is_unique or not data.columns.is_unique:
        raise ValueError("unique unit index and column names required")
    check_open_unit("level", level)
    check_int("n_folds", n_folds, 2)
    check_int("seed", seed, 0)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    visits = dict(visits or {})
    if protocol.follow_up in visits or set(visits.values()).intersection(
        protocol.covariates
    ):
        raise ValueError(
            "visits must be distinct from the endpoint time and baseline covariates"
        )
    require_columns(
        data,
        [protocol.treatment, protocol.outcome, *protocol.covariates, *visits.values()],
    )
    t = _binary(data[protocol.treatment])
    x = data[list(protocol.covariates)].astype(float)
    _numeric(x, "covariates", len(t), ndim=2)
    y = data[protocol.outcome].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(y).any():
        raise ValueError("outcome cannot contain infinity")
    p = propensity_scores(x, t) if ps is None else _scores(ps, len(t))
    target = protocol.contrast
    if support_caliper is not None:
        _nonnegative("support_caliper", support_caliper)
    common = _comparable(p, t, x, support_caliper)
    population = (
        "ATE for all eligible units" if target == "ATE" else "ATT for the treated units"
    )
    required = np.ones(len(t), bool) if target == "ATE" else t == 1
    unsupported = required & ~common
    keep = common if restrict_to_overlap else np.ones(len(t), bool)
    units = pd.DataFrame(
        dict(
            treated=t,
            propensity=p,
            in_overlap=common,
            selected=keep,
            missing_outcome=np.isnan(y),
        ),
        index=data.index,
    )
    overlap = pd.DataFrame(
        [
            dict(
                arm=a,
                n=int((t == a).sum()),
                min_score=p[t == a].min(),
                max_score=p[t == a].max(),
                outside=int(((t == a) & ~common).sum()),
                excluded=int(((t == a) & ~keep).sum()),
            )
            for a in (0, 1)
        ]
    )
    losses = _losses(data, t, protocol, visits)
    diagnostics: list[dict] = []
    balance: list[dict] = []
    effects: list[dict] = []
    pairs: list[pd.DataFrame] = []
    matched: list[dict] = []
    sensitivity: list[dict] = []
    missing: list[dict] = []
    notes: list[str] = []
    settings = dict(
        propensity="estimated logistic" if ps is None else "known",
        level=level,
        seed=seed,
        folds=n_folds,
        bootstrap=n_boot,
        decision_threshold=threshold,
        restriction=restrict_to_overlap,
        support_caliper=support_caliper,
    )

    def finish(status: str) -> ObservationalReport:
        return ObservationalReport(
            protocol,
            population,
            status,
            overlap,
            units,
            pd.DataFrame(diagnostics),
            pd.DataFrame(balance),
            pd.DataFrame(effects),
            pd.DataFrame(matched),
            pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame(),
            pd.DataFrame(sensitivity),
            losses,
            pd.DataFrame(missing),
            settings,
            tuple(notes),
        )

    if unsupported.any() and not restrict_to_overlap:
        notes.append(
            f"Stop. {unsupported.sum()} target units lack empirical support. "
            "A narrower overlap population is a different question. "
            "Use restrict_to_overlap=True only if both arms remain or collect new comparison data."
        )
        return finish("no support")
    if restrict_to_overlap:
        population = (
            "ATE for eligible units" if target == "ATE" else "ATT for treated units"
        ) + " within the empirical overlap subset only"
        notes.append(
            "This narrower population answers a different question. Intervals condition on the selected cohort."
        )
    ids = data.index[keep]
    t, x, p, y = t[keep], x.loc[keep], p[keep], y[keep]
    if min((t == 0).sum(), (t == 1).sum()) < 2 or np.any((p <= 0) | (p >= 1)):
        notes.append(
            "Stop. Too few comparable observations or boundary scores. Collect comparable units."
        )
        return finish("no support")
    if restrict_to_overlap:
        if ps is None:
            p = propensity_scores(x, t)
        supported = _comparable(p, t, x, support_caliper)
        if not supported[required[keep]].all():
            notes.append(
                "Stop. The selected subset still lacks support. Specify a narrower cohort or collect new comparisons."
            )
            return finish("no support")
    observed = np.isfinite(y)
    if not all(np.any((t == arm) & observed) for arm in (0, 1)):
        notes.append("Stop. An arm has no observed outcomes.")
        return finish("missing outcomes")
    has_loss = not observed.all()
    if has_loss:
        notes.append(
            "Missing endpoints use within-arm linear predictions conditional on baseline. "
            "Single imputation omits uncertainty, so intervals are withheld."
        )
        if n_boot:
            raise ValueError("bootstrap unavailable for imputed outcomes")
    outcome = _impute(y, t, x) if has_loss else y

    def record(method, weights, scores):
        all_w = np.zeros(len(data))
        all_w[keep] = weights
        units["weight_" + method] = all_w
        all_p = units.propensity.to_numpy().copy()
        all_p[keep] = scores
        units["score_" + method] = all_p
        diag, bal = _diagnose(
            data[list(protocol.covariates)], units.treated.to_numpy(), all_w, method
        )
        diagnostics.extend(diag)
        balance.extend(bal)

    known = p if ps is not None else None
    base = ipw_effect(
        outcome, x, t, target=target, n_boot=n_boot, seed=seed, level=level, ps=known
    )
    w = base.weights
    record("IPW", w, base.scores)
    fits = [base]
    if target == "ATE":
        if min(t.sum(), len(t) - t.sum()) >= n_folds:
            aug = crossfit_aipw(
                outcome, x, t, n_folds=n_folds, seed=seed, level=level, ps=known
            )
            record("AIPW", aug.weights, aug.scores)
            fits.append(aug)
        else:
            notes.append("Too few observations per arm for the requested AIPW folds.")
    for fit in fits:
        lo, hi = fit.ci if not has_loss else (np.nan, np.nan)
        boot = fit.bootstrap or (np.nan, np.nan)
        effects.append(
            dict(
                method=fit.method,
                target=target,
                population=population,
                estimate=fit.estimate,
                se=fit.se if not has_loss else np.nan,
                lower=lo,
                upper=hi,
                bootstrap_lower=boot[0],
                bootstrap_upper=boot[1],
                above_threshold=fit.estimate > threshold,
            )
        )
    if any(not np.isfinite(r["after"]) or abs(r["after"]) > 0.1 for r in balance):
        notes.append(
            "Review residual baseline imbalance. At least one adjusted absolute SMD exceeds 0.1 or is undefined."
        )

    def change(value, reference):
        return dict(
            estimate=value,
            sign_changed=np.sign(value) != np.sign(reference),
            decision_changed=bool(value > threshold) != bool(reference > threshold),
        )

    for cap in weight_caps:
        _nonnegative("weight cap", cap)
        if cap == 0:
            raise ValueError("weight cap must be positive")
        capped = np.minimum(w, cap)
        sensitivity.append(
            dict(
                method="IPW",
                scenario="cap weights",
                limit=cap,
                capped=int((w > cap).sum()),
                excluded=0,
                **change(_difference(outcome, t, capped), base.estimate),
            )
        )
    for cut in trim:
        _nonnegative("trim", cut)
        if cut >= 0.5:
            raise ValueError("trim must be below 0.5")
        use = (p >= cut) & (p <= 1 - cut)
        estimate = (
            _difference(outcome[use], t[use], w[use])
            if len(np.unique(t[use])) == 2
            else np.nan
        )
        sensitivity.append(
            dict(
                method="IPW",
                scenario="trim people (new population)",
                limit=cut,
                excluded=int((~use).sum()),
                capped=0,
                **(
                    change(estimate, base.estimate)
                    if np.isfinite(estimate)
                    else {"estimate": np.nan}
                ),
            )
        )
    for prev1, prev0, impact in hidden:
        if not (0 <= prev1 <= 1 and 0 <= prev0 <= 1 and np.isfinite(impact)):
            raise ValueError(
                "hidden requires two prevalences in [0,1] and a finite impact"
            )
        for fit in fits:
            adjusted = fit.estimate - (prev1 - prev0) * impact
            sensitivity.append(
                dict(
                    method=fit.method,
                    scenario="unmeasured confounder",
                    prevalence_treated=prev1,
                    prevalence_control=prev0,
                    impact=impact,
                    **change(adjusted, fit.estimate),
                )
            )
    if has_loss:
        for d1, d0 in dict.fromkeys([(0.0, 0.0), *missing_deltas]):
            if not np.isfinite([d1, d0]).all():
                raise ValueError("missing outcome shifts must be finite")
            shifted = outcome + np.where(t == 1, d1, d0) * (~observed)
            for fit in fits:
                value = (
                    _difference(shifted, t, w)
                    if fit.method == "IPW"
                    else crossfit_aipw(
                        shifted, x, t, n_folds=n_folds, seed=seed, level=level, ps=known
                    ).estimate
                )
                missing.append(
                    dict(
                        method=fit.method,
                        treated_shift=d1,
                        control_shift=d0,
                        **change(value, fit.estimate),
                    )
                )
    if len(calipers):
        nearest = match_nearest(p, t)
        reference = float(
            (outcome[nearest.treated_idx] - outcome[nearest.control_idx]).mean()
        )
        for cal in dict.fromkeys(calipers):
            _nonnegative("caliper", cal)
            paired = nearest[nearest.distance <= cal].copy()
            n = len(paired)
            row = dict(
                caliper=cal,
                replacement=True,
                retained=n,
                discarded=len(nearest) - n,
                population=(
                    "ATT"
                    if n == len(nearest) and not restrict_to_overlap
                    else "ATT in retained treated subset"
                ),
            )
            if n:
                a, b = paired.treated_idx.to_numpy(), paired.control_idx.to_numpy()
                counts = np.bincount(b, minlength=len(t))
                paired["treated_id"] = ids.take(a)
                paired["control_id"] = ids.take(b)
                paired["control_uses"] = counts[b]
                paired["caliper"] = cal
                pairs.append(paired)
                match_w = counts.astype(float)
                match_w[a] = 1
                record(f"match_{cal}", match_w, p)
                row.update(
                    mean_distance=paired.distance.mean(),
                    max_distance=paired.distance.max(),
                    unique_controls=int((counts > 0).sum()),
                    reused_controls=int((counts > 1).sum()),
                    max_reuse=int(np.max(counts)),
                    **change(float((outcome[a] - outcome[b]).mean()), reference),
                )
            else:
                row.update(
                    estimate=np.nan,
                    mean_distance=np.nan,
                    max_distance=np.nan,
                    unique_controls=0,
                    reused_controls=0,
                    max_reuse=0,
                )
            matched.append(row)
    if any(r.get("max_reuse", 0) > 1 for r in matched):
        notes.append(
            "Matching reuses controls. Check their effective sample size even with excellent balance."
        )
    if any(r.get("decision_changed") or r.get("sign_changed") for r in matched):
        notes.append(
            "The matched ATT changes sign or decision across calipers. Check which treated units remain."
        )
    fragile = any(
        r.get("decision_changed") or r.get("sign_changed")
        for r in sensitivity + missing
    )
    if fragile:
        notes.append(
            "A sensitivity scenario changes the sign or the decision. Review its assumptions before acting."
        )
    return finish("sensitive" if fragile else "conditional on assumptions")
