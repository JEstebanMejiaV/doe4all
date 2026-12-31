"""Study specifications, design candidates and comparison reports."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from doe4all._formula import build_model_matrix
from doe4all._validate import check_dataframe, check_int, check_positive
from doe4all.augment import foldover
from doe4all.design import (
    box_behnken,
    central_composite,
    decode,
    definitive_screening,
    fractional_factorial,
    full_factorial,
    plackett_burman,
    split_plot,
)
from doe4all.optimal import design_criteria, optimal_design

_METADATA_COLUMNS = {
    "run",
    "replicate",
    "order",
    "stage",
    "id",
    "unit",
    "block",
    "whole_plot",
    "plot",
    "row",
    "col",
    "batch",
    "lot",
}


@dataclass(frozen=True)
class FactorSpec:
    """Factor metadata used to generate and audit candidate designs.

    ``levels`` are the working levels. ``limits`` describe the physical region
    and may be wider than the working levels. ``prohibited`` removes individual
    levels; study-level prohibited combinations are stored by :class:`StudySpec`.
    """

    name: str
    kind: str = "continuous"
    levels: tuple[Any, ...] = ()
    limits: tuple[float, float] | None = None
    prohibited: tuple[Any, ...] = ()
    change_cost: float = 0.0
    block: str | None = None
    hard_to_change: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("factor name must be a non-empty string")
        if self.kind not in {"continuous", "discrete", "categorical"}:
            raise ValueError("factor kind must be continuous, discrete or categorical")
        levels = tuple(self.levels)
        if len(levels) < 2 or len(set(levels)) != len(levels):
            raise ValueError("each factor needs at least two distinct levels")
        object.__setattr__(self, "levels", levels)
        prohibited = tuple(self.prohibited)
        object.__setattr__(self, "prohibited", prohibited)
        if self.limits is not None:
            if len(self.limits) != 2 or not self.limits[0] < self.limits[1]:
                raise ValueError("factor limits must be a low/high pair")
            if not all(isinstance(x, (int, float)) for x in self.limits):
                raise TypeError("factor limits must be numeric")
        if self.change_cost < 0:
            raise ValueError("change_cost must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "levels": list(self.levels),
            "limits": list(self.limits) if self.limits is not None else None,
            "prohibited": list(self.prohibited),
            "change_cost": self.change_cost,
            "block": self.block,
            "hard_to_change": self.hard_to_change,
        }


@dataclass(frozen=True)
class StudySpec:
    """Minimum pre-experiment study card for a design comparison."""

    question: str
    factors: Mapping[str, FactorSpec]
    experimental_unit: str
    measurement_unit: str
    response: str | Sequence[str]
    budget: int
    population: str | None = None
    region: str | None = None
    direction: str = "higher"
    effect: float | None = None
    seed: int | None = None
    stopping_rule: str | None = None
    analysis_plan: str | None = None
    preplanned: Sequence[str] = ()
    exploratory: Sequence[str] = ()
    prohibited_combinations: Sequence[Mapping[str, Any]] = ()
    run_cost: float = 1.0
    version: str = "0.4.0"

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be non-empty")
        if not isinstance(self.experimental_unit, str) or not self.experimental_unit:
            raise ValueError("experimental_unit must be non-empty")
        if not isinstance(self.measurement_unit, str) or not self.measurement_unit:
            raise ValueError("measurement_unit must be non-empty")
        check_int("budget", self.budget, 1)
        check_positive("run_cost", self.run_cost)
        if self.direction not in {"higher", "lower", "target"}:
            raise ValueError("direction must be higher, lower or target")
        raw = dict(self.factors)
        if not raw:
            raise ValueError("factors must contain at least one factor")
        normalized: dict[str, FactorSpec] = {}
        for name, spec in raw.items():
            if isinstance(spec, FactorSpec):
                if spec.name != name:
                    raise ValueError(f"factor key {name!r} disagrees with its name")
                normalized[name] = spec
            else:
                levels = tuple(spec)
                numeric = all(isinstance(x, (int, float)) for x in levels)
                kind = "continuous" if numeric else "categorical"
                normalized[name] = FactorSpec(name, kind=kind, levels=levels)
        object.__setattr__(self, "factors", normalized)
        responses = (
            (self.response,) if isinstance(self.response, str) else tuple(self.response)
        )
        if not responses or not all(isinstance(x, str) and x for x in responses):
            raise ValueError("response must contain one or more names")
        object.__setattr__(self, "response", responses)
        object.__setattr__(self, "preplanned", tuple(self.preplanned))
        object.__setattr__(self, "exploratory", tuple(self.exploratory))
        combinations = tuple(dict(x) for x in self.prohibited_combinations)
        unknown = set().union(*(set(x) for x in combinations)) - set(normalized)
        if unknown:
            raise KeyError(f"unknown prohibited-combination factors: {sorted(unknown)}")
        object.__setattr__(self, "prohibited_combinations", combinations)

    @property
    def factor_names(self) -> tuple[str, ...]:
        return tuple(self.factors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "question": self.question,
            "population": self.population,
            "region": self.region,
            "experimental_unit": self.experimental_unit,
            "measurement_unit": self.measurement_unit,
            "response": list(self.response),
            "direction": self.direction,
            "effect": self.effect,
            "budget": self.budget,
            "run_cost": self.run_cost,
            "seed": self.seed,
            "stopping_rule": self.stopping_rule,
            "analysis_plan": self.analysis_plan,
            "preplanned": list(self.preplanned),
            "exploratory": list(self.exploratory),
            "factors": {name: spec.to_dict() for name, spec in self.factors.items()},
            "prohibited_combinations": [dict(x) for x in self.prohibited_combinations],
        }

    def save_json(self, path: str | Path) -> Path:
        """Write the versioned study card as JSON and return its path."""
        target = Path(path)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, default=str) + "\n", encoding="utf-8"
        )
        return target

    @classmethod
    def from_json(cls, path: str | Path) -> "StudySpec":
        """Read a study card written by :meth:`save_json`."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        factors = {
            name: FactorSpec(
                name=name,
                kind=spec["kind"],
                levels=tuple(spec["levels"]),
                limits=tuple(spec["limits"]) if spec["limits"] is not None else None,
                prohibited=tuple(spec.get("prohibited", ())),
                change_cost=spec.get("change_cost", 0.0),
                block=spec.get("block"),
                hard_to_change=spec.get("hard_to_change", False),
            )
            for name, spec in payload["factors"].items()
        }
        payload["factors"] = factors
        return cls(
            **{k: v for k, v in payload.items() if k != "version"},
            version=payload.get("version", "0.4.0"),
        )


@dataclass
class DesignAlternative:
    """One candidate design and the reason it is or is not recommended."""

    name: str
    design: pd.DataFrame
    rationale: str
    limitations: tuple[str, ...] = ()
    formula: str | None = None
    criterion: str | None = None
    aliases: tuple[str, ...] = ()
    stage: str = "initial"


@dataclass
class DesignComparison:
    """Comparable metrics and explanations for a set of design candidates."""

    study: StudySpec
    alternatives: tuple[DesignAlternative, ...]

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for alternative in self.alternatives:
            design = alternative.design
            factor_cols = [c for c in self.study.factor_names if c in design]
            formula = alternative.formula or _default_formula(factor_cols)
            (
                residual_df,
                pure_error_df,
                d_efficiency,
                max_corr,
                a_criterion,
                i_criterion,
                g_efficiency,
            ) = _metrics(design, factor_cols, formula)
            cost = _design_cost(design, self.study)
            rows.append(
                {
                    "alternative": alternative.name,
                    "runs": len(design),
                    "within_budget": cost <= self.study.budget,
                    "cost": cost,
                    "range": _range_text(design, factor_cols),
                    "residual_df": residual_df,
                    "pure_error_df": pure_error_df,
                    "max_abs_correlation": max_corr,
                    "d_efficiency": d_efficiency,
                    "a_criterion": a_criterion,
                    "i_criterion": i_criterion,
                    "g_efficiency": g_efficiency,
                    "power": None,
                    "power_note": "not estimated without a validated response-variance model",
                    "criterion": alternative.criterion or "none",
                    "aliases": "; ".join(alternative.aliases) or "none reported",
                    "limitations": "; ".join(alternative.limitations)
                    or "none reported",
                }
            )
        return pd.DataFrame(rows)

    def summary(self) -> str:
        """Return a compact comparison suitable for a report."""
        table = self.to_frame()
        lines = [f"Question: {self.study.question}", "", table.to_string(index=False)]
        return "\n".join(lines)

    def save_csv(self, path: str | Path) -> Path:
        target = Path(path)
        self.to_frame().to_csv(target, index=False)
        return target

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        payload = {
            "version": self.study.version,
            "study": self.study.to_dict(),
            "comparison": self.to_frame().to_dict(orient="records"),
            "designs": {
                alt.name: alt.design.to_dict(orient="records")
                for alt in self.alternatives
            },
        }
        target.write_text(
            json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
        )
        return target


def admissible_candidates(study: StudySpec) -> pd.DataFrame:
    """Return the full candidate grid after limits and prohibited combinations."""
    levels = {name: spec.levels for name, spec in study.factors.items()}
    out = full_factorial(levels)
    for name, spec in study.factors.items():
        if spec.prohibited:
            out = out.loc[~out[name].isin(spec.prohibited)]
        if spec.limits is not None and pd.api.types.is_numeric_dtype(out[name]):
            lo, hi = spec.limits
            out = out.loc[out[name].between(lo, hi)]
    for prohibited in study.prohibited_combinations:
        mask = pd.Series(True, index=out.index)
        for name, value in prohibited.items():
            mask &= out[name].eq(value)
        out = out.loc[~mask]
    return out.reset_index(drop=True)


def _default_formula(factors: Sequence[str]) -> str | None:
    if not factors:
        return None
    terms = list(factors)
    terms.extend(f"{a}:{b}" for a, b in itertools.combinations(factors, 2))
    return " + ".join(terms)


def _replicate_and_randomize(
    base: pd.DataFrame, replicates: int, seed: int | None
) -> pd.DataFrame:
    pieces = [base.assign(replicate=i) for i in range(1, replicates + 1)]
    out = pd.concat(pieces, ignore_index=True)
    out = out.iloc[np.random.default_rng(seed).permutation(len(out))].reset_index(
        drop=True
    )
    out.insert(0, "run", np.arange(1, len(out) + 1))
    return out


def _natural_from_coded(
    design: pd.DataFrame, study: StudySpec, use_limits: bool = False
) -> pd.DataFrame:
    """Convert coded proposals to the study's natural factor settings.

    Screening designs use the declared working levels. Response-surface designs
    may use the wider physical limits when requested, while a factor without
    limits uses the endpoints of its working levels.
    """
    out = design.copy()
    for name, spec in study.factors.items():
        if name not in out:
            continue
        if pd.api.types.is_numeric_dtype(pd.Series(spec.levels)):
            bounds = (
                spec.limits
                if use_limits and spec.limits is not None
                else (spec.levels[0], spec.levels[-1])
            )
            out = decode(out, {name: (float(bounds[0]), float(bounds[1]))})
        elif len(spec.levels) == 2:
            out[name] = out[name].map({-1: spec.levels[0], 1: spec.levels[1]})
    return out


def _is_admissible(design: pd.DataFrame, study: StudySpec) -> bool:
    """Return whether every proposed run obeys the study constraints."""
    if any(name not in design.columns for name in study.factor_names):
        return False
    for name, spec in study.factors.items():
        values = design[name]
        if spec.limits is not None:
            if not pd.api.types.is_numeric_dtype(values):
                return False
            lo, hi = spec.limits
            if not values.between(lo, hi).all():
                return False
        if (
            spec.kind in {"discrete", "categorical"}
            and not values.isin(spec.levels).all()
        ):
            return False
        if spec.prohibited and values.isin(spec.prohibited).any():
            return False
    for prohibited in study.prohibited_combinations:
        mask = pd.Series(True, index=design.index)
        for name, value in prohibited.items():
            mask &= design[name].eq(value)
        if mask.any():
            return False
    return True


def _all_two_level(study: StudySpec) -> bool:
    return all(len(spec.levels) == 2 for spec in study.factors.values())


def _fraction_for(study: StudySpec) -> tuple[pd.DataFrame, tuple[str, ...]] | None:
    names = list(study.factor_names)
    if len(names) != 4 or not _all_two_level(study):
        return None
    coded = fractional_factorial("a b c d=abc").rename(columns=dict(zip("abcd", names)))
    return _natural_from_coded(coded, study), ("AB is aliased with CD in D=ABC",)


def compare_designs(
    study: StudySpec,
    alternatives: Mapping[str, pd.DataFrame] | Sequence[DesignAlternative],
    formula: str | None = None,
) -> DesignComparison:
    """Compare user-supplied candidate run sheets under one study specification."""
    if isinstance(alternatives, Mapping):
        items = tuple(
            DesignAlternative(
                name,
                design,
                "Candidate supplied by the user.",
                formula=formula,
            )
            for name, design in alternatives.items()
        )
    else:
        items = tuple(alternatives)
    if not items:
        raise ValueError("alternatives must contain at least one design")
    for item in items:
        check_dataframe(f"alternative {item.name!r}", item.design)
    return DesignComparison(study, items)


def propose_designs(
    study: StudySpec, objective: str = "interaction"
) -> DesignComparison:
    """Propose two or three feasible candidates for a study.

    ``objective`` may be ``"interaction"``, ``"screening"`` or
    ``"curvature"``. The returned alternatives share the same factor region
    and are all checked against the study budget and prohibited combinations.
    """
    if objective not in {"interaction", "screening", "curvature"}:
        raise ValueError("objective must be interaction, screening or curvature")
    candidates: list[DesignAlternative] = []
    grid = admissible_candidates(study)
    if grid.empty:
        raise ValueError("no admissible candidate combinations remain")
    factors = list(study.factor_names)
    formula = _default_formula(factors)
    available_runs = math.floor(study.budget / study.run_cost)
    if available_runs < 1:
        raise ValueError("budget cannot pay for one run")
    model_parameters = (
        build_model_matrix(grid[factors], formula)[0].shape[1]
        if formula is not None
        else 0
    )
    if objective == "interaction":
        reps = max(1, available_runs // len(grid))
        if len(grid) <= available_runs:
            full = _replicate_and_randomize(grid, reps, study.seed)
            if _design_cost(full, study) <= study.budget:
                candidates.append(
                    DesignAlternative(
                        "full factorial",
                        full,
                        "Estimates all main effects and two-factor interactions in the admissible region.",
                        ("Requires one run for every admissible combination.",),
                        formula=formula,
                    )
                )
        hard = [name for name, spec in study.factors.items() if spec.hard_to_change]
        sub = [name for name in factors if name not in hard]
        if hard and sub:
            whole = {name: study.factors[name].levels for name in hard}
            within = {name: study.factors[name].levels for name in sub}
            whole_runs = int(np.prod([len(x) for x in whole.values()]))
            sub_runs = int(np.prod([len(x) for x in within.values()]))
            split_reps = max(1, available_runs // (whole_runs * sub_runs))
            split = split_plot(whole, within, replicates=split_reps, seed=study.seed)
            if (
                _is_admissible(split, study)
                and _design_cost(split, study) <= study.budget
            ):
                candidates.append(
                    DesignAlternative(
                        "balanced split-plot",
                        split,
                        "Keeps hard-to-change factors in whole plots and randomizes sub-plot settings within them.",
                        (
                            "Whole-plot factors use a separate error stratum in the analysis.",
                        ),
                        formula=formula,
                    )
                )
        fraction = _fraction_for(study)
        if fraction is not None:
            fraction_design = _replicate_and_randomize(fraction[0], 1, study.seed)
            if (
                _is_admissible(fraction_design, study)
                and _design_cost(fraction_design, study) <= study.budget
            ):
                candidates.append(
                    DesignAlternative(
                        "fractional factorial",
                        fraction_design,
                        "Uses half the four-factor factorial to stay within a smaller budget.",
                        (
                            "The listed AB/CD alias must be resolved before interpreting those interactions.",
                        ),
                        formula=formula,
                        aliases=fraction[1],
                    )
                )
        if formula is not None:
            n_runs = min(available_runs, max(model_parameters, 4))
            try:
                optimal = optimal_design(
                    grid[factors],
                    formula,
                    n_runs=n_runs,
                    criterion="D",
                    seed=study.seed,
                ).design
                optimal = _replicate_and_randomize(optimal, 1, study.seed)
                if (
                    _is_admissible(optimal, study)
                    and _design_cost(optimal, study) <= study.budget
                ):
                    candidates.append(
                        DesignAlternative(
                            "D-optimal candidate",
                            optimal,
                            "Chooses admissible runs that estimate the requested interaction model efficiently.",
                            (
                                "Optimality is conditional on the supplied candidate grid and formula.",
                            ),
                            formula=formula,
                            criterion="D",
                        )
                    )
            except ValueError:
                pass
    elif objective == "screening":
        if _all_two_level(study) and len(factors) >= 2:
            try:
                pb = plackett_burman(len(factors)).rename(
                    columns=dict(
                        zip([f"x{i + 1}" for i in range(len(factors))], factors)
                    )
                )
                pb = _natural_from_coded(pb, study)
                if (
                    _is_admissible(pb, study)
                    and len(pb) * study.run_cost <= study.budget
                ):
                    candidates.append(
                        DesignAlternative(
                            "Plackett-Burman",
                            pb,
                            "Screens many main effects with fewer runs.",
                            (
                                "Two-factor interactions are not separated by the screening design.",
                            ),
                            formula=" + ".join(factors),
                        )
                    )
            except ValueError:
                pass
            if len(factors) in {4, 6, 8, 12, 14, 18}:
                dsd = definitive_screening(len(factors)).rename(
                    columns=dict(
                        zip([f"x{i + 1}" for i in range(len(factors))], factors)
                    )
                )
                dsd = _natural_from_coded(dsd, study)
                if (
                    _is_admissible(dsd, study)
                    and len(dsd) * study.run_cost <= study.budget
                ):
                    candidates.append(
                        DesignAlternative(
                            "definitive screening",
                            dsd,
                            "Screens main effects while providing limited curvature information.",
                            ("Interactions are not the primary estimand.",),
                            formula=" + ".join(factors),
                        )
                    )
        if not candidates and len(grid) <= available_runs:
            fallback = _replicate_and_randomize(
                grid, max(1, available_runs // len(grid)), study.seed
            )
            if _design_cost(fallback, study) <= study.budget:
                candidates.append(
                    DesignAlternative(
                        "full factorial fallback",
                        fallback,
                        "The requested factor count has no built-in screening array; uses all admissible combinations.",
                        ("This is not a reduced screening design.",),
                        formula=formula,
                    )
                )
    else:
        numeric = all(spec.kind == "continuous" for spec in study.factors.values())
        if numeric and len(factors) >= 2:
            ccd = central_composite(len(factors), center=3, face=True)
            ccd = _natural_from_coded(
                ccd.rename(columns=dict(zip(ccd, factors))), study, use_limits=True
            )
            if _is_admissible(ccd, study) and _design_cost(ccd, study) <= study.budget:
                candidates.append(
                    DesignAlternative(
                        "face-centered central composite",
                        ccd,
                        "Adds center and axial points to estimate curvature inside the physical region.",
                        (
                            "Face-centered axial points do not explore beyond the working limits.",
                        ),
                        formula=formula,
                    )
                )
            if len(factors) >= 3:
                bbd = box_behnken(len(factors), center=3)
                bbd = _natural_from_coded(
                    bbd.rename(columns=dict(zip(bbd, factors))), study, use_limits=True
                )
                if (
                    _is_admissible(bbd, study)
                    and _design_cost(bbd, study) <= study.budget
                ):
                    candidates.append(
                        DesignAlternative(
                            "Box-Behnken",
                            bbd,
                            "Estimates quadratic response surfaces without corner combinations.",
                            ("It does not test the corners of the factor region.",),
                            formula=formula,
                        )
                    )
    if not candidates:
        raise ValueError("could not construct a feasible design for the study budget")
    return DesignComparison(study, tuple(candidates[:3]))


def _design_cost(design: pd.DataFrame, study: StudySpec) -> float:
    ordered = design.sort_values("run") if "run" in design else design
    cost = len(ordered) * study.run_cost
    for before, after in zip(
        ordered.iloc[:-1].to_dict("records"), ordered.iloc[1:].to_dict("records")
    ):
        for name, spec in study.factors.items():
            if before.get(name) != after.get(name):
                cost += spec.change_cost
    return float(cost)


def _metrics(
    design: pd.DataFrame, factor_cols: Sequence[str], formula: str | None
) -> tuple[
    int | None, int, float | None, float, float | None, float | None, float | None
]:
    if not factor_cols or formula is None:
        return None, 0, None, 0.0, None, None, None
    try:
        X = build_model_matrix(design, formula)[0].to_numpy(float)
    except (KeyError, ValueError):
        return None, 0, None, float("nan"), None, None, None
    residual_df = int(len(design) - np.linalg.matrix_rank(X))
    grouped = design.groupby(list(factor_cols), dropna=False, sort=False).size()
    pure_error_df = int((grouped - 1).clip(lower=0).sum())
    numeric = design[list(factor_cols)].select_dtypes("number")
    if numeric.shape[1] >= 2:
        corr = np.corrcoef(numeric.to_numpy(float), rowvar=False)
        np.fill_diagonal(corr, 0.0)
        max_corr = float(np.abs(corr).max())
    else:
        max_corr = 0.0
    sign, logdet = np.linalg.slogdet(X.T @ X)
    d_eff = float(np.exp(logdet / X.shape[1]) / len(X)) if sign > 0 else None
    a_criterion = i_criterion = g_efficiency = None
    try:
        region = design[list(factor_cols)].drop_duplicates().reset_index(drop=True)
        criteria = design_criteria(design, formula, region=region)
        a_criterion = float(criteria["a_criterion"])
        i_criterion = float(criteria["i_criterion"])
        g_efficiency = float(criteria["g_efficiency"])
    except (KeyError, ValueError, np.linalg.LinAlgError):
        pass
    return (
        residual_df,
        pure_error_df,
        d_eff,
        max_corr,
        a_criterion,
        i_criterion,
        g_efficiency,
    )


def _range_text(design: pd.DataFrame, factor_cols: Sequence[str]) -> str:
    parts = []
    for name in factor_cols:
        if pd.api.types.is_numeric_dtype(design[name]):
            parts.append(f"{name}={design[name].min():g}..{design[name].max():g}")
        else:
            parts.append(f"{name}={design[name].nunique()} levels")
    return ", ".join(parts)


def alias_extension(
    design: pd.DataFrame,
    columns: Sequence[str] | None = None,
    max_order: int = 2,
    budget: int | None = None,
) -> dict[str, Any]:
    """Report aliases before and after a single-factor or full fold-over.

    ``budget`` is an optional maximum number of total runs. The returned
    report includes the initial, added and total run counts.
    """
    check_dataframe("design", design)
    if max_order < 1:
        raise ValueError("max_order must be >= 1")
    if budget is not None:
        check_int("budget", budget, len(design))
    factor_cols = [c for c in design.columns if c not in _METADATA_COLUMNS]
    initial = _alias_groups(design[factor_cols], max_order)
    extended = foldover(design[factor_cols], columns=columns)
    after = _alias_groups(extended.drop(columns="block"), max_order)
    return {
        "initial": initial,
        "extended": after,
        "separated": [group for group in initial if group not in after],
        "remaining": after,
        "initial_runs": len(design),
        "added_runs": len(extended) - len(design),
        "total_runs": len(extended),
        "within_budget": budget is None or len(extended) <= budget,
        "explanation": (
            "Separated groups identify effects distinguished by the extension; "
            "remaining groups still require more runs or a narrower model."
        ),
        "design": extended,
    }


def _alias_groups(design: pd.DataFrame, max_order: int) -> list[tuple[str, ...]]:
    groups: dict[tuple[int, ...], list[str]] = {}
    names = list(design.columns)
    if not np.isin(design.to_numpy(), [-1, 1]).all():
        raise ValueError("alias reports require coded -1/+1 factors")
    for order in range(1, min(max_order, len(names)) + 1):
        for combo in itertools.combinations(names, order):
            key = tuple(np.prod([design[name].to_numpy(int) for name in combo], axis=0))
            groups.setdefault(key, []).append(":".join(combo))
    return [tuple(values) for values in groups.values() if len(values) > 1]


def partially_crossed(
    levels: Mapping[str, Sequence[Any]],
    allowed: Sequence[Mapping[str, Any]],
    replicates: int = 1,
    seed: int | None = None,
) -> pd.DataFrame:
    """Randomized run sheet for an explicitly allowed partial cross.

    Each mapping in ``allowed`` may specify a complete or partial combination.
    A row is retained when it matches at least one mapping. This makes
    combinations prohibited by the process explicit rather than accidental.
    """
    check_int("replicates", replicates, 1)
    base = full_factorial(levels)
    if not allowed:
        raise ValueError("allowed must contain at least one combination")
    mask = pd.Series(False, index=base.index)
    for combination in allowed:
        unknown = set(combination) - set(base.columns)
        if unknown:
            raise KeyError(sorted(unknown)[0])
        matches = pd.Series(True, index=base.index)
        for name, value in combination.items():
            matches &= base[name].eq(value)
        mask |= matches
    selected = base.loc[mask].reset_index(drop=True)
    if selected.empty:
        raise ValueError("allowed combinations do not match any factor levels")
    return _replicate_and_randomize(selected, replicates, seed)


def nested_design(
    parent: Mapping[str, Sequence[Any]],
    nested: Mapping[str, Mapping[Any, Sequence[Any]]],
    replicates: int = 1,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a balanced design with child levels nested in one parent.

    ``nested`` maps each child factor to a mapping from the sole parent level
    to the child levels available there. A child level may therefore be reused
    at different parents without being treated as the same experimental unit.
    """
    check_int("replicates", replicates, 1)
    if len(parent) != 1:
        raise ValueError("nested_design currently supports exactly one parent factor")
    if not nested:
        raise ValueError("nested must contain at least one child factor")
    parent_name, parent_levels = next(iter(parent.items()))
    rows: list[dict[str, Any]] = []
    for parent_level in parent_levels:
        child_levels: dict[str, Sequence[Any]] = {}
        for child_name, by_parent in nested.items():
            if parent_level not in by_parent:
                raise KeyError(
                    f"no levels for {child_name!r} at parent {parent_level!r}"
                )
            child_levels[child_name] = by_parent[parent_level]
        child = full_factorial(child_levels)
        for record in child.to_dict("records"):
            rows.append({parent_name: parent_level, **record})
    return _replicate_and_randomize(pd.DataFrame(rows), replicates, seed)


def mixture_process_design(
    mixture: pd.DataFrame,
    process: Mapping[str, Sequence[Any]],
    replicates: int = 1,
    seed: int | None = None,
) -> pd.DataFrame:
    """Cross mixture formulations with process-factor settings.

    The mixture table must already satisfy its component constraints. The
    function checks that rows are numeric and sum to one before crossing them
    with the process factorial.
    """
    check_dataframe("mixture", mixture)
    check_int("replicates", replicates, 1)
    if mixture.empty or not all(
        pd.api.types.is_numeric_dtype(t) for t in mixture.dtypes
    ):
        raise ValueError("mixture must be a non-empty numeric DataFrame")
    if not np.allclose(mixture.sum(axis=1), 1.0):
        raise ValueError("mixture rows must sum to one")
    process_design = full_factorial(process)
    left = mixture.reset_index(drop=True).assign(__key=1)
    right = process_design.assign(__key=1)
    crossed = left.merge(right, on="__key", how="inner").drop(columns="__key")
    return _replicate_and_randomize(crossed, replicates, seed)


def assign_batches(
    design: pd.DataFrame, batch_size: int, seed: int | None = None
) -> pd.DataFrame:
    """Attach reproducible batch identifiers to a run sheet.

    Rows are shuffled before batching when ``seed`` is provided. Existing run
    numbers are replaced with the resulting execution order.
    """
    check_dataframe("design", design)
    check_int("batch_size", batch_size, 1)
    if "batch" in design.columns:
        raise ValueError("design already has a 'batch' column")
    out = design.copy()
    out = out.iloc[np.random.default_rng(seed).permutation(len(out))].reset_index(
        drop=True
    )
    if "run" in out:
        out = out.drop(columns="run")
    out.insert(0, "run", np.arange(1, len(out) + 1))
    out["batch"] = (np.arange(len(out)) // batch_size) + 1
    return out


def save_design_csv(design: pd.DataFrame, path: str | Path) -> Path:
    """Export a generated run sheet to CSV."""
    check_dataframe("design", design)
    target = Path(path)
    design.to_csv(target, index=False)
    return target
