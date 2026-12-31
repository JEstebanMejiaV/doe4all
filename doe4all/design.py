"""Experimental design generators. All return pandas DataFrames."""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from doe4all import _tables
from doe4all._formula import build_model_matrix
from doe4all._validate import check_dataframe, check_int, check_positive

_DEFAULT_METADATA_COLUMNS = {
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


def _rng(seed):
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------
# Factorial designs
# --------------------------------------------------------------------------


def full_factorial(levels: Mapping[str, Sequence], replicates: int = 1) -> pd.DataFrame:
    """Full factorial design: every combination of factor levels.

    ``replicates`` repeats every combination that many times.
    """
    if not levels:
        raise ValueError("levels must contain at least one factor")
    check_int("replicates", replicates, 1)
    for name, lv in levels.items():
        if len(lv) < 1:
            raise ValueError(f"factor {name!r} has no levels")
    rows = list(itertools.product(*levels.values())) * replicates
    return pd.DataFrame(rows, columns=list(levels))


def randomized_factorial(
    levels: Mapping[str, Sequence],
    replicates: int = 1,
    seed: int | None = None,
) -> pd.DataFrame:
    """Randomized full factorial with labeled independent replicates.

    Every combination in ``levels`` appears ``replicates`` times. The
    ``replicate`` column identifies the planned independent run for each
    combination, and ``run`` records the randomized execution order.
    """
    check_int("replicates", replicates, 1)
    base = full_factorial(levels)
    out = pd.concat(
        [base.assign(replicate=i) for i in range(1, replicates + 1)],
        ignore_index=True,
    )
    out = out.iloc[_rng(seed).permutation(len(out))].reset_index(drop=True)
    out.insert(0, "run", np.arange(1, len(out) + 1))
    return out


def generalized_subset(
    levels: Mapping[str, Sequence], n_runs: int, seed: int | None = None
) -> pd.DataFrame:
    """Select a balanced subset from a mixed-level factorial grid.

    The selector minimizes level-count imbalance greedily. It is useful when a
    full mixed-level factorial does not fit the run budget; it is not a
    substitute for a model-specific optimal design.
    """
    if not levels:
        raise ValueError("levels must contain at least one factor")
    check_int("n_runs", n_runs, 1)
    base = full_factorial(levels)
    if n_runs >= len(base):
        return base.reset_index(drop=True)
    rng = _rng(seed)
    names = list(levels)
    targets = {name: n_runs / len(levels[name]) for name in names}
    remaining = np.arange(len(base))
    counts = {name: {value: 0 for value in levels[name]} for name in names}
    chosen: list[int] = []
    for _ in range(n_runs):
        scores = []
        for candidate in remaining:
            row = base.iloc[int(candidate)]
            score = 0.0
            for name in names:
                next_count = counts[name][row[name]] + 1
                score += (next_count - targets[name]) ** 2
                score += sum(
                    (count - targets[name]) ** 2
                    for value, count in counts[name].items()
                    if value != row[name]
                )
            scores.append(score)
        best = np.flatnonzero(np.isclose(scores, np.min(scores)))
        pick = int(best[rng.integers(len(best))])
        index = int(remaining[pick])
        row = base.iloc[index]
        chosen.append(index)
        for name in names:
            counts[name][row[name]] += 1
        remaining = np.delete(remaining, pick)
    return base.iloc[chosen].reset_index(drop=True)


def block_full_factorial(
    levels: Mapping[str, Sequence], n_blocks: int, seed: int | None = None
) -> pd.DataFrame:
    """Repeat a full factorial once per randomized complete block."""
    check_int("n_blocks", n_blocks, 1)
    base = full_factorial(levels)
    rng = _rng(seed)
    parts = []
    for block in rng.permutation(n_blocks) + 1:
        part = base.iloc[rng.permutation(len(base))].reset_index(drop=True).copy()
        part.insert(0, "block", int(block))
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "run", np.arange(1, len(out) + 1))
    return out


def _parse_generators(generators: str):
    """Return (base letters, {generated letter: word}, legacy words)."""
    if not isinstance(generators, str):
        raise TypeError("generators must be a string")
    tokens = generators.split()
    if not tokens:
        raise ValueError("generators must not be empty")
    base, gen, legacy = [], {}, []
    for tok in tokens:
        if re.fullmatch(r"[a-z]", tok):
            base.append(tok)
        elif re.fullmatch(r"[a-z]=[a-z]+", tok):
            g, w = tok.split("=")
            gen[g] = w
        elif re.fullmatch(r"[a-z]{2,}", tok):
            legacy.append(tok)
        else:
            raise ValueError(f"invalid generator word {tok!r}")
    if not base:
        raise ValueError("at least one single-letter base factor is required")
    base = sorted(set(base))
    for w in legacy + list(gen.values()):
        if not set(w) <= set(base):
            raise ValueError(f"word {w!r} uses letters that are not base factors")
    for g in gen:
        if g in base or any(g in w for w in gen.values()):
            raise ValueError(f"generated factor {g!r} must be a new letter")
    return base, gen, legacy

    if not isinstance(generators, str):
        raise TypeError("generators must be a string")
    tokens = generators.split()
    if not tokens:
        raise ValueError("generators must not be empty")
    base, gen, legacy = [], {}, []
    for tok in tokens:
        if re.fullmatch(r"[a-z]", tok):
            base.append(tok)
        elif re.fullmatch(r"[a-z]=[a-z]+", tok):
            g, w = tok.split("=")
            gen[g] = w
        elif re.fullmatch(r"[a-z]{2,}", tok):
            legacy.append(tok)
        else:
            raise ValueError(f"invalid generator word {tok!r}")
    if not base:
        raise ValueError("at least one single-letter base factor is required")
    base = sorted(set(base))
    for w in legacy + list(gen.values()):
        if not set(w) <= set(base):
            raise ValueError(f"word {w!r} uses letters that are not base factors")
    for g in gen:
        if g in base or any(g in w for w in gen.values()):
            raise ValueError(f"generated factor {g!r} must be a new letter")
    return base, gen, legacy


def fractional_factorial(generators: str) -> pd.DataFrame:
    """Two-level fractional factorial in coded units (-1/+1).

    ``generators`` is a space separated string. A single letter is a base
    factor. ``"d=abc"`` adds factor ``d`` generated by the product of base
    factors ``a``, ``b`` and ``c``. A bare multi-letter word such as ``"abc"``
    adds a column named after the word that holds that product.

    Example: ``"a b c d=abc"`` is a 2^(4-1) design with D = ABC.
    """
    base, gen, legacy = _parse_generators(generators)
    grid = np.array(list(itertools.product([-1, 1], repeat=len(base))))
    col = {b: grid[:, i] for i, b in enumerate(base)}
    data = {b: col[b] for b in base}
    for g, w in gen.items():
        data[g] = np.prod([col[c] for c in w], axis=0)
    for w in legacy:
        data[w] = np.prod([col[c] for c in w], axis=0)
    return pd.DataFrame(data)


def _defining_words(generators: str) -> tuple[list[str], list[frozenset]]:
    base, gen, legacy = _parse_generators(generators)
    if legacy:
        raise ValueError("resolution and aliasing require 'x=word' generators")
    if not gen:
        raise ValueError("a full factorial has no defining relation")
    letters = base + list(gen)
    basic = [frozenset(w) | {g} for g, w in gen.items()]
    words = set()
    for r in range(1, len(basic) + 1):
        for combo in itertools.combinations(basic, r):
            w: frozenset = frozenset()
            for c in combo:
                w = w ^ c
            words.add(w)
    return letters, sorted(words, key=lambda s: (len(s), sorted(s)))


def resolution(generators: str) -> int:
    """Resolution: length of the shortest word in the defining relation."""
    _, words = _defining_words(generators)
    return min(len(w) for w in words)


def alias_structure(generators: str, max_order: int = 2) -> dict[str, list[str]]:
    """Map each effect up to ``max_order`` to the effects it is aliased with.

    The identity is written ``"I"``. Effects are sorted lowercase letters.
    """
    check_int("max_order", max_order, 1)
    letters, words = _defining_words(generators)
    out: dict[str, list[str]] = {}
    for r in range(1, max_order + 1):
        for combo in itertools.combinations(sorted(letters), r):
            eff = frozenset(combo)
            aliases = {eff ^ w for w in words}
            out["".join(combo)] = sorted(("".join(sorted(a)) or "I") for a in aliases)
    return out


# --------------------------------------------------------------------------
# Screening designs
# --------------------------------------------------------------------------


def _factor_names(k: int) -> list[str]:
    return [f"x{i + 1}" for i in range(k)]


def plackett_burman(k: int) -> pd.DataFrame:
    """Plackett-Burman screening design for ``k`` factors in coded units."""
    check_int("k", k, 1)
    max_k = max(_tables.PB_RUN_SIZES) - 1
    if k > max_k:
        raise ValueError(f"k must be <= {max_k} for Plackett-Burman designs")
    n = next(s for s in _tables.PB_RUN_SIZES if s >= k + 1)
    mat = _tables.plackett_burman_matrix(n)[:, :k]
    return pd.DataFrame(mat, columns=_factor_names(k))


def taguchi(name: str) -> pd.DataFrame:
    """Taguchi orthogonal array: ``L4``, ``L8``, ``L9``, ``L12`` or ``L16``.

    Two-level arrays use levels 1 and 2; ``L9`` uses levels 1, 2 and 3.
    """
    key = str(name).upper()
    if key == "L9":
        ga, gb = np.meshgrid(range(3), range(3), indexing="ij")
        a, b = ga.ravel(), gb.ravel()
        cols = np.column_stack([a, b, (a + b) % 3, (a + 2 * b) % 3]) + 1
    elif key in {"L4", "L8", "L12", "L16"}:
        n = int(key[1:])
        mat = _tables.plackett_burman_matrix(n)
        cols = np.where(mat == 1, 1, 2)
    else:
        raise ValueError(f"unknown Taguchi array {name!r}; use L4, L8, L9, L12 or L16")
    return pd.DataFrame(cols, columns=[f"c{i + 1}" for i in range(cols.shape[1])])


def definitive_screening(k: int) -> pd.DataFrame:
    """Definitive screening design with ``2k + 1`` runs in coded units.

    Built from a Paley conference matrix, so ``k`` must be an even number for
    which a conference matrix of order ``k`` exists (4, 6, 8, 12, 14, 18, ...).
    """
    check_int("k", k, 1)
    if k not in _tables.CONFERENCE_ORDERS:
        raise ValueError(
            f"k={k} is not supported; supported values: {_tables.CONFERENCE_ORDERS}"
        )
    c = _tables.conference_matrix(k)
    mat = np.vstack([c, -c, np.zeros((1, k), dtype=int)])
    return pd.DataFrame(mat, columns=_factor_names(k))


# --------------------------------------------------------------------------
# Blocked and restricted randomization designs
# --------------------------------------------------------------------------


def randomized_block(
    treatments: Sequence, n_blocks: int, seed: int | None = None
) -> pd.DataFrame:
    """Randomized complete block design: each treatment once per block."""
    check_int("n_blocks", n_blocks, 1)
    if len(treatments) < 2:
        raise ValueError("treatments must contain at least 2 items")
    rng = _rng(seed)
    rows = []
    for b in range(1, n_blocks + 1):
        for t in rng.permutation(np.array(treatments, dtype=object)):
            rows.append((b, t))
    return pd.DataFrame(rows, columns=["block", "treatment"])


def _latin_long(square, labels) -> pd.DataFrame:
    n = len(labels)
    return pd.DataFrame(
        [(i + 1, j + 1, labels[square[i][j]]) for i in range(n) for j in range(n)],
        columns=["row", "col", "treatment"],
    )


def latin_square(treatments: Sequence, seed: int | None = None) -> pd.DataFrame:
    """Randomized Latin square; returns long format (row, col, treatment)."""
    n = len(treatments)
    if n < 2:
        raise ValueError("treatments must contain at least 2 items")
    rng = _rng(seed)
    sq = np.array([[(i + j) % n for j in range(n)] for i in range(n)])
    sq = sq[rng.permutation(n)][:, rng.permutation(n)]
    labels = np.empty(n, dtype=object)
    labels[:] = list(treatments)
    labels = labels[rng.permutation(n)]
    return _latin_long(sq, labels)


def _orthogonal_pair(n: int):
    if n in (2, 6):
        raise ValueError(f"no Graeco-Latin square exists for order {n}")
    if n == 4:
        m = _tables.GF4_MUL
        l1 = [[i ^ j for j in range(4)] for i in range(4)]
        l2 = [[i ^ m[2][j] for j in range(4)] for i in range(4)]
        return l1, l2
    if _tables.is_prime(n):
        l1 = [[(i + j) % n for j in range(n)] for i in range(n)]
        l2 = [[(i + 2 * j) % n for j in range(n)] for i in range(n)]
        return l1, l2
    raise ValueError(f"Graeco-Latin squares of order {n} are not supported")


def graeco_latin(a: Sequence, b: Sequence, seed: int | None = None) -> pd.DataFrame:
    """Graeco-Latin square for two equal-size treatment sets (orders 3, 4, 5, 7, ...)."""
    n = len(a)
    if len(b) != n:
        raise ValueError("a and b must have the same length")
    l1, l2 = _orthogonal_pair(n)
    rng = _rng(seed)
    rp, cp = rng.permutation(n), rng.permutation(n)
    la = np.empty(n, dtype=object)
    la[:] = list(a)
    lb = np.empty(n, dtype=object)
    lb[:] = list(b)
    rows = []
    for i in range(n):
        for j in range(n):
            ii, jj = rp[i], cp[j]
            rows.append((i + 1, j + 1, la[l1[ii][jj]], lb[l2[ii][jj]]))
    return pd.DataFrame(rows, columns=["row", "col", "treatment_a", "treatment_b"])


def bibd(
    treatments: Sequence, block_size: int, seed: int | None = None
) -> pd.DataFrame:
    """Balanced incomplete block design (long format ``block``, ``treatment``).

    Uses a catalog of known designs and falls back to all ``block_size``
    subsets (a complete BIBD) when that gives at most 200 blocks.
    """
    v = len(treatments)
    k = check_int("block_size", block_size, 2)
    if k >= v:
        raise ValueError("block_size must be smaller than the number of treatments")
    blocks: list = _tables.BIBD_CATALOG.get((v, k)) or []
    if not blocks:
        if math.comb(v, k) > 200:
            raise ValueError(
                f"no balanced incomplete block design available for v={v}, k={k}"
            )
        blocks = list(itertools.combinations(range(v), k))
    rng = _rng(seed)
    perm = rng.permutation(v)
    order = rng.permutation(len(blocks))
    rows = []
    for new_id, bi in enumerate(order, start=1):
        for t in rng.permutation([perm[x] for x in blocks[bi]]):
            rows.append((new_id, treatments[int(t)]))
    return pd.DataFrame(rows, columns=["block", "treatment"])


def confound_blocks(design: pd.DataFrame, confound: str) -> pd.DataFrame:
    """Assign a two-level coded design to two blocks, confounding ``confound``.

    ``confound`` is a ``":"`` separated list of column names (``"A:B:C"``) or a
    string of single-letter column names (``"abc"``).
    """
    check_dataframe("design", design)
    names = (
        confound.split(":")
        if ":" in confound
        else ([confound] if confound in design.columns else list(confound))
    )
    for n in names:
        if n not in design.columns:
            raise KeyError(n)
    contrast = np.prod([design[n].to_numpy() for n in names], axis=0)
    out = design.copy()
    out["block"] = np.where(contrast == 1, 1, 2)
    return out


def split_plot(
    whole: Mapping[str, Sequence],
    sub: Mapping[str, Sequence],
    replicates: int = 1,
    seed: int | None = None,
) -> pd.DataFrame:
    """Split-plot design with a ``whole_plot`` identifier column.

    Whole-plot factors are constant within each whole plot. Whole plots and
    the runs within them are randomized.
    """
    if not whole or not sub:
        raise ValueError("whole and sub must each contain at least one factor")
    check_int("replicates", replicates, 1)
    rng = _rng(seed)
    wp = full_factorial(whole, replicates)
    wp = wp.iloc[rng.permutation(len(wp))].reset_index(drop=True)
    sp = full_factorial(sub)
    parts = []
    for i, row in wp.iterrows():
        part = sp.iloc[rng.permutation(len(sp))].reset_index(drop=True)
        for name in whole:
            part.insert(0, name, row[name])
        part.insert(0, "whole_plot", i + 1)
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    cols = ["whole_plot", *whole, *sub]
    return out[cols]


# --------------------------------------------------------------------------
# Response surface, mixture and space-filling designs
# --------------------------------------------------------------------------


def central_composite(
    k: int, alpha: float | str = "rotatable", center: int = 1, face: bool = False
) -> pd.DataFrame:
    """Central composite design in coded units for ``k`` factors."""
    check_int("k", k, 2)
    check_int("center", center, 0)
    cube = np.array(list(itertools.product([-1.0, 1.0], repeat=k)))
    if face:
        a = 1.0
    elif alpha == "rotatable":
        a = float(len(cube) ** 0.25)
    else:
        a = check_positive("alpha", alpha)
    axial = np.zeros((2 * k, k))
    for i in range(k):
        axial[2 * i, i] = -a
        axial[2 * i + 1, i] = a
    pts = np.vstack([cube, axial, np.zeros((center, k))])
    return pd.DataFrame(pts, columns=_factor_names(k))


def repeat_center(design: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    """Append repeated center points to a numeric coded design."""
    check_dataframe("design", design)
    check_int("n", n, 1)
    if not all(pd.api.types.is_numeric_dtype(t) for t in design.dtypes):
        raise ValueError("all design columns must be numeric")
    centers = pd.DataFrame(np.zeros((n, design.shape[1])), columns=design.columns)
    return pd.concat([design.astype(float), centers], ignore_index=True)


def blocked_central_composite(
    k: int, n_blocks: int = 2, center: int = 3, seed: int | None = None
) -> pd.DataFrame:
    """Create a central composite design with randomized block labels."""
    check_int("n_blocks", n_blocks, 1)
    design = central_composite(k, center=center)
    rng = _rng(seed)
    out = design.iloc[rng.permutation(len(design))].reset_index(drop=True)
    out.insert(0, "block", (np.arange(len(out)) % n_blocks) + 1)
    out.insert(0, "run", np.arange(1, len(out) + 1))
    return out


def box_behnken(k: int, center: int = 3) -> pd.DataFrame:
    """Box-Behnken design in coded units (k >= 3)."""
    check_int("k", k, 3)
    check_int("center", center, 0)
    rows = []
    for i, j in itertools.combinations(range(k), 2):
        for a, b in itertools.product([-1.0, 1.0], repeat=2):
            r = np.zeros(k)
            r[i], r[j] = a, b
            rows.append(r)
    rows.extend(np.zeros(k) for _ in range(center))
    return pd.DataFrame(np.array(rows), columns=_factor_names(k))


def simplex_lattice(q: int, degree: int) -> pd.DataFrame:
    """Simplex-lattice mixture design {q, degree}; rows sum to 1."""
    check_int("q", q, 2)
    check_int("degree", degree, 1)
    rows = []
    for c in itertools.product(range(degree + 1), repeat=q):
        if sum(c) == degree:
            rows.append([x / degree for x in c])
    return pd.DataFrame(rows, columns=[f"x{i + 1}" for i in range(q)])


def simplex_centroid(q: int) -> pd.DataFrame:
    """Simplex-centroid mixture design with 2^q - 1 runs; rows sum to 1."""
    check_int("q", q, 2)
    rows = []
    for r in range(1, q + 1):
        for subset in itertools.combinations(range(q), r):
            row = [0.0] * q
            for i in subset:
                row[i] = 1.0 / r
            rows.append(row)
    return pd.DataFrame(rows, columns=[f"x{i + 1}" for i in range(q)])


def latin_hypercube(n: int, k: int, seed: int | None = None) -> pd.DataFrame:
    """Latin hypercube sample of ``n`` points in ``k`` factors on [0, 1)."""
    check_int("n", n, 1)
    check_int("k", k, 1)
    rng = _rng(seed)
    cols = [(rng.permutation(n) + rng.random(n)) / n for _ in range(k)]
    return pd.DataFrame(np.column_stack(cols), columns=_factor_names(k))


def supersaturated_design(
    k: int, n_runs: int, seed: int | None = None, n_candidates: int = 2000
) -> pd.DataFrame:
    """Generate a two-level screening design with fewer runs than parameters.

    Supersaturated designs cannot estimate all main effects. The generator
    searches random coded matrices for balanced columns with small pairwise
    correlations and returns the best matrix found.
    """
    check_int("k", k, 2)
    check_int("n_runs", n_runs, 2)
    check_int("n_candidates", n_candidates, 1)
    if k < n_runs:
        raise ValueError("k must be >= n_runs for a supersaturated design")
    rng = _rng(seed)
    best = None
    best_score = np.inf
    for _ in range(n_candidates):
        matrix = rng.choice([-1, 1], size=(n_runs, k))
        if n_runs > 2 and np.any(np.abs(matrix.sum(axis=0)) == n_runs):
            continue
        corr = matrix.T @ matrix
        np.fill_diagonal(corr, 0)
        score = float(np.abs(corr).sum() + np.abs(matrix.sum(axis=0)).sum())
        if score < best_score:
            best_score, best = score, matrix.copy()
            if score == 0:
                break
    if best is None:
        raise ValueError("could not construct a balanced supersaturated design")
    return pd.DataFrame(best, columns=_factor_names(k))


@dataclass(frozen=True, eq=False)
class DOptimalResult:
    design: pd.DataFrame
    d_efficiency: float
    log_det: float

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.doptimal_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def _d_efficiency(X: np.ndarray) -> float:
    n, p = X.shape
    sign, logdet = np.linalg.slogdet(X.T @ X)
    if sign <= 0:
        return 0.0
    return float(np.exp(logdet / p) / n)


def d_optimal(
    candidates: pd.DataFrame,
    formula: str,
    n_runs: int,
    seed: int | None = None,
    n_starts: int = 10,
) -> DOptimalResult:
    """D-optimal design chosen from ``candidates`` with a vectorized exchange.

    See :func:`doe4all.optimal.optimal_design` for the A, I and G criteria.
    """
    from doe4all.optimal import optimal_design

    res = optimal_design(
        candidates, formula, n_runs, criterion="D", seed=seed, n_starts=n_starts
    )
    return DOptimalResult(res.design, res.d_efficiency, res.log_det)


# --------------------------------------------------------------------------
# Randomization, evaluation and coding
# --------------------------------------------------------------------------


def randomize(
    design: pd.DataFrame, seed: int | None = None, replicates: int = 1
) -> pd.DataFrame:
    """Replicate and shuffle the run order; adds a ``run`` column starting at 1."""
    check_dataframe("design", design)
    check_int("replicates", replicates, 1)
    out = pd.concat([design] * replicates, ignore_index=True)
    out = out.iloc[_rng(seed).permutation(len(out))].reset_index(drop=True)
    out.insert(0, "run", np.arange(1, len(out) + 1))
    return out


@dataclass(frozen=True)
class DesignReport:
    n_runs: int
    max_abs_correlation: float
    d_efficiency: float | None

    def summary(self, digits: int = 4) -> str:
        """Readable text summary of this result (``str(result)`` is the same)."""
        from doe4all import _summaries

        return _summaries.report_summary(self, digits)

    def __str__(self) -> str:
        return self.summary()


def evaluate_design(
    design: pd.DataFrame,
    formula: str | None = None,
    exclude: Sequence[str] | None = None,
) -> DesignReport:
    """Run count, largest absolute column correlation and D-efficiency.

    Without ``formula`` the efficiency is computed for an intercept plus main
    effects model. Known run-sheet metadata such as ``run`` and ``replicate``
    are excluded from the default numeric-factor diagnostics. Pass ``exclude``
    to add project-specific identifiers, or supply an explicit ``formula``.
    """
    check_dataframe("design", design)
    excluded = set(_DEFAULT_METADATA_COLUMNS if exclude is None else exclude)
    num = design.select_dtypes("number").drop(
        columns=[c for c in design.columns if c in excluded], errors="ignore"
    )
    keep = num.loc[:, num.nunique() > 1]
    if keep.shape[1] >= 2:
        corr = np.corrcoef(keep.to_numpy(float), rowvar=False)
        np.fill_diagonal(corr, 0.0)
        max_corr = float(np.abs(corr).max())
    else:
        max_corr = 0.0
    f = formula or " + ".join(num.columns)
    eff = None
    if f:
        X = build_model_matrix(design, f)[0].to_numpy(float)
        if X.shape[0] >= X.shape[1]:
            eff = _d_efficiency(X)
    return DesignReport(len(design), max_corr, eff)


def _check_ranges(design, ranges):
    for name, (lo, hi) in ranges.items():
        if name not in design.columns:
            raise KeyError(name)
        if not lo < hi:
            raise ValueError(f"range for {name!r} must have low < high")


def decode(
    design: pd.DataFrame, ranges: Mapping[str, tuple[float, float]]
) -> pd.DataFrame:
    """Convert coded units (-1, +1) to natural units using ``ranges``."""
    check_dataframe("design", design)
    _check_ranges(design, ranges)
    out = design.copy()
    for name, (lo, hi) in ranges.items():
        out[name] = lo + (design[name].astype(float) + 1.0) / 2.0 * (hi - lo)
    return out


def scale_samples(
    samples: pd.DataFrame, bounds: Mapping[str, tuple[float, float]]
) -> pd.DataFrame:
    """Scale unit-hypercube columns to natural factor bounds."""
    check_dataframe("samples", samples)
    _check_ranges(samples, bounds)
    out = samples.copy()
    for name, (lo, hi) in bounds.items():
        if not pd.api.types.is_numeric_dtype(out[name]):
            raise ValueError(f"sample column {name!r} must be numeric")
        if ((out[name] < 0) | (out[name] > 1)).any():
            raise ValueError("samples must be inside the unit hypercube [0, 1]")
        out[name] = lo + out[name].astype(float) * (hi - lo)
    return out


def encode(
    design: pd.DataFrame, ranges: Mapping[str, tuple[float, float]]
) -> pd.DataFrame:
    """Convert natural units to coded units (-1, +1) using ``ranges``."""
    check_dataframe("design", design)
    _check_ranges(design, ranges)
    out = design.copy()
    for name, (lo, hi) in ranges.items():
        out[name] = 2.0 * (design[name].astype(float) - lo) / (hi - lo) - 1.0
    return out
