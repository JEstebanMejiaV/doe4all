"""Experimental design generators. All return pandas DataFrames."""

from __future__ import annotations

import itertools
import re
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def _rng(seed):
    return np.random.default_rng(seed)


def full_factorial(levels: Mapping[str, Sequence]) -> pd.DataFrame:
    """Full factorial design: every combination of factor levels."""
    if not levels:
        raise ValueError("levels must contain at least one factor")
    for name, lv in levels.items():
        if len(lv) < 1:
            raise ValueError(f"factor {name!r} has no levels")
    rows = itertools.product(*levels.values())
    return pd.DataFrame(list(rows), columns=list(levels))


def fractional_factorial(generators: str) -> pd.DataFrame:
    """Two-level fractional factorial in coded units (-1/+1).

    ``generators`` is a space separated string of words, e.g. ``"a b c abc"``
    (a 2^(4-1) design with D = ABC). Single letters are base factors; words
    with several letters are products of base factors.
    """
    words = generators.split()
    if not words or not all(re.fullmatch(r"[a-z]+", w) for w in words):
        raise ValueError("generators must be lowercase words, e.g. 'a b ab'")
    base = sorted({c for w in words if len(w) == 1 for c in w})
    if not base:
        raise ValueError("at least one single-letter base factor is required")
    for w in words:
        if not set(w) <= set(base):
            raise ValueError(f"word {w!r} uses letters that are not base factors")
    grid = np.array(list(itertools.product([-1, 1], repeat=len(base))))
    col = {b: grid[:, i] for i, b in enumerate(base)}
    data = {w: np.prod([col[c] for c in w], axis=0) for w in words}
    return pd.DataFrame(data)


def randomize(design: pd.DataFrame, seed: int | None = None, replicates: int = 1) -> pd.DataFrame:
    """Replicate and shuffle the run order; adds a ``run`` column."""
    if replicates < 1:
        raise ValueError("replicates must be >= 1")
    out = pd.concat([design] * replicates, ignore_index=True)
    out = out.sample(frac=1, random_state=_rng(seed)).reset_index(drop=True)
    out.insert(0, "run", np.arange(1, len(out) + 1))
    return out


def randomized_block(treatments: Sequence, n_blocks: int, seed: int | None = None) -> pd.DataFrame:
    """Randomized complete block design: each treatment once per block."""
    if n_blocks < 1 or len(treatments) < 2:
        raise ValueError("need n_blocks >= 1 and at least 2 treatments")
    rng = _rng(seed)
    rows = []
    for b in range(1, n_blocks + 1):
        for t in rng.permutation(np.array(treatments, dtype=object)):
            rows.append((b, t))
    return pd.DataFrame(rows, columns=["block", "treatment"])


def latin_square(treatments: Sequence, seed: int | None = None) -> pd.DataFrame:
    """Randomized Latin square; returns long format (row, col, treatment)."""
    n = len(treatments)
    if n < 2:
        raise ValueError("need at least 2 treatments")
    rng = _rng(seed)
    t = np.array(treatments, dtype=object)
    square = np.array([[t[(i + j) % n] for j in range(n)] for i in range(n)], dtype=object)
    square = square[rng.permutation(n)][:, rng.permutation(n)]
    return pd.DataFrame(
        [(i + 1, j + 1, square[i, j]) for i in range(n) for j in range(n)],
        columns=["row", "col", "treatment"],
    )


def central_composite(
    k: int, alpha: float | str = "rotatable", center: int = 1, face: bool = False
) -> pd.DataFrame:
    """Central composite design in coded units for ``k`` factors."""
    if k < 2:
        raise ValueError("k must be >= 2")
    if center < 0:
        raise ValueError("center must be >= 0")
    cube = np.array(list(itertools.product([-1.0, 1.0], repeat=k)))
    if face:
        a = 1.0
    elif alpha == "rotatable":
        a = float(len(cube) ** 0.25)
    else:
        a = float(alpha)
    axial = np.zeros((2 * k, k))
    for i in range(k):
        axial[2 * i, i] = -a
        axial[2 * i + 1, i] = a
    pts = np.vstack([cube, axial, np.zeros((center, k))])
    return pd.DataFrame(pts, columns=[f"x{i + 1}" for i in range(k)])


def box_behnken(k: int, center: int = 3) -> pd.DataFrame:
    """Box-Behnken design in coded units (k >= 3)."""
    if k < 3:
        raise ValueError("k must be >= 3")
    rows = []
    for i, j in itertools.combinations(range(k), 2):
        for a, b in itertools.product([-1.0, 1.0], repeat=2):
            r = np.zeros(k)
            r[i], r[j] = a, b
            rows.append(r)
    rows.extend(np.zeros(k) for _ in range(center))
    return pd.DataFrame(np.array(rows), columns=[f"x{i + 1}" for i in range(k)])
