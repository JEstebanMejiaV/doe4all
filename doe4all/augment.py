"""Design augmentation: fold-over, center and axial points, optimal additions."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from doe4all._formula import build_model_matrix
from doe4all._validate import check_dataframe, check_int
from doe4all.optimal import _check_criterion, _exchange, _objective


def _check_coded(design: pd.DataFrame) -> None:
    check_dataframe("design", design)
    if design.empty or not np.isin(design.to_numpy(), [-1, 1]).all():
        raise ValueError("design must be non-empty and coded with -1/+1")


def foldover(
    design: pd.DataFrame, columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Append a fold-over of a two-level coded design.

    With ``columns=None`` all signs are reversed (full fold-over, which de-aliases
    main effects from two-factor interactions in a resolution III design). With
    ``columns`` only those factors are reversed (single-factor fold-over). The
    result has a ``block`` column: 1 for the original runs, 2 for the fold-over.
    """
    _check_coded(design)
    if "block" in design.columns:
        raise ValueError("design already has a 'block' column")
    cols = list(design.columns) if columns is None else list(columns)
    for c in cols:
        if c not in design.columns:
            raise KeyError(c)
    if not cols:
        raise ValueError("columns must not be empty")
    folded = design.copy()
    folded[cols] = -folded[cols]
    out = pd.concat([design, folded], ignore_index=True)
    out["block"] = np.repeat([1, 2], len(design))
    return out


def add_center_points(design: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    """Append ``n`` center points (all factors at 0) to a numeric coded design."""
    check_dataframe("design", design)
    check_int("n", n, 1)
    if not all(pd.api.types.is_numeric_dtype(t) for t in design.dtypes):
        raise ValueError("all design columns must be numeric")
    centers = pd.DataFrame(np.zeros((n, design.shape[1])), columns=design.columns)
    return pd.concat([design.astype(float), centers], ignore_index=True)


def add_axial_points(
    design: pd.DataFrame,
    alpha: float | str = "rotatable",
    face: bool = False,
    center: int = 0,
) -> pd.DataFrame:
    """Turn a two-level factorial (or fraction) into a central composite design.

    Appends ``2k`` axial points at ``+/- alpha`` (rows in factor order, low then
    high) and ``center`` center points. ``alpha="rotatable"`` uses the fourth root
    of the number of factorial runs, and ``face=True`` places axial points on the
    faces of the cube (``alpha=1``).
    """
    _check_coded(design)
    check_int("center", center, 0)
    k = design.shape[1]
    if face:
        a = 1.0
    elif alpha == "rotatable":
        a = float(len(design) ** 0.25)
    else:
        a = float(alpha)
        if a <= 0:
            raise ValueError("alpha must be positive")
    axial = np.zeros((2 * k, k))
    for i in range(k):
        axial[2 * i, i], axial[2 * i + 1, i] = -a, a
    rows = np.vstack([design.to_numpy(float), axial, np.zeros((center, k))])
    return pd.DataFrame(rows, columns=design.columns)


def augment_d_optimal(
    existing: pd.DataFrame,
    candidates: pd.DataFrame,
    formula: str,
    n_add: int,
    criterion: str = "D",
) -> pd.DataFrame:
    """Add ``n_add`` runs from ``candidates`` to an existing design.

    The additions are chosen greedily and then refined by exchange so that the
    combined design is optimal for ``criterion`` (``"D"``, ``"A"``, ``"I"`` or
    ``"G"``). The existing runs come first in the result. This supports
    sequential experimentation: run, analyze, then add the most informative runs.
    """
    check_dataframe("existing", existing)
    check_dataframe("candidates", candidates)
    check_int("n_add", n_add, 1)
    crit = _check_criterion(criterion)
    cols = list(existing.columns)
    missing = [c for c in cols if c not in candidates.columns]
    if missing:
        raise KeyError(missing[0])
    cand = candidates[cols].reset_index(drop=True)
    Xe = build_model_matrix(existing, formula)[0]
    Xc = build_model_matrix(cand, formula)[0].reindex(
        columns=Xe.columns, fill_value=0.0
    )
    Xe, Xc = Xe.to_numpy(float), Xc.to_numpy(float)
    p = Xc.shape[1]
    sigma = Xc.T @ Xc / len(Xc)
    m_fixed = Xe.T @ Xe
    ridge = 1e-6 * max(np.trace(m_fixed) / p, 1.0)
    outer = np.einsum("ni,nj->nij", Xc, Xc)
    M = m_fixed + ridge * np.eye(p)
    chosen: list[int] = []
    for _ in range(n_add):
        vals = _objective(M[None] + outer, crit, Xc, sigma)
        j = int(np.argmin(vals))
        chosen.append(j)
        M = M + outer[j]
    idx, _ = _exchange(Xc, np.array(chosen), crit, sigma, m_fixed=m_fixed, ridge=ridge)
    added = cand.iloc[idx].reset_index(drop=True)
    return pd.concat([existing, added], ignore_index=True)
