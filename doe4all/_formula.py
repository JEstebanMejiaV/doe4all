"""Minimal model formula parser and model matrix builder.

Supported syntax: ``A + B + A:B + A*B + I(A**2) - 1``. ``A*B`` expands to
``A + B + A:B``. The intercept is included unless ``- 1`` or ``+ 0`` appears.
"""

from __future__ import annotations

import itertools
import re
from typing import Iterable

import numpy as np
import pandas as pd

_I_RE = re.compile(r"^I\(\s*([A-Za-z_]\w*)\s*\*\*\s*(\d+)\s*\)$")
_NAME_RE = re.compile(r"^[A-Za-z_]\w*$")


def _split_terms(formula: str) -> list[tuple[int, str]]:
    """Split on top-level + and - and return (sign, token) pairs."""
    out, depth, cur, sign = [], 0, "", 1
    for ch in formula:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth == 0 and ch in "+-" and not cur.endswith("*"):
            if cur.strip():
                out.append((sign, cur.strip()))
            cur, sign = "", (1 if ch == "+" else -1)
        else:
            cur += ch
    if cur.strip():
        out.append((sign, cur.strip()))
    return out


def _check_factor(tok: str) -> str:
    tok = tok.strip()
    if not (_NAME_RE.match(tok) or _I_RE.match(tok)):
        raise ValueError(f"invalid formula term {tok!r}")
    return tok


def parse_formula(formula: str) -> tuple[list[tuple[str, ...]], bool]:
    """Return (terms, intercept). Each term is a tuple of factor tokens."""
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError("formula must be a non-empty string")
    terms: list[tuple[str, ...]] = []
    intercept = True
    for sign, tok in _split_terms(formula):
        if tok in ("1", "0"):
            if (tok == "0" and sign == 1) or (tok == "1" and sign == -1):
                intercept = False
            continue
        if sign == -1:
            raise ValueError(f"cannot remove term {tok!r}; only '- 1' is supported")
        star = re.compile(r"(?<!\*)\*(?!\*)")
        if star.search(tok):
            parts = [_check_factor(p) for p in star.split(tok)]
            for r in range(1, len(parts) + 1):
                for combo in itertools.combinations(parts, r):
                    if combo not in terms:
                        terms.append(combo)
        else:
            single = tuple(_check_factor(p) for p in tok.split(":"))
            if single not in terms:
                terms.append(single)
    terms.sort(key=len)
    return terms, intercept


def term_name(term: tuple[str, ...]) -> str:
    return ":".join(term)


def _factor_columns(
    data: pd.DataFrame, token: str, categorical: set[str], coding: str = "treatment"
) -> list[tuple[str, np.ndarray]]:
    m = _I_RE.match(token)
    if m:
        var, power = m.group(1), int(m.group(2))
        if var not in data.columns:
            raise KeyError(var)
        return [(token, data[var].to_numpy(float) ** power)]
    if token not in data.columns:
        raise KeyError(token)
    col = data[token]
    if token in categorical or not pd.api.types.is_numeric_dtype(col):
        levels = sorted(col.dropna().unique(), key=lambda v: str(v))
        if coding == "sum":
            last = (col == levels[-1]).to_numpy(float)
            return [
                (f"{token}[{lv}]", (col == lv).to_numpy(float) - last)
                for lv in levels[:-1]
            ]
        return [(f"{token}[{lv}]", (col == lv).to_numpy(float)) for lv in levels[1:]]
    return [(token, col.to_numpy(float))]


def build_model_matrix(
    data: pd.DataFrame,
    formula: str,
    categorical: Iterable[str] = (),
    coding: str = "treatment",
) -> tuple[pd.DataFrame, list[str]]:
    """Build the model matrix. Returns (X, term_of_column)."""
    terms, intercept = parse_formula(formula)
    cat = set(categorical)
    cols: dict[str, np.ndarray] = {}
    owner: list[str] = []
    if intercept:
        cols["Intercept"] = np.ones(len(data))
        owner.append("Intercept")
    for term in terms:
        parts = [_factor_columns(data, tok, cat, coding) for tok in term]
        for combo in itertools.product(*parts):
            name = ":".join(n for n, _ in combo)
            vec = np.prod([v for _, v in combo], axis=0)
            cols[name] = vec
            owner.append(term_name(term))
    return pd.DataFrame(cols, index=data.index), owner
