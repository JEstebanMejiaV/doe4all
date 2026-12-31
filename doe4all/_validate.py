"""Argument checking helpers. Messages always name the offending argument."""

from __future__ import annotations

import math
import numbers
from typing import Iterable

import pandas as pd


def check_int(name: str, value, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


def check_open_unit(name: str, value) -> float:
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if not 0.0 < float(value) < 1.0:
        raise ValueError(f"{name} must be in the open interval (0, 1), got {value}")
    return float(value)


def check_positive(name: str, value) -> float:
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(float(value)) or not float(value) > 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return float(value)


def check_dataframe(name: str, value) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise TypeError(
            f"{name} must be a pandas DataFrame, got {type(value).__name__}"
        )
    return value


def require_columns(data: pd.DataFrame, columns: Iterable[str]) -> None:
    for c in columns:
        if c not in data.columns:
            raise KeyError(c)
