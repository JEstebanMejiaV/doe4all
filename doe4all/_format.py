"""Plain-text formatting of tables and key-value blocks for ``summary()`` output."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd


def _cell(value: Any, column: Any, digits: int) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if np.isnan(v):
            return ""
        if np.isinf(v):
            return "inf" if v > 0 else "-inf"
        if str(column).startswith("p_value") or str(column) == "p":
            return "<0.0001" if v < 1e-4 else f"{v:.4f}"
        return f"{v:.{digits}g}"
    return str(value)


def format_table(df: pd.DataFrame, digits: int = 4, index: bool = True) -> str:
    """Format a DataFrame as an aligned text table.

    Numbers use ``digits`` significant digits, p-values show four decimals (or
    ``<0.0001``), and missing values are left blank. Columns are right-aligned
    and the row labels left-aligned.
    """
    cols = [str(c) for c in df.columns]
    labels = [str(i) for i in df.index] if index else []
    cells = [
        [_cell(df.iloc[r, c], df.columns[c], digits) for c in range(df.shape[1])]
        for r in range(df.shape[0])
    ]
    label_w = max([len(s) for s in labels] + [0])
    widths = [
        max([len(cols[c])] + [len(row[c]) for row in cells]) for c in range(len(cols))
    ]
    pad = " " * label_w if index else ""
    head = (pad + "  " if index else "") + "  ".join(
        c.rjust(w) for c, w in zip(cols, widths)
    )
    lines = [head.rstrip()] if cols else []
    for r, row in enumerate(cells):
        body = "  ".join(v.rjust(w) for v, w in zip(row, widths))
        lines.append((labels[r].ljust(label_w) + "  " + body) if index else body)
    return "\n".join(lines)


def key_values(pairs: Iterable[tuple[str, Any]], digits: int = 4) -> str:
    """Format ``(label, value)`` pairs as an aligned block."""
    items = [(k, _cell(v, k, digits)) for k, v in pairs]
    w = max([len(k) for k, _ in items] + [0])
    return "\n".join(f"{k.ljust(w)}  {v or 'n/a'}" for k, v in items)


def section(title: str, *blocks: str) -> str:
    """A title underlined with ``=``, followed by blank-line separated blocks."""
    out = [title, "=" * len(title)]
    for b in blocks:
        if b:
            out += ["", b]
    return "\n".join(out)


def summary(obj: Any, digits: int = 4) -> str:
    """Readable text for a result object, DataFrame or Series.

    Result objects that define ``summary()`` are formatted by it. A DataFrame or
    Series is printed as an aligned table.
    """
    if isinstance(obj, pd.Series):
        obj = obj.to_frame(obj.name if obj.name is not None else "value")
    if isinstance(obj, pd.DataFrame):
        return format_table(obj, digits)
    method = getattr(obj, "summary", None)
    if callable(method):
        return str(method(digits))
    return str(obj)
