"""Build the case-study notebooks: convert sources to .ipynb and execute them.

The sources in ``tools/notebooks/src`` use the "percent" text format::

    # %% [markdown]
    # Markdown text, one comment line per line.

    # %%
    code = "runs as a cell"

Each source becomes ``docs/notebooks/<name>.ipynb`` with its outputs (text, tables
and figures) stored in the file, so the notebook can be read on GitHub or in the
documentation site without running anything.

Usage::

    python tools/notebooks/build.py            # build every notebook
    python tools/notebooks/build.py 03 07      # only those whose name starts with 03 or 07
    python tools/notebooks/build.py --no-execute
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys

import nbformat
from nbclient import NotebookClient

if sys.platform == "win32":  # the default Windows event loop is not supported by pyzmq
    import asyncio
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                r"'asyncio\.(WindowsSelectorEventLoopPolicy|set_event_loop_policy)'"
                r" is deprecated and slated for removal in Python 3\.16"
            ),
            category=DeprecationWarning,
        )
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "tools" / "notebooks" / "src"
OUT = ROOT / "docs" / "notebooks"
MARKER = re.compile(r"^# %%(?P<md>\s*\[markdown\])?\s*$")


def parse(text: str) -> list[tuple[str, str]]:
    """Split percent-format text into ``(kind, source)`` cells."""
    cells: list[tuple[str, list[str]]] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        m = MARKER.match(line)
        if m:
            cells.append(("markdown" if m.group("md") else "code", []))
        elif cells:
            cells[-1][1].append(line)
    out = []
    for kind, lines in cells:
        if kind == "markdown":
            lines = [re.sub(r"^# ?", "", ln) for ln in lines]
        source = "\n".join(lines).strip("\n")
        if source.strip():
            out.append((kind, source))
    return out


def to_notebook(name: str, cells: list[tuple[str, str]]) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}
    for i, (kind, source) in enumerate(cells):
        cell = (
            nbformat.v4.new_markdown_cell(source)
            if kind == "markdown"
            else nbformat.v4.new_code_cell(source)
        )
        cell["id"] = f"{name[:2]}-{i:03d}"  # stable ids keep diffs small
        nb.cells.append(cell)
    return nb


def build(path: pathlib.Path, execute: bool) -> pathlib.Path:
    cells = parse(path.read_text(encoding="utf-8"))
    nb = to_notebook(path.stem, cells)
    OUT.mkdir(parents=True, exist_ok=True)
    if execute:
        os.environ["PYTHONPATH"] = (
            str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
        )
        os.environ["PYTHONIOENCODING"] = "utf-8"  # keep non-ASCII output intact
        os.environ.setdefault("MPLBACKEND", "module://matplotlib_inline.backend_inline")
        client = NotebookClient(
            nb,
            timeout=900,
            kernel_name="python3",
            resources={"metadata": {"path": str(OUT)}},
            record_timing=False,
        )
        client.execute()
    nbformat.validate(nb)
    target = OUT / f"{path.stem}.ipynb"
    nbformat.write(nb, target)
    return target


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prefix", nargs="*", help="only build sources starting with these")
    ap.add_argument("--no-execute", action="store_true", help="write without outputs")
    args = ap.parse_args(argv)
    sources = sorted(SRC.glob("*.py"))
    if args.prefix:
        sources = [s for s in sources if any(s.stem.startswith(p) for p in args.prefix)]
    if not sources:
        print("no notebook sources found")
        return 1
    for s in sources:
        print(f"building {s.stem} ...", flush=True)
        print("  ->", build(s, execute=not args.no_execute).relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
