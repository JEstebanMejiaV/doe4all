"""Checks on the case-study notebooks in ``docs/notebooks``.

* Each notebook is generated from a plain-text source in ``tools/notebooks/src``; the two
  must agree, otherwise someone edited one and forgot to rebuild.
* The stored notebooks carry their outputs and figures and contain no errors.
* (slow) Each notebook still executes from start to finish with the current library.
"""

import importlib.util
import pathlib
import re
import sys

import matplotlib
import pytest

matplotlib.use("Agg")

nbformat = pytest.importorskip("nbformat")

ROOT = pathlib.Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "docs" / "notebooks"
SRC_DIR = ROOT / "tools" / "notebooks" / "src"
NOTEBOOKS = sorted(NB_DIR.glob("*.ipynb"))
SOURCES = sorted(SRC_DIR.glob("*.py"))


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        "nb_build", ROOT / "tools" / "notebooks" / "build.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["nb_build"] = module
    spec.loader.exec_module(module)
    return module


def _read(path):
    return nbformat.read(path, as_version=4)


def test_notebook_inventory_matches_sources_index_and_navigation():
    expected = [p.with_suffix(".ipynb").name for p in SOURCES]
    index = (NB_DIR / "index.md").read_text(encoding="utf-8")
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert expected
    assert [p.name for p in NOTEBOOKS] == expected
    assert sorted(re.findall(r"\]\(([^()/]+\.ipynb)\)", index)) == expected
    assert sorted(re.findall(r"notebooks/([^/\s]+\.ipynb)", nav)) == expected


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.stem)
def test_notebook_matches_its_source(path):
    builder = _load_builder()
    expected = builder.parse(path.read_text(encoding="utf-8"))
    nb = _read(NB_DIR / f"{path.stem}.ipynb")
    actual = [(c.cell_type, c.source.strip("\n")) for c in nb.cells]
    assert actual == expected, "rebuild with: python tools/notebooks/build.py"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_has_context_outputs_and_figures(path):
    nb = _read(path)
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == "code"]
    markdown = [c for c in nb.cells if c.cell_type == "markdown"]
    errors = [o for c in code for o in c.outputs if o.output_type == "error"]
    figures = [o for c in code for o in c.outputs if "image/png" in o.get("data", {})]
    with_output = [c for c in code if c.outputs]
    words = sum(len(c.source.split()) for c in markdown)

    assert not errors, f"error output stored in {path.name}"
    assert len(figures) >= 3, "every notebook shows its plots"
    assert len(with_output) >= len(code) - 2, "outputs of the cells are stored"
    assert (
        words >= 900
    ), "every notebook explains the context and how to read the results"
    first = markdown[0].source
    assert first.startswith("# Case ") and "Question" in first and "Methods" in first


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_has_no_broken_text(path):
    text = path.read_text(encoding="utf-8")
    assert (
        "\ufffd" not in text and "\u2593" not in text
    )  # replacement or mis-decoded characters


@pytest.mark.slow
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_executes(path, tmp_path, monkeypatch):
    pytest.importorskip("ipykernel")
    nbclient = pytest.importorskip("nbclient")
    if sys.platform == "win32":
        import asyncio

        if sys.version_info >= (3, 14):
            with pytest.warns(
                DeprecationWarning,
                match=r"asyncio\.(WindowsSelectorEventLoopPolicy|set_event_loop_policy)",
            ):
                asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        else:
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    nb = _read(path)
    client = nbclient.NotebookClient(
        nb,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(tmp_path)}},
    )
    client.execute()  # raises CellExecutionError on any failing cell
    errors = [
        o
        for c in nb.cells
        if c.cell_type == "code"
        for o in c.outputs
        if o.output_type == "error"
    ]
    assert not errors
