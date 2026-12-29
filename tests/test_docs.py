"""Run every ```python code block in the documentation.

Blocks on one page share a namespace and run in order, like cells in a notebook.
Use a ```text fence for code that must not run.
"""

import pathlib
import re

import matplotlib
import pytest

matplotlib.use("Agg")

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"
PAGES = sorted(DOCS.glob("*.md")) + sorted((DOCS / "cases").glob("*.md"))
FENCE = re.compile(r"^```python[^\n]*\n(.*?)^```", re.S | re.M)


def _blocks(path: pathlib.Path):
    return FENCE.findall(path.read_text(encoding="utf-8"))


def test_docs_exist():
    assert DOCS.is_dir() and PAGES
    names = {p.name for p in PAGES}
    assert {"index.md", "design.md", "analysis.md", "power.md"} <= names


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(DOCS).as_posix())
def test_python_blocks_run(page, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # pages may write files such as images
    namespace = {"__name__": "__docs__"}
    for i, code in enumerate(_blocks(page), start=1):
        try:
            exec(compile(code, f"{page.name}[block {i}]", "exec"), namespace)
        except Exception as exc:  # noqa: BLE001 - report which block failed
            pytest.fail(f"{page.name}, block {i} failed: {exc!r}\n\n{code}")
    capsys.readouterr()


def test_every_guide_page_has_runnable_examples():
    for page in PAGES:
        if page.name == "development.md" or page == DOCS / "cases" / "index.md":
            continue
        assert _blocks(page), f"{page.name} has no python examples"


def test_api_pages_reference_real_modules():
    import importlib

    for page in (DOCS / "api").glob("*.md"):
        for mod in re.findall(r"^::: ([\w.]+)", page.read_text(encoding="utf-8"), re.M):
            parts = mod.split(".")
            obj = importlib.import_module(parts[0])
            for i, p in enumerate(parts[1:], start=1):
                try:  # a submodule must be imported before it can be an attribute
                    obj = importlib.import_module(".".join(parts[: i + 1]))
                except ModuleNotFoundError:
                    obj = getattr(obj, p)  # a function such as doe4all.summary
