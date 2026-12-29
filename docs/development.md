# Development

## Setup

```bash
git clone https://github.com/JEstebanMejiaV/doe4all
cd doe4all
pip install -e ".[plots]" pytest hypothesis pytest-xdist black isort mypy
pip install -e ".[docs]"        # only to build this site
```

## Tests

```bash
pytest                          # fast loop: 25 Hypothesis examples per property
pytest -n auto                  # in parallel (pytest-xdist)
pytest --runslow                # also the slow tests
HYPOTHESIS_PROFILE=ci RUN_SLOW=1 pytest -n auto   # what CI runs (100 examples)
```

Property tests use [Hypothesis](https://hypothesis.readthedocs.io). The `dev`
profile (default) runs 25 examples per property and the `ci` profile 100. Tests
marked `@pytest.mark.slow` are skipped unless `--runslow` or `RUN_SLOW` is set.

The Python examples in this documentation are run by `tests/test_docs.py`. Add
`text` instead of `python` to a code fence to show code that must not run.

## Style and types

```bash
black doe4all tests
isort --profile black doe4all tests
mypy
```

[pre-commit](https://pre-commit.com) runs the same checks: `pre-commit install`.

## Documentation

```bash
mkdocs serve                    # live preview
mkdocs build --strict           # what CI runs
```