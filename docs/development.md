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

Pull requests and the full workflow test every declared Python version. The full workflow
also runs on macOS, weekly and by manual dispatch. CI builds a source install and a wheel
in isolated environments, then verifies imports from the installed package rather than the
checkout.

The Python examples in this documentation are run by `tests/test_docs.py`. Add
`text` instead of `python` to a code fence to show code that must not run.

## Style and types

```bash
python tools/check_repository_hygiene.py
black doe4all tests tools/check_repository_hygiene.py
isort --profile black doe4all tests tools/check_repository_hygiene.py
mypy
```

[pre-commit](https://pre-commit.com) runs the same checks: `pre-commit install`.

## Documentation

```bash
mkdocs serve                    # live preview
mkdocs build --strict           # what CI runs
```

## Releasing

Releases are published to [PyPI](https://pypi.org/p/doe4all) by the `Publish` workflow
(`.github/workflows/publish.yml`) with
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/): GitHub proves to PyPI
which repository and workflow is uploading, so no password or token is stored anywhere.

### One-time setup (PyPI account owner)

1. Create accounts on [pypi.org](https://pypi.org) and [test.pypi.org](https://test.pypi.org)
   (they are separate) and enable two-factor authentication.
2. On each site, open *Account settings > Publishing* and add a **pending publisher**:
   project `doe4all`, owner `JEstebanMejiaV`, repository `doe4all`, workflow
   `publish.yml`, environment `pypi` (on pypi.org) or `testpypi` (on test.pypi.org).
3. In GitHub, *Settings > Environments*: create `testpypi` and `pypi`, and give `pypi` a
   required reviewer, so every upload to PyPI waits for a manual approval.
4. *Settings > Pages*: serve the `gh-pages` branch, so the documentation link on PyPI
   works.

### Each release

1. Bump the version in **both** `pyproject.toml` and `doe4all/__init__.py`, and check:

    ```bash
    python tools/check_version.py
    ```

2. Merge to `main` and wait for CI to pass (including the macOS job, which runs on `main`).
3. Rehearse: *Actions > Publish > Run workflow* on `main`, check the
   `Approve publishing this build to TestPyPI` box, and run the workflow. It builds, tests
   the built wheel and uploads to TestPyPI. Check the page and try
   `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ doe4all`.
4. Publish: create a GitHub Release whose tag is `v` plus the version (for example
   `v0.1.0`). The workflow checks that the tag matches, builds, tests, waits for the
   approval of the `pypi` environment and uploads.

A version number can be used only once on PyPI, even if the release is deleted later,
so always rehearse on TestPyPI first. If something is wrong after publishing, release
a new version (for example `0.1.1`); a broken release can be *yanked* on PyPI so that
installers skip it.

## Documentation deployment

The Docs workflow builds and validates the site on relevant pushes, but it does not deploy
from a push. To deploy, run it manually and select `Approve deployment of the built
documentation to GitHub Pages`. The `github-pages` environment remains the final repository
permission boundary and may also require configured environment reviewers.
