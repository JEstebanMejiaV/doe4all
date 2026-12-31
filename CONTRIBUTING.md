# Contributing to doe4all

Thanks for helping improve doe4all. The project is alpha software, so small, focused
changes with tests are especially useful.

## Before you start

- Search existing issues and pull requests before opening a new one.
- For a vulnerability, do not open a public issue. Follow [SECURITY.md](SECURITY.md).
- For a feature, describe the user problem, the proposed API and the statistical
  assumptions before implementing it.

## Development setup

```bash
git clone https://github.com/JEstebanMejiaV/doe4all.git
cd doe4all
pip install -e ".[plots]" pytest hypothesis pytest-xdist black isort mypy
pip install -e ".[docs]"        # only when building the documentation
pre-commit install               # optional, but recommended
```

The supported Python versions start at 3.10. Keep examples compatible with the
lowest supported version.

## Make a change

1. Create a focused branch from `main`.
2. Add or update a regression test for behavior you change.
3. Keep public examples runnable. Documentation Python fences are executed by CI.
4. Update the relevant guide, API page or changelog when the public behavior changes.
5. Run the checks below before opening a pull request.

## Validation

```bash
python tools/check_repository_hygiene.py
python -m pytest tests/ -q
python -m pytest tests/ --runslow -q
python -m black --check doe4all tests
python -m isort --check --profile black doe4all tests
python -m mypy
python -m mkdocs build --strict
```

When changing notebook sources, rebuild the generated notebooks:

```bash
python tools/notebooks/build.py
```

Do not commit local caches, virtual environments, generated site directories or build
artifacts. The repository hygiene check catches common cases.

## Pull requests

A pull request should include:

- a short explanation of the user problem and the chosen solution;
- tests that cover the requested behavior and important invalid inputs;
- documentation for new public APIs;
- compatibility notes when signatures or result formats change;
- the commands used for validation.

Keep unrelated formatting or refactoring out of the pull request. Reviewers should be
able to identify the statistical behavior from the diff.

## Releases

Release preparation is documented in
[`docs/development.md`](docs/development.md). Do not reuse a version already published
to PyPI. Update `pyproject.toml` and `doe4all/__init__.py` together, run the release
checks, rehearse on TestPyPI and publish through the trusted GitHub workflow.
