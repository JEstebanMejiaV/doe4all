# Release 0.11.1 gate report

Full_Gate results for the `release/0.11.1` branch. Result values: pass, fail-port, fail-baseline, skipped. Tasks 4.1 to 4.3 added their steps to this table. Task 4.4 added the sections "Overall verdict" to "Remaining warnings and open items" at the end.

Environment: Windows, Windows PowerShell 5.1, Anaconda Python 3.14, MkDocs 1.6.1, pandoc 3.8, nbconvert 7.17.1. Branch head when tested: `097537f` (task 4.1) and `c95ba92` (task 4.2). Tools for 4.2: Black 26.5.1, isort 5.13.2, mypy 2.5.0, Poetry 2.5.4.

| Step | Command | Result | Date | Note |
| --- | --- | --- | --- | --- |
| pytest, default selection | `python -m pytest -q` | pass | 2027-01-01 | 875 passed, 25 skipped, exit 0, 417 s. The skips are 24 slow tests and 1 installed-wheel test (`tests/test_release.py:44`, publish workflow only). The output shows 35 warnings (`RuntimeWarning`, `UserWarning`) from runtime code. They are visible because the global warning filters were dropped in 3.3. None of them is an error. |
| pytest, slow tests | `$env:RUN_SLOW='1'; python -m pytest -q -m slow` | pass | 2027-01-01 | 24 passed, 876 deselected, exit 0, 338 s. Covers all 13 notebook executions (`tests/test_notebooks.py::test_notebook_executes`) and the slow simulations in `test_analysis.py`, `test_analysis_ext.py`, `test_design_power.py` and `test_mixture_msa_sim.py`. 10 visible `RuntimeWarning`s come from `doe4all/analysis.py:522` (divide by zero in `t = coef / std_err`). v0.11.0 hid them with its global `ignore::RuntimeWarning` filter. |
| MkDocs strict build | `python -m mkdocs build --strict` | pass | 2027-01-01 | Exit 0. It prints no MkDocs `WARNING` or `ERROR` lines and no nav, link or anchor warnings. See "MkDocs exit status" below. |
| Black, CI scope | `python -m black --check doe4all tests tools/*.py` | pass | 2027-01-01 | Exit 0, 133 files unchanged. Black 26.5.1. Command as in `ci.yml`, `ci-full.yml` and `quality-validation.md`. Branch head `c95ba92`. |
| isort, CI scope | `python -m isort --check --profile black doe4all tests tools/*.py` | pass | 2027-01-01 | Exit 0. isort 5.13.2. `tools/*.py` means the eight top-level `tools/` scripts (see "Formatter scope" below). |
| Black, whole tree | `python -m black --check .` | fail-baseline | 2027-01-01 | Exit 123. Only `tools/notebooks/src/*.py` fails: 11 sources cannot be parsed because of the `%matplotlib inline` cell magic, and `11-strength-training.py` would be reformatted. v0.11.0 gives the same result. Outside the CI scope. No change. |
| isort, whole tree | `python -m isort --check-only .` | fail-baseline | 2027-01-01 | Exit 1. 572 errors are in the git-ignored `.cache/` directory (local vendored copies of third-party code). The remaining two are `tools/notebooks/src/12-personal-quickstart.py` and `13-reporting-12-runs.py`, which fail the same way at v0.11.0. Outside the CI scope. No change. |
| mypy | `python -m mypy` (config `files = ["doe4all"]`); also `python -m mypy doe4all` | pass | 2027-01-01 | Both exit 0: "Success: no issues found in 53 source files". mypy 2.5.0. |
| Poetry lock | `poetry check --lock` | pass | 2027-01-01 | Exit 0. Poetry 2.5.4. The output shows `[tool.poetry.*]` deprecation warnings, which v0.11.0 also shows. The port adds one more warning, "License classifiers are deprecated", because it brings over the `License ::` classifier. These are warnings only. |
| Architecture check | `python tools/check_architecture.py` | pass | 2027-01-01 | Exit 0. "no new cycles, boundary violations, or duplicate paths". |
| Dependency hygiene | `python tools/check_dependency_hygiene.py` | pass | 2027-01-01 | Exit 0. |
| Release state | `python tools/check_release_state.py` | pass | 2027-01-01 | Exit 0. "current 0.11.1, previous 0.11.0". |
| Repository hygiene | `python tools/check_repository_hygiene.py` | pass | 2027-01-01 | Exit 0. "no local artifacts are tracked". |
| Version | `python tools/check_version.py` | pass | 2027-01-01 | Exit 0. "version 0.11.1 is consistent". |
| Build | `python -m build --outdir %TEMP%\d4a-dist-43` | pass | 2027-01-01 | Exit 0. Built `doe4all-0.11.1.tar.gz` and `doe4all-0.11.1-py3-none-any.whl` in a fresh directory outside the repository. Branch head `5748519`. |
| twine check | `python -m twine check --strict <dist>\*` | pass | 2027-01-01 | Exit 0. Wheel and sdist PASSED. Check only, nothing uploaded. |
| Dependency hygiene, dist | `python tools/check_dependency_hygiene.py --dist <dist>` | pass | 2027-01-01 | Exit 0. |
| Installed package | `python tools/check_installed_package.py` (isolated venv, cwd in %TEMP%) | pass | 2027-01-01 | Exit 0. Imports from the venv `site-packages`. Wheel installed with `[plots,docs]` plus pytest, hypothesis, pytest-xdist, nbformat, nbclient, ipykernel, as in `publish.yml`. |
| Installed version | `python -c "import doe4all; print(doe4all.__version__)"` | pass | 2027-01-01 | Exit 0. Prints `0.11.1`. |
| Installed-wheel tests | `DOE4ALL_EXPECT_INSTALLED=1 python -m pytest --import-mode=importlib -p no:cacheprovider -n auto -q <repo>/tests` | pass | 2027-01-01 | Exit 0. 875 passed, 25 skipped (24 slow, 1 no Excel writer), 12 warnings, 128 s. The installed-wheel test ran. |

The table rows above were appended as tasks 4.1 to 4.3 ran; `tools/check_installed_package.py` ran in task 4.3. Each exit code was read as `%ERRORLEVEL%` through `cmd /c`, not through `$?`.

Artifact SHA-256 (task 4.3):

- `doe4all-0.11.1-py3-none-any.whl`: `71EC0FDE8A3170EE40DD3FC6D7282A69665DE610E3CEAA835FA211266B9E2EF7` (284352 bytes)
- `doe4all-0.11.1.tar.gz`: `FF315E56370A81C583181401AA445AFB5F6F0172390F5ED4AF905E685DB5E9B3` (255611 bytes)

`git check-ignore` confirms `dist` and `.venv` are ignored. Exit codes were read through `cmd /c`. The temporary venv and dist directory were removed afterward.

## Formatter scope

- CI runs Black and isort only on `doe4all tests tools/*.py`. The lint job in `ci.yml` and `ci-full.yml` runs on `ubuntu-latest` with the default bash shell. There, `tools/*.py` expands to the top-level scripts only. It does not match `tools/notebooks/build.py` or `tools/notebooks/src/*.py`. `docs/engineering/quality-validation.md` documents the same command.
- Notebook sources are percent-format scripts with IPython cell magics, so Black cannot parse most of them. Task 3.5 reported the isort findings in sources 12 and 13. They fail the same way at v0.11.0, which was checked in a temporary detached worktree (`git worktree add --detach $env:TEMP\d4a-v0110-42 v0.11.0`, removed afterward). `git diff v0.11.0 HEAD -- tools/notebooks/src` is empty, so the port did not cause them. Reformatting the sources would change the generated notebooks, so they were left alone.
- `tools/notebooks/build.py`, which the port changed, passes `black --check` and `isort --check-only` when checked directly.
- The git-ignored `.cache/` directory is a local working directory. isort does not skip git-ignored paths by default, so `isort .` checks it. CI never sees it.

## Property checks from task 4.1

- **Property 2 (sequential pages reachable and inventoried): holds.** `sequential.md`, `api/sequential.md` and `examples/decision-rules.md` each appear once in the `mkdocs.yml` nav. Each is listed in `engineering-records/docs-consolidation-inventory.md` and is built to `site/<page>/index.html`. The strict build exits 0.
- **Property 4 (generated notebooks match sources): holds.** The default pytest run includes the source/output synchronization checks in `tests/test_notebooks.py`, and they pass. The slow run executes all 13 notebooks.

## MkDocs exit status

Task 3.2 reported that `mkdocs build --strict` exited 1. The only output was pandoc `Div ... unclosed ... closing implicitly` lines and the Material "MkDocs 2" end-of-life notice. MkDocs itself exits 0. The exit 1 came from Windows PowerShell 5.1:

- MkDocs writes the pandoc lines and the Material notice to stderr. If the command uses `2>&1` in Windows PowerShell 5.1, each stderr line becomes a `NativeCommandError` record. `$?` is then `False`, and the tool runner reports exit 1.
- Evidence on the port: `python -m mkdocs build --strict 2>&1 | Out-Null` gives `$LASTEXITCODE=0` and `$?=False`. Under `cmd /c "... >NUL 2>&1 & echo %ERRORLEVEL%"`, the same build gives `ERRORLEVEL=0`. A successful `git worktree add ... 2>&1` was also reported as exit 1 in the same shell.
- Baseline comparison: v0.11.0 was built in a temporary detached worktree (`git worktree add --detach $env:TEMP\d4a-v0110 v0.11.0`), which was removed afterward. The strict build exits 0 there too, with 200 pandoc `Div unclosed` lines and the same Material notice. The port prints 204 such lines. The line positions differ because the port's nav lists the notebooks in a different arrangement. The notebook files are identical to v0.11.0 (`git diff v0.11.0 HEAD -- docs/notebooks/*.ipynb` is empty). The pandoc lines are informational messages from notebook HTML conversion and do not affect `--strict`.
- Classification: pass on both the port and v0.11.0. Nothing is hidden or suppressed, and no change was made. Later gate steps should read `$LASTEXITCODE` or run through `cmd /c`, and should not rely on `$?` after `2>&1`.

## Overall verdict

**Pass.** Every step in the table is `pass` or `fail-baseline`. No step is `fail-port` or `skipped`, and no fix commit was needed after the port.

- Steps run: 21. Pass: 19. fail-baseline: 2 (whole-tree Black and whole-tree isort). fail-port: 0. skipped: 0.
- The two fail-baseline rows are outside the CI scope. CI runs Black and isort on `doe4all tests tools/*.py` only, and both pass on that scope.
- Gate date: 2027-01-01 (system date of the test machine, see "Release date").

## Baseline comparison

| Finding | Port | v0.11.0 | Class | Action |
| --- | --- | --- | --- | --- |
| `black --check .` fails on `tools/notebooks/src/*.py` (IPython cell magic not parseable, one file would be reformatted) | fails | fails, same result | fail-baseline | Recorded, unchanged. `git diff v0.11.0 HEAD -- tools/notebooks/src` is empty. |
| `isort --check-only .` reports errors in `.cache/` and in notebook sources 12 and 13 | fails | fails, same result | fail-baseline | Recorded, unchanged. `.cache/` is git-ignored and local. |
| `mkdocs build --strict` reported as exit 1 in task 3.2 | exit 0 | exit 0 | not a failure | Windows PowerShell 5.1 `2>&1` artifact. See "MkDocs exit status". |

No failure exists on the port that is absent at v0.11.0. The baseline worktrees were detached, temporary and removed afterward. No step was re-run for task 4.4, because no step result changed after the 4.1 to 4.3 runs. Head `b93a202` only adds records to this report.

## Remaining warnings and open items

- **Newly visible runtime warnings.** The port drops v0.11.0's global `ignore::RuntimeWarning` and confidence-interval `UserWarning` filters, as `docs/engineering/quality-validation.md` requires. Warnings are now shown, and none is turned into an error. The default run shows 35 warnings, the slow run shows 10 `RuntimeWarning`s from `doe4all/analysis.py:522` (divide by zero in `t = coef / std_err`), and the installed-wheel run shows 12. The runtime is unchanged from v0.11.0, so these conditions already occurred there and were hidden. Follow-up for a runtime release, not this patch: decide whether the `analysis.py:522` case should be handled or warned about explicitly.
- **Poetry deprecation warnings.** `poetry check --lock` prints `[tool.poetry.*]` deprecation warnings, as at v0.11.0, plus "License classifiers are deprecated" from the ported `License ::` classifier. Warnings only.
- **Skipped tests.** The default run skips 24 slow tests (run separately and passing) and 1 installed-wheel test (ran and passed in the installed-wheel step).
- **Excluded tests.** The port leaves out tests that assert runtime changes. See "Task 3.4: tests" in `release-0-11-1-port-notes.md`. Those changes stay on `chore/engineering-docs-and-quality`.
- **`assign_variants` docstring.** The v0.11.0 docstring still claims row-order invariance, but the function is row-position based. The docs in this patch state the real behavior. The runtime was not edited.
- **PowerShell 5.1.** Exit codes must be read through `$LASTEXITCODE` or `cmd /c`, not `$?` after `2>&1`.

## Maintainer confirmations needed

- **Release date.** `2027-01-01` is the system date of the test machine, not a confirmed release date. It appears in `CHANGELOG.md` (`[0.11.1] - 2027-01-01`), `CITATION.cff` (`date-released`) and this report. The 0.11.0 entry carries the same date. The Maintainer must confirm or correct it in both files before tagging. `tools/check_release_state.py` requires a dated `[0.11.1]` section and a `date-released` value, so a change must keep both in sync.
- **Support policy.** `SECURITY.md` and `docs/engineering/release-state.md` now support the `0.11.x` line and mark `0.10.x` and older as unsupported (previously `0.10.x` was supported and 0.11.0 was a preview). This is a policy decision made during the port. The Maintainer should confirm it before merge.
- **Publishing.** Nothing was tagged, pushed, uploaded or published by this gate. The artifacts were built outside the repository and checked only.
