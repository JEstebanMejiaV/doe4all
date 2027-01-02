# Release 0.11.1 gate report

Full_Gate results for the `release/0.11.1` branch. Result values: pass, fail-port, fail-baseline, skipped. Tasks 4.2 to 4.4 add their steps to this table.

Environment: Windows, Windows PowerShell 5.1, Anaconda Python 3.14, MkDocs 1.6.1, pandoc 3.8, nbconvert 7.17.1. Branch head when tested: `097537f`.

| Step | Command | Result | Date | Note |
| --- | --- | --- | --- | --- |
| pytest, default selection | `python -m pytest -q` | pass | 2027-01-01 | 875 passed, 25 skipped, exit 0, 417 s. The skips are 24 slow tests and 1 installed-wheel test (`tests/test_release.py:44`, publish workflow only). The output shows 35 warnings (`RuntimeWarning`, `UserWarning`) from runtime code. They are visible because the global warning filters were dropped in 3.3. None of them is an error. |
| pytest, slow tests | `$env:RUN_SLOW='1'; python -m pytest -q -m slow` | pass | 2027-01-01 | 24 passed, 876 deselected, exit 0, 338 s. Covers all 13 notebook executions (`tests/test_notebooks.py::test_notebook_executes`) and the slow simulations in `test_analysis.py`, `test_analysis_ext.py`, `test_design_power.py` and `test_mixture_msa_sim.py`. 10 visible `RuntimeWarning`s come from `doe4all/analysis.py:522` (divide by zero in `t = coef / std_err`). v0.11.0 hid them with its global `ignore::RuntimeWarning` filter. |
| MkDocs strict build | `python -m mkdocs build --strict` | pass | 2027-01-01 | Exit 0. It prints no MkDocs `WARNING` or `ERROR` lines and no nav, link or anchor warnings. See "MkDocs exit status" below. |

## Property checks from task 4.1

- **Property 2 (sequential pages reachable and inventoried): holds.** `sequential.md`, `api/sequential.md` and `examples/decision-rules.md` each appear once in the `mkdocs.yml` nav. Each is listed in `engineering-records/docs-consolidation-inventory.md` and is built to `site/<page>/index.html`. The strict build exits 0.
- **Property 4 (generated notebooks match sources): holds.** The default pytest run includes the source/output synchronization checks in `tests/test_notebooks.py`, and they pass. The slow run executes all 13 notebooks.

## MkDocs exit status

Task 3.2 reported that `mkdocs build --strict` exited 1. The only output was pandoc `Div ... unclosed ... closing implicitly` lines and the Material "MkDocs 2" end-of-life notice. MkDocs itself exits 0. The exit 1 came from Windows PowerShell 5.1:

- MkDocs writes the pandoc lines and the Material notice to stderr. If the command uses `2>&1` in Windows PowerShell 5.1, each stderr line becomes a `NativeCommandError` record. `$?` is then `False`, and the tool runner reports exit 1.
- Evidence on the port: `python -m mkdocs build --strict 2>&1 | Out-Null` gives `$LASTEXITCODE=0` and `$?=False`. Under `cmd /c "... >NUL 2>&1 & echo %ERRORLEVEL%"`, the same build gives `ERRORLEVEL=0`. A successful `git worktree add ... 2>&1` was also reported as exit 1 in the same shell.
- Baseline comparison: v0.11.0 was built in a temporary detached worktree (`git worktree add --detach $env:TEMP\d4a-v0110 v0.11.0`), which was removed afterward. The strict build exits 0 there too, with 200 pandoc `Div unclosed` lines and the same Material notice. The port prints 204 such lines. The line positions differ because the port's nav lists the notebooks in a different arrangement. The notebook files are identical to v0.11.0 (`git diff v0.11.0 HEAD -- docs/notebooks/*.ipynb` is empty). The pandoc lines are informational messages from notebook HTML conversion and do not affect `--strict`.
- Classification: pass on both the port and v0.11.0. Nothing is hidden or suppressed, and no change was made. Later gate steps should read `$LASTEXITCODE` or run through `cmd /c`, and should not rely on `$?` after `2>&1`.
