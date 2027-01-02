# Release 0.11.1 port notes

Working notes for the `release/0.11.1` patch. The patch ports documentation, tooling, workflow and test-hygiene work. Runtime behavior under `doe4all/` stays as in v0.11.0, except for the `__version__` value.

## Base

- Base commit: `4d0841a24c4bb2067a17238b2a11a350a2125f01` (v0.11.0).
- Why 4d0841a and not `origin/release/0.11.0`: `refs/heads/release/0.11.0` no longer exists on the remote. The local tracking ref `b75451d890043c1321ff56874a586c9f92391986` is stale.
- `git diff b75451d 4d0841a` is empty, so both commits have identical trees.
- Branch: `release/0.11.1`, created from the base above.

## Snapshot (source) commits

Source branch: `chore/engineering-docs-and-quality` (based on v0.10.0, 76eaedb).

| Commit | Spec | Subject |
| --- | --- | --- |
| `e891279608672f2e9dc3a9de2cee922afc526206` | engineering-documentation-agents | chore(engineering): implement engineering-documentation-agents spec |
| `7a19f612516394f8727830890866926e78ae22bf` | docs-consolidation | docs: consolidate documentation into Personal, Professional and Advanced paths |

## Category rules

- **copy**: only the snapshot changed the path since v0.10.0 (`git diff --name-status v0.10.0 v0.11.0` does not list it). Take it with `git checkout <commit> -- <path>`.
- **merge**: both v0.11.0 and the snapshot changed the path, or design.md lists it for hand merge. Start from v0.11.0 and apply the snapshot structure.
- **exclude**: runtime files, or tests that assert a Runtime_Change. The path stays as in v0.11.0.

Initial categories come from `git diff --name-status v0.10.0 v0.11.0` compared with the paths in the two snapshot commits. Decisions are filled in during tasks 3.1 to 3.6.

## Path table

### Commit e891279 (engineering)

| Path | Category | Decision | Reason |
| --- | --- | --- | --- |
| `.github/workflows/ci.yml`, `ci-full.yml`, `docs.yml`, `publish.yml` | copy | copied from 7a19f61 (3.1); wording check against v0.11.0 runtime pending (3.2) | Not touched by v0.11.0. |
| `.gitignore`, `CONTRIBUTING.md`, `SECURITY.md` | copy | copied from 7a19f61 (3.1); wording check against v0.11.0 runtime pending (3.2) | Not touched by v0.11.0. `SECURITY.md` also gets the 0.11.1 bump (3.5). |
| `CITATION.cff` | merge | pending (3.5) | Touched by both. Version and date-released set for 0.11.1. |
| `pyproject.toml` | merge | tooling ported in 3.3 (version stays 0.11.0); version bump pending (3.5) | Touched by both. Version bump. Check dependency groups before deciding on `poetry.lock`. |
| `poetry.lock` | copy | taken from 7a19f61 in 3.3 because the dev group gained `coverage` | Keep v0.11.0 unless the ported `pyproject.toml` changes dependency groups. |
| `docs/api/report.md` | copy | copied from 7a19f61 (3.1); wording check against v0.11.0 runtime pending (3.2) | Not touched by v0.11.0. Check wording against v0.11.0 runtime. |
| `docs/engineering/**` (api-boundary-validation, api-matrix, architecture-boundaries, dependency-security, performance-and-resource-behavior, quality-validation, release-state, repository-map, warnings-and-failures, decisions/) | copy | copied from 7a19f61 (3.1); wording fixes pending (3.2), release-state.md pending (3.5) | New files. Correct any text that presents a Runtime_Change as current behavior (3.2). `release-state.md` is updated for 0.11.1 (3.5). |
| `tools/check_architecture.py`, `check_dependency_hygiene.py`, `check_installed_package.py`, `check_release_state.py`, `check_repository_hygiene.py` | copy | copied from 7a19f61 (3.1); `check_release_state.py` update pending (3.5) | Not touched by v0.11.0. `check_release_state.py` is updated for 0.11.1 (3.5). |
| `tools/notebooks/build.py` | merge | done (3.3): targeted warning filter ported; see "Task 3.3" | design.md lists it for hand merge. v0.11.0 did not change it, so a plain checkout may suffice. Verify sequential notebooks still build. |
| `doe4all/_validate.py`, `analysis.py`, `cases.py`, `design.py`, `report.py`, `reporting.py` | exclude | pending | Runtime changes. Stay as in v0.11.0. |
| `doe4all/ab.py`, `doe4all/inference.py` | exclude | pending | Runtime changes. Both were also changed by v0.11.0. Stay as in v0.11.0. |
| `tests/test_api_boundary_validation.py` | exclude | pending (3.4) | Asserts stricter boundary validation (Runtime_Change). Port only if every test passes on v0.11.0. |
| `tests/test_analysis.py`, `test_design.py`, `test_design_power.py`, `test_inference.py`, `test_power.py`, `test_planning.py`, `test_simulation.py`, `test_target_trial.py`, `test_mixture_msa_sim.py` | exclude | pending (3.4) | Modified by the engineering spec and likely assert Runtime_Changes. Keep v0.11.0 versions unless a change is test-only hygiene that passes. |
| `tests/test_notebooks.py` | exclude | pending (3.4) | Review for test-only hygiene. Keep v0.11.0 version if it depends on ported runtime behavior. |
| `tests/test_api_contracts.py`, `test_architecture.py`, `test_dependency_hygiene.py`, `test_repository_hygiene.py`, `test_reproducibility_contracts.py` | copy | pending (3.4) | New files. Run against v0.11.0 runtime. Trim assertions that need a Runtime_Change. `test_api_contracts.py` is listed as merge in design.md. |
| `tests/test_sequential_facade_contracts.py` | copy | pending (3.4) | Untracked on the source branch before the snapshot. Keep only tests that pass on v0.11.0. |
| `tests/test_release.py` | merge | pending (3.5) | Updated for 0.11.1 current and 0.11.0 previous. |
| `tests/test_personal_analysis.py` | merge | pending (3.4) | Touched by both. Keep 0.11.0 sequential assertions. |

### Commit 7a19f61 (docs consolidation)

| Path | Category | Decision | Reason |
| --- | --- | --- | --- |
| `README.md` | merge | merged (3.2); version line pending (3.5) | Snapshot structure, plus `Choose a starting point` rows for A/B and sequential, the restored `Modules` map with `doe4all.ab` and `doe4all.sequential`, and sequential in "What is covered". The release note reads as released-but-exploratory. The `0.10.0` token in "current release line" stays for 3.5. |
| `CHANGELOG.md` | merge | staged (3.2); entry and version pending (3.5) | The snapshot notes sit under `[Unreleased]` with the v0.11.0 entry untouched. The preview paragraph and "Preview" section were dropped. Runtime-behavior bullet replaced by an "unchanged from 0.11.0" statement. The `[Unreleased]` compare link now starts at `v0.11.0`. Task 3.5 renames the section to 0.11.1. |
| `mkdocs.yml` | merge | merged (3.2) | Snapshot navigation and `not_in_nav` stubs. Added `sequential.md` and `examples/decision-rules.md` to Professional and `api/sequential.md` to API. Each page appears once. |
| `docs/index.md`, `docs/api/index.md`, `docs/development.md` | merge | merged (3.2) | Snapshot versions with the v0.11.0 sequential entries re-added. `development.md` also keeps the v0.11.0 trailing newline. |
| `tests/test_docs.py` | merge | pending (3.4) | design.md lists it for hand merge. Keep 0.11.0 sequential assertions. |
| `docs/adaptive.md`, `assurance.md`, `budget.md`, `causal.md`, `design.md`, `design_power.md`, `measurement.md`, `observational.md`, `personal.md`, `planning_report.md`, `power.md`, `returns.md`, `sensitivity.md`, `validation.md` | copy | copied from 7a19f61 (3.1); wording check against v0.11.0 runtime pending (3.2) | Not touched by v0.11.0. Check wording against v0.11.0 runtime. |
| `docs/advanced.md`, `docs/professional.md`, `docs/limitations.md`, `docs/api/personal.md` | copy | copied from 7a19f61 (3.1); wording check against v0.11.0 runtime pending (3.2) | New files. |
| `docs/examples/adoption-report.md` (modified), `docs/notebooks/adoption-report.md` (added), `docs/observational-validation.csv` renamed to `docs/notebooks/observational-validation.csv` | copy | copied from 7a19f61 (3.1); wording check against v0.11.0 runtime pending (3.2) | Apply the rename and relocation. |
| `engineering-records/**` (architecture-boundaries, decisions/, docs-consolidation-inventory, performance-and-resource-behavior, warnings-and-failures) | copy | copied from 7a19f61 (3.1); inventory entries for sequential assets pending (3.2) | New files. The inventory needs entries for the sequential assets. This notes file is created in 2.2 and is not overwritten. |
| `tests/test_docs_structure.py`, `tests/test_professional_workflow.py` | copy | pending (3.4) | New files. The docs inventory and structure checks must include the sequential assets. |

### v0.11.0 sequential and release files that the snapshot does not touch

| Path | Category | Decision | Reason |
| --- | --- | --- | --- |
| `doe4all/sequential.py`, `tests/test_sequential_*.py`, `docs/sequential.md`, `docs/api/sequential.md`, `docs/examples/decision-rules.md` | keep | Stay as in v0.11.0 | Sequential_Assets. |
| `tools/notebooks/src/06-ab-testing.py`, `10-sequential-experimentation.py`, `docs/notebooks/06-ab-testing.ipynb`, `10-sequential-experimentation.ipynb` | keep, then regenerate if needed | pending (3.3) | Changed by v0.11.0. Regenerate from sources with the build tool and do not hand-edit. |
| `doe4all/__init__.py` | keep, edit one line | pending (3.5) | Only `__version__` changes. |
| `tests/test_package.py` | keep | Stay as in v0.11.0 | Touched by v0.11.0 only. Version expectations are reviewed in 3.5. |

## Conflict decisions

### Task 3.2: shared docs and navigation

- **Method.** `README.md`, `mkdocs.yml`, `docs/index.md`, `docs/api/index.md`, `docs/development.md` were taken from 7a19f61 and then given the v0.11.0 sequential content by hand. v0.11.0 did not change `README.md` (its README is the v0.10.0 one, which still says "current version is 0.8.0"), so the snapshot README is the base. Nothing under `doe4all/` changed.
- **Navigation.** Sequential guide and decision-rule examples sit in Professional, next to the A/B guide. The sequential API page follows the A/B API page. Published user pages count 15, the upper bound in `tests/test_docs_structure.py`.
- **Decision-rules example.** `docs/examples/decision-rules.md` is unchanged from v0.11.0. `docs/examples/` therefore stays. The inventory and `repository-map.md` no longer say the directory only holds a stub.
- **Inventory.** `engineering-records/docs-consolidation-inventory.md` gained a "Sequential assets from v0.11.0" section. Nothing in the retired-page table changed.
- **Release wording.** Sequential and Bayesian work is described as released and exploratory when uncalibrated. Changed in `README.md`, `docs/limitations.md`, `docs/advanced.md`, `docs/professional.md`, `docs/engineering/quality-validation.md`, `engineering-records/decisions/index.md`. Version numbers were left alone.
- **Runtime-dependent claims removed or reworded** (each absent from v0.11.0 and present only in the excluded runtime files):
  - `quality-validation.md` "API boundary validation": split into "Current behavior" (per-function checks, no uniform wording) and "Target contract" (review standard for new code). The layer-inventory row no longer cites `tests/test_api_boundary_validation.py`. The decision record says the uniform layer is not part of this release.
  - `quality-validation.md` "Reproducibility and mutation contract": `assign_variants` is row-position based in v0.11.0, so the text now says the seeded assignment depends on the row order of `units`. The v0.11.0 docstring still claims order invariance, and it cannot be edited here.
  - `quality-validation.md` alias table: `GuardrailMetric` is a `MetricSpec` subclass in v0.11.0, not an alias. The row was replaced by a sentence.
  - `limitations.md` and `engineering-records/warnings-and-failures.md`: removed the "Non-estimable marginal ANOVA term" and "Missing analysis inputs" rows (stricter-runtime behavior). Softened "actionable error" claims. Complete-case text no longer promises recorded row counts. The other rows match v0.11.0 (`anova` zero-variation warning, Lenth warning, GLM failure counts and exact warning filter, complete-separation `attrs`).
- **Checked and left as is.** `docs/api/report.md` (`Report` and `create_report` exist in v0.11.0), `docs/design.md`, `docs/observational.md`, `docs/personal.md`, `docs/power.md`, `docs/ab.md`.
- **Left for 3.5.** `docs/engineering/release-state.md` (marker `current=0.10.0 preview=0.11.0`, "Preview line" and support table), `SECURITY.md`, `tools/check_release_state.py`, `tests/test_release.py`, the `0.10.0` mentions in `README.md`, `docs/limitations.md` ("The current release line is"), `engineering-records/decisions/index.md` (DEC-003) and the `[Unreleased]` CHANGELOG heading. The checker currently reads the preview marker, so 3.5 must change the page and the checker together.

### Task 3.3: notebook sources and build tooling

- **Notebook sources.** The snapshot changed no file under `tools/notebooks/src/` or any `docs/notebooks/*.ipynb`. Sources 06 and 10 (and their notebooks) stay as in v0.11.0. Source 07 and its notebook keep the link `](../observational-validation.csv)`. The `../` is intended: the link resolves from the built page `notebooks/07-observational-study/`, and `tests/test_docs_structure.py` (`NOTEBOOK_CSV_LINK`) requires it. The CSV itself now lives at `docs/notebooks/observational-validation.csv` (copied in 3.1).
- **Regeneration.** Not needed. A cell-level comparison of every source (parsed with `build.parse`) against the stored notebook found no mismatch, so Property 4 holds and no notebook was rebuilt or edited. The snapshot's `build.py` change does not affect cell content.
- **`tools/notebooks/build.py`.** Ported the snapshot change: the Windows event-loop `DeprecationWarning` suppression now matches the message of the two `asyncio` deprecations instead of ignoring every `DeprecationWarning`. Applied as a targeted edit. Black passes.
- **`pyproject.toml`.** Kept `version = "0.11.0"` (3.5 bumps it). Ported from the snapshot: `License` and `Programming Language :: Python` classifiers (3.10 to 3.15), `coverage >= 7.0` in the dev group, pytest `addopts = ["-ra", "--strict-config", "--strict-markers"]`, `python_files/classes/functions`, `xfail_strict`, `empty_parameter_set_mark = "fail_at_collect"`, and `[tool.coverage.*]`. `[tool.poetry.dependencies]` and extras are unchanged, so runtime dependencies are unchanged. `pytest --collect-only` still collects 788 tests with strict markers and strict config.
- **Global warning filters.** Decision: drop both v0.11.0 filters (`ignore::RuntimeWarning` and `ignore:Computation of the confidence interval:UserWarning`), as the snapshot does. This matches `docs/engineering/quality-validation.md` ("Warning review") and `engineering-records/warnings-and-failures.md`, which state that `RuntimeWarning` is not ignored globally. Effect: warnings now show in test output and nothing is turned into an error. Warning-related tests that depend on ported test changes are decided in 3.4. If 4.1 shows a port-caused failure from this, fix it at the call site in the test, not by restoring the global filter. The 3.2 follow-up about this filter is resolved.
- **`poetry.lock`.** Dependency groups changed (new dev dependency `coverage`), so the v0.11.0 lock was stale (`poetry check --lock` failed). Took the snapshot lock with `git checkout 7a19f61 -- poetry.lock` instead of re-resolving. It differs from the v0.11.0 lock by the added `coverage` entries, a new `content-hash`, and two marker changes on existing entries. `poetry check --lock` now exits 0. Main dependencies are unchanged. Version 0.11.0 is not part of the content hash, so 3.5 needs no re-lock.
- **Not touched.** Nothing under `doe4all/`. No commit made.

### Task 3.5: version bump to 0.11.1

- **Carriers set to 0.11.1:** `pyproject.toml`, `doe4all/__init__.py` (the `__version__` line only), `CITATION.cff` (`version` and a new `date-released: "2027-01-01"`; v0.11.0 had no `date-released`), `README.md`, `docs/limitations.md`, `SECURITY.md`, `docs/engineering/release-state.md`, `engineering-records/decisions/index.md` (DEC-003), `CHANGELOG.md`.
- **Date.** `2027-01-01` is the system date on the machine that ran this task, and is the date the 0.11.0 entry carries. The Maintainer should confirm or correct the date in `CHANGELOG.md` and `CITATION.cff` before tagging.
- **No preview line.** design.md does not keep one, so `release-state.md` now has "Current release line" (0.11.1, patch with unchanged runtime) and "Previous release" (0.11.0, sequential and Bayesian released but exploratory where uncalibrated). The marker is `<!-- release-state: current=0.11.1 previous=0.11.0 -->`.
- **Support policy.** `SECURITY.md` and `release-state.md` support the `0.11.x` line. `0.10.x` moves to "Older release lines: No". The "0.11.0 preview" row is removed. This is a policy decision for the Maintainer to confirm.
- **CHANGELOG.** `[Unreleased]` is now empty. `[0.11.1] - 2027-01-01` holds the former unreleased notes plus a bullet on the version and release-state change. The 0.11.0 entry is unchanged (it had no preview wording). Links: `[Unreleased]` compares `v0.11.1...HEAD`, `[0.11.1]` compares `v0.11.0...v0.11.1`.
- **`tools/check_release_state.py`.** Rewritten for current/previous: marker is `current=... previous=...`, expected 0.11.1 and 0.11.0, supported series `0.11.x`. New checks: dated `[0.11.1]` section, both compare links, `date-released` in `CITATION.cff`, and failure if README, release-state or SECURITY describe a preview. `tools/check_version.py` needs no change.
- **Tests.** `tests/test_release.py` and `tests/test_package.py` read the version dynamically, so no edit was needed. Two test edits followed from the bump:
  - `tests/test_docs_structure.py`: `unreleased_section()` became `release_section(version)`, and `test_changelog_unreleased_names_the_consolidation` became `test_changelog_release_names_the_consolidation`, which checks the `[0.11.1]` section because `[Unreleased]` is now empty.
  - `tests/test_sequential_facade_contracts.py`: docstring and skip reason no longer say "unreleased 0.11.0 preview". Behavior is unchanged.
- **`poetry.lock`.** Not touched. The version is not part of the content hash (see 3.3).
- **Checks.** `check_release_state.py`, `check_version.py`, `check_repository_hygiene.py` pass. `pytest` on `test_release`, `test_package`, `test_docs`, `test_docs_structure` and `test_sequential_facade_contracts`: 104 passed, 1 skipped (installed-wheel test). `git diff v0.11.0 -- doe4all` shows only `__version__ = "0.11.0"` to `"0.11.1"`. No commit made.

### Follow-ups for later tasks

- 3.3 (resolved in 4.1): the reported `mkdocs build --strict` exit 1 was a Windows PowerShell 5.1 artifact. With `2>&1`, stderr lines become `NativeCommandError` records, which set `$?` to `False`. MkDocs itself exits 0 on the port and on v0.11.0. See "MkDocs exit status" in `release-0-11-1-gate-report.md`.
- 3.4: `test_docs_structure.py` must allow the repeated `::: doe4all.sequential` directives in `docs/api/sequential.md` and count `sequential.md`, `examples/decision-rules.md` as user pages. `test_api_contracts.py` must not assert that `GuardrailMetric is MetricSpec`. `test_reproducibility_contracts.py` passes on v0.11.0, but its row-order invariance test for `assign_variants` passes by coincidence at seed 23, so trim or strengthen it before porting.
- 3.3 (resolved): the global `ignore::RuntimeWarning` filter is dropped in `pyproject.toml`, as the docs say.

### Task 3.4: tests

Test files came from `7a19f61` (`git checkout 7a19f61 -- <path>`), then were run against the unchanged v0.11.0 runtime. Nothing under `doe4all/` changed. `tests/test_release.py` and `tests/test_package.py` are untouched (3.5). All `tests/test_sequential_*.py` stay as in v0.11.0. `tests/test_personal_analysis.py` needed no change: its snapshot diff is an import reformat only, so v0.11.0 stays.

- **Ported unchanged:** `test_architecture.py`, `test_dependency_hygiene.py`, `test_repository_hygiene.py`, `test_professional_workflow.py`, `test_sequential_facade_contracts.py`, `test_notebooks.py` (`pytest.warns` around the Windows event-loop policy on Python 3.14+), `test_design_power.py`, `test_mixture_msa_sim.py`, `test_planning.py`, `test_power.py`, `test_simulation.py` (`slow` markers, a `to_dict` round-trip check, a noncentral-t power reference, targeted GLM warning handling). These are test-only hygiene and pass on v0.11.0.
- **Ported with changes:** `test_docs_structure.py`, `test_api_contracts.py`, `test_reproducibility_contracts.py`, `test_docs.py`, `test_analysis.py`, `test_design.py`, `test_inference.py`, `test_target_trial.py`.
- **Tests that relied on the removed global warning filters** were fixed in the tests, as in the snapshot (no filter restored): `test_analysis.py` (non-zero Lenth effects strategy, recorded `RuntimeWarning` in two `fit` tests), `test_inference.py` (`pytest.warns(RuntimeWarning)`), `test_simulation.py`. The full set passes. Remaining visible warnings are not errors: a `RuntimeWarning` from `mixture.py` in `test_prediction_at_vertices_and_blends`, a matplotlib figure-count warning in `test_personal_analysis.py`, and two `UserWarning`s from doc blocks. They are left visible on purpose.

| Test | Action | Reason |
| --- | --- | --- |
| `tests/test_api_boundary_validation.py` (whole file) | excluded, not added | 8 of its tests fail on v0.11.0: uniform missing-column messages, non-numeric and non-finite response checks, unit-column checks, coded-level checks, `import_assignment` messages, report region validation. All assert the stricter boundary validation Runtime_Change. |
| `test_api_contracts.py::test_aliases_resolve_to_the_canonical_object[GuardrailMetric-MetricSpec]` | trimmed | `GuardrailMetric` is a `MetricSpec` subclass in v0.11.0, not an alias. Other alias cases pass. |
| `test_reproducibility_contracts.py::test_assignment_is_seeded_row_order_invariant_and_non_mutating` | replaced by `test_assignment_is_seeded_repeatable_and_non_mutating` | `assign_variants` is row-position based in v0.11.0. The old test passed at seed 23 by coincidence. The new test asserts same-seed repeatability, no caller mutation, no global NumPy state use and row order of the output. It does not assert row-order invariance. |
| `test_analysis.py::test_anova_keeps_non_estimable_terms_visible_in_marginal_tables` | excluded | Asserts non-estimable ANOVA terms stay in the marginal table (Runtime_Change in `analysis.py`). Fails on v0.11.0. |
| `test_design.py::test_generator_parser_has_no_unreachable_duplicate_validation_block` | excluded (with its now-unused imports) | Inspects the source of `design._parse_generators` for a removed dead block (Runtime_Change in `design.py`). Fails on v0.11.0. |
| `test_inference.py::test_analysis_reports_rows_excluded_for_missing_analysis_inputs` | excluded | Asserts recorded excluded-row warnings (Runtime_Change in `inference.py`). Fails on v0.11.0. |
| `test_docs_structure.py::test_api_directives_are_preserved_unique_and_resolve` | adjusted | `docs/api/sequential.md` repeats `::: doe4all.sequential` with different member options. `REPEATED_DIRECTIVES` allows that target only. Other targets must still be unique. |
| `test_docs_structure.py::test_published_page_counts_stay_within_bounds` | adjusted | `sequential.md` and `examples/decision-rules.md` are required in the nav and counted separately from the 12 to 15 bound (`SEQUENTIAL_USER_PAGES`). 14 other user pages remain. |
| `test_docs_structure.py::test_contributing_links_every_engineering_record` | adjusted | Records named `release-0-11-1-*` (port notes, gate report, checklist) are exempt from the CONTRIBUTING link rule. They are process records for this patch. |
| `test_docs_structure.py::test_relocated_files_...no_stale_reference` | adjusted | The port notes may name the retired paths, like the inventory and repository map. |
| `test_target_trial.py::test_case_07_published_operating_characteristics` | ported | Reads the CSV from its new `docs/notebooks/` location. Black-formatted. |
| `test_docs.py::test_readme_routes_users_and_states_support_boundary` | adjusted | Snapshot asserted "current release line is `0.10.0`" and "unreleased preview work". Now matches any `X.Y.Z` release line and the v0.11.0 "part of the released line" wording, so 3.5 needs no edit here. |

Results on v0.11.0 runtime: the ported and merged files above plus `test_personal_analysis.py` gave 344 passed, 23 skipped (slow/opt-in). `RUN_SLOW=1` on `test_design_power.py` and `test_mixture_msa_sim.py`: 22 passed. `black` and `isort --check` pass on `tests/`.

### Task 4.1: tests and docs build

- Default pytest: 875 passed, 25 skipped. Slow tests with `RUN_SLOW=1 -m slow`: 24 passed, including all 13 notebook executions. `mkdocs build --strict`: exit 0. No failure, so no fix commit. Details and the MkDocs exit-status analysis are in `release-0-11-1-gate-report.md`.

## Excluded or trimmed tests

See the "Task 3.4: tests" table above.

## Dropped files

- `tests/test_api_boundary_validation.py` (not added, see the table above).
