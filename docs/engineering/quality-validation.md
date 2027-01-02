# Quality validation

This page records the repository's quality signals and the command used to measure
coverage. It complements the behavior, documentation and packaging checks described in
the [repository map](repository-map.md).

## Deterministic pytest configuration

Pytest discovers tests only under `tests/`, uses the `test_*.py` / `Test*` / `test_*`
naming conventions, reports skipped and xfailed tests, and rejects unknown configuration
and markers. Strict xfail handling and failing empty parameter sets make accidental test
changes visible. Slow tests remain opt-in through `--runslow` or `RUN_SLOW=1`, as
documented in `tests/conftest.py`.

The project does not use a test-order plugin, network fixture, global random seed or
warning blanket. Hypothesis keeps explicit `dev` and `ci` profiles, and tests choose
explicit seeds for randomized behavior. Simulation and notebook resource behavior is
recorded in the [performance and resource behavior](https://github.com/JEstebanMejiaV/doe4all/blob/main/engineering-records/performance-and-resource-behavior.md)
engineering page. The high-count simulation regression cases and notebook execution are
opt-in through the existing `slow` marker gate.

## Warning review

The old global `RuntimeWarning` ignore has been removed from pytest configuration.
Unexpected numerical warnings now remain visible in test output. Expected library warnings
are tested at their call sites with `pytest.warns`. The simulation path has a local,
message-specific suppression for GLM non-convergence; that condition is converted into a
failed-simulation count and covered by
`tests/test_simulation.py::test_glm_failures_are_reported_and_never_reject`. The paired
regression test `test_unexpected_glm_runtime_warning_remains_visible` ensures a different
runtime warning is not hidden. The Windows notebook test asserts the known Python
3.14--3.15 asyncio deprecations, while the notebook builder filters only those exact
messages. See [warnings and failure semantics](https://github.com/JEstebanMejiaV/doe4all/blob/main/engineering-records/warnings-and-failures.md) for the
versioned contract and acceptance criteria.

## Coverage baseline

Coverage is a development dependency and is configured for branch measurement over the
`doe4all` package. The repository intentionally records a baseline before choosing a
threshold; no `fail_under` value is set. Re-measure after changes with:

```bash
python -m coverage erase
python -m coverage run --branch -m pytest -ra
python -m coverage report
```

The baseline is measured with the default test selection, so tests marked `slow` are
excluded unless `--runslow` or `RUN_SLOW=1` is supplied. The wheel-only test is also
skipped unless `DOE4ALL_EXPECT_INSTALLED` is set by the package-validation job. The
The historical baseline recorded before this resource-gate review is:

- Command: `python -m coverage erase` followed by `python -m coverage run --branch -m pytest -ra` and `python -m coverage report`
- Test result: **718 passed, 18 skipped, 9 warnings**
- Line coverage: **90.50%** (`8,364 / 9,242` statements)
- Branch measurement: **3,250 branches, 604 partial branches**
- Combined coverage reported by Coverage.py: **87%** (rounded)
- Test environment: Python 3.14.6, pytest 9.0.3, Coverage.py 7.18.1 on Windows

A future threshold must follow a review of untested behavior and resource-heavy paths;
it must not be chosen as an arbitrary quality target.

## Layer inventory

Each layer catches a different class of regression. The suite keeps these checks separate
so a passing unit example does not stand in for an API, statistical, documentation or
packaging contract.

| Layer | Contract and representative tests |
| --- | --- |
| Focused behavior | Domain examples in `tests/test_design.py`, `tests/test_analysis.py`, `tests/test_ab.py`, `tests/test_reports.py` and the Personal tests cover documented outputs and edge cases. |
| Invalid inputs and data quality | Domain tests check the invalid inputs that each public function already rejects, and `doe4all.audit.audit_experiment` reports data-quality blockers. A uniform boundary-validation suite is not part of this release; see [API boundary validation](#api-boundary-validation). |
| Properties and invariants | Hypothesis tests in `tests/test_package.py`, `tests/test_power.py`, `tests/test_analysis.py` and other domain modules cover seed determinism, sample-size minimality and monotonicity. The default profile is deterministic and the CI profile increases examples. |
| Independent references | `tests/test_power.py::test_power_ttest_matches_independent_noncentral_t_reference` compares a public result with a direct SciPy calculation. The sequential tests use direct normal references for monitoring boundaries. |
| Public imports and compatibility | `tests/test_api_contracts.py`, `tests/test_package.py` and `tests/test_sequential_facade_contracts.py` protect top-level exports, canonical `data`/`report` imports, aliases and compatibility wrappers. |
| Serialization | `tests/test_api_contracts.py`, `tests/test_planning.py` and `tests/test_personal_plans.py` protect field names and JSON/CSV round trips. |
| Documentation and notebooks | `tests/test_docs.py` executes selected Python fences and resolves API directives. `tests/test_notebooks.py` checks source/output synchronization and stored outputs; execution is slow-gated. |
| Performance and resource behavior | `tests/test_mixture_msa_sim.py` and `tests/test_design_power.py` gate thousand-study simulation regressions with `@pytest.mark.slow`; `tests/test_notebooks.py::test_notebook_executes` gates kernel execution. Workload parameters and the absence of arbitrary performance thresholds are documented in [performance and resource behavior](https://github.com/JEstebanMejiaV/doe4all/blob/main/engineering-records/performance-and-resource-behavior.md). |
| Clean-checkout and release validation | `tests/test_release.py`, `tests/test_repository_hygiene.py`, `tests/test_dependency_hygiene.py`, `tools/check_installed_package.py`, `tools/check_release_state.py`, `tools/check_version.py`, `tools/check_architecture.py` and CI checks cover metadata, isolated source/wheel imports, ignored local state, optional dependency boundaries and dependency/workflow boundaries. |

All tests use local fixtures or deterministic generated data. No test requires network
access. Slow simulations, notebooks and wheel checks are explicit CI or opt-in paths.

## Existing toolchain

The project retains Poetry metadata and lockfile management, pytest and Hypothesis for
behavioral testing, Black and isort for formatting, mypy for type checking, and MkDocs
for documentation. Coverage supplements these tools and does not replace any of them.
The contributor validation sequence is:

```bash
python tools/check_repository_hygiene.py
python tools/check_dependency_hygiene.py
python tools/check_release_state.py
python tools/check_version.py
poetry check --lock
python tools/check_architecture.py
python -m pytest tests/ -q
python -m pytest tests/ --runslow -q
python -m coverage erase
python -m coverage run --branch -m pytest -ra
python -m coverage report
python -m black --check doe4all tests tools/*.py
python -m isort --check --profile black doe4all tests tools/*.py
python -m mypy
python -m mkdocs build --strict
# Release workflow additionally runs:
# python -m build
# python tools/check_dependency_hygiene.py --dist dist
# python -m twine check --strict dist/*
# python tools/check_installed_package.py (from an isolated environment)
```

## Public API and compatibility matrix

This section is the contract map for the current release line. It records the import
path that new code should use, the compatibility names that existing callers may keep,
the stability label, the tests that protect the contract and the serialized field names
that must not drift.

### Stability labels

| Label | Meaning |
| --- | --- |
| **Stable** | Public in the current release line, documented and covered by import or behavior tests. The project is alpha software, so a pre-`1.0` change still needs a changelog entry and compatibility review. |
| **Compatibility** | An existing alias or module wrapper. It remains importable and points to the canonical implementation. New code should use the canonical path. |
| **Exploratory** | Released but not calibrated or supported as a stable conclusion. Results must carry their exploratory status and must not be described as stable. |

Sequential and Bayesian work is released. Its import surface is a stable contract, while
unscheduled, uncalibrated or unsupported uses remain exploratory. The current release
policy is recorded in the [release state](release-state.md).

### Canonical import matrix

The top-level package is a convenience facade. Domain modules are the canonical owner of
implementation and documentation. Every name in `doe4all.__all__` remains available at
the top level; callers that want a narrower dependency may import from the domain module
shown below.

| Area | Canonical import | Top-level convenience | Stability | Contract tests |
| --- | --- | --- | --- | --- |
| Personal, beginner | `doe4all.personal` | None by design | Stable | `tests/test_personal_simple.py`, `tests/test_personal_analysis.py` |
| Data and case catalog | `doe4all.data` | `doe4all` re-exports the catalog names | Stable | `tests/test_reports.py`, `tests/test_api_contracts.py` |
| Report construction and export | `doe4all.report` | `doe4all` re-exports the report names | Stable | `tests/test_reports.py`, `tests/test_api_contracts.py` |
| Designs and randomization | `doe4all.design`, `doe4all.augment`, `doe4all.optimal` | `doe4all` re-exports the documented names | Stable | `tests/test_design.py`, `tests/test_package.py` |
| Planning and study cards | `doe4all.planning`, `doe4all.planning_report` | `doe4all` re-exports the documented names | Stable | `tests/test_planning.py`, `tests/test_planning_report.py` |
| Analysis and inference | `doe4all.analysis`, `doe4all.inference`, `doe4all.glm`, `doe4all.ancova`, `doe4all.mixed`, `doe4all.selection`, `doe4all.posthoc`, `doe4all.nonparametric`, `doe4all.transform` | `doe4all` re-exports the documented names | Stable | `tests/test_analysis.py`, `tests/test_inference.py`, `tests/test_glm.py`, `tests/test_package.py` |
| Power and simulation | `doe4all.power`, `doe4all.simulation`, `doe4all.assurance`, `doe4all.adaptive` | `doe4all` re-exports the documented names | Stable | `tests/test_power.py`, `tests/test_simulation.py`, `tests/test_assurance.py` |
| Observational and causal studies | `doe4all.observational`, `doe4all.target_trial`, `doe4all.causal` | `doe4all` re-exports the documented names | Stable where documented; causal assumptions remain caller responsibilities | `tests/test_observational.py`, `tests/test_target_trial.py`, `tests/test_causal.py` |
| Quality and specialized models | `doe4all.robust`, `doe4all.mixture`, `doe4all.msa`, `doe4all.glm`, `doe4all.mixed`, `doe4all.selection`, `doe4all.posthoc`, `doe4all.nonparametric`, `doe4all.transform` | `doe4all` re-exports the documented names | Stable where documented | `tests/test_mixture_msa_sim.py`, `tests/test_glm.py`, `tests/test_measurement.py`, `tests/test_package.py` |
| Fixed-horizon A/B tests | `doe4all.ab` | `doe4all` re-exports the documented names | Stable | `tests/test_ab.py`, `tests/test_api_contracts.py` |
| Sequential and Bayesian experimentation | `doe4all.sequential` | `doe4all` re-exports the documented names | Stable imports; exploratory results where uncalibrated | `tests/test_sequential_*.py`, `tests/test_sequential_facade_contracts.py` |

The sequential facade contract suite checks identity-preserving imports, serialized
fields, exploratory status and independent numerical references before any internal
extraction of `doe4all.sequential`.

The Personal facade is intentionally small. `Plan`, `Verdict`, `Suggestion` and the
lower-level planner and analysis modules remain directly testable under
`doe4all.personal.plans`, `doe4all.personal.analysis` and `doe4all.personal.sizing`, but
they are not re-exported by `doe4all.personal` or `doe4all`. Use the [Personal API
reference](../personal.md#supported-symbols) for the supported beginner surface.

### Aliases and wrappers

Aliases are identity-preserving names, not second implementations. The alias tests use
`is` to ensure that the names resolve to the same function or class.

| Compatibility name | Canonical name | Module | Label and guidance |
| --- | --- | --- | --- |
| `doe4all.cases` | `doe4all.data` | `doe4all.cases` re-exports `doe4all.data` | Compatibility. Prefer `doe4all.data` in new code. |
| `doe4all.reporting` | `doe4all.report` | `doe4all.reporting` re-exports `doe4all.report` | Compatibility. Prefer `doe4all.report` in new code. |
| `ABSpec` | `ABTestSpec` | `doe4all.ab` | Compatibility alias for the fixed-horizon protocol. |
| `ABResult` | `ABAnalysis` | `doe4all.ab` | Compatibility alias for the analysis result. |
| `plan_test` | `plan_ab_test` | `doe4all.ab` | Compatibility alias. |
| `assign` | `assign_variants` | `doe4all.ab` | Compatibility alias. |
| `attach_exposure` | `record_exposure` | `doe4all.ab` | Compatibility alias. |
| `attach_outcomes` | `record_outcomes` | `doe4all.ab` | Compatibility alias. |
| `analyze` | `analyze_ab_test` | `doe4all.ab` | Compatibility alias. |
| `run_aa_test` | `aa_test` | `doe4all.ab` | Compatibility alias. |
| `ExperimentAudit` | `AuditReport` | `doe4all.audit` | Compatibility alias. |
| `diagnose_design` | `recognize_design` | `doe4all.audit` | Compatibility alias. |
| `experiment_audit` | `audit_experiment` | `doe4all.audit` | Compatibility alias. |
| `DIDResult` | `StaggeredDIDResult` | `doe4all.causal` | Compatibility alias. |
| `analyze_staggered_did`, `did_staggered` | `staggered_did` | `doe4all.causal` | Compatibility aliases. |
| `plot_event_study` | `plot_staggered_did` | `doe4all.causal` | Compatibility alias. |
| `validate_did_panel` | `validate_panel` | `doe4all.causal` | Compatibility alias. |
| `diagnose` | `diagnose_experiment` | `doe4all.interpretation` | Compatibility alias. |
| `interpret`, `conclusion` | `interpret_analysis` | `doe4all.interpretation` | Compatibility aliases. |
| `Report` | `ExperimentReport` | `doe4all.report` | Compatibility class alias. |
| `create_report` | `build_report` | `doe4all.report` | Compatibility function alias. |
| `ExperimentReport.markdown` | `ExperimentReport.to_markdown` | `doe4all.report` | Convenience method alias. |
| `ExperimentReport.html` | `ExperimentReport.to_html` | `doe4all.report` | Convenience method alias. |
| `ExperimentReport.excel` | `ExperimentReport.to_excel` | `doe4all.report` | Convenience method alias. |
| `ExperimentReport.pdf` | `ExperimentReport.to_pdf` | `doe4all.report` | Convenience method alias. |
| `residual_diagnostic_plot`, `complete_residual_plots` | `residual_diagnostics_plot` | `doe4all.plots` | Compatibility plotting aliases. |
| `confounding_plot`, `confounding_terms_plot` | `confounding_map` | `doe4all.plots` | Compatibility plotting aliases. |
| `surface_plot`, `response_surface` | `response_surface_plot` | `doe4all.plots` | Compatibility plotting aliases. |
| `normal_probability_plot` | `normal_plot` | `doe4all.plots` | Compatibility plotting alias. |
| `semi_normal_plot` | `half_normal_plot` | `doe4all.plots` | Compatibility plotting alias. |

`GuardrailMetric` in `doe4all.ab` is a `MetricSpec` subclass whose `role` is fixed to `"guardrail"`. It is not an alias, so it does not satisfy an `is` identity check against `MetricSpec`.

`doe4all.cases` and `doe4all.reporting` are wrappers only. They must not gain a separate
calculation, validation rule or serialized schema.

### Serialized contracts

Serialization is part of the public boundary. Preserve the field names below when
adding fields or changing implementations. Additive changes require a compatibility
review; renaming or removing a field requires an approved deprecation cycle.

| Object or operation | Format and stable fields | Contract tests |
| --- | --- | --- |
| `CaseStudy.to_dict()` | Metadata fields: `name`, `domain`, `description`, `response`, `factors`, `units`, `provenance`, `license`, `expected_result`, `simulated`, `seed`, `source_url`, `n_rows`; plus `dictionary`. The observation table is returned separately by `table()`/`load_case()`. | `tests/test_reports.py`, `tests/test_api_contracts.py` |
| `Plan.save()` / `load_plan()` | CSV headers are `trial,option,result` for comparisons; `trial,<setting...>,result` for combinations; and `subject,before,after` for paired studies. | `tests/test_personal_plans.py`, `tests/test_api_contracts.py` |
| `FactorSpec.to_dict()` | `name`, `kind`, `levels`, `limits`, `prohibited`, `change_cost`, `block`, `hard_to_change`. | `tests/test_planning.py`, `tests/test_api_contracts.py` |
| `StudySpec.to_dict()` / `save_json()` | `version`, `question`, `population`, `region`, `experimental_unit`, `measurement_unit`, `response`, `direction`, `effect`, `budget`, `run_cost`, `seed`, `stopping_rule`, `analysis_plan`, `preplanned`, `exploratory`, `factors`, `prohibited_combinations`. | `tests/test_planning.py`, `tests/test_api_contracts.py` |
| `MetricSpec.to_dict()` | `name`, `kind`, `response`, `numerator`, `denominator`, `aggregation`, `direction`, `window_days`, `missing`, `role`, `minimum_benefit`, `harm_margin`, `exploratory`. | `tests/test_ab.py`, `tests/test_api_contracts.py` |
| `ABTestSpec.to_dict()` | `variants`, `control`, `allocation`, `assignment_unit`, `analysis_unit`, `eligibility`, `baseline_rate`, `baseline_sd`, `minimum_detectable_effect`, `power`, `alpha`, `contrast_family`, `eligible_traffic_per_day`, `observation_window_days`, `additional_observation_window_days`, `metrics`, `experiment_id`, `prespecified_contrasts`. | `tests/test_ab.py`, `tests/test_api_contracts.py` |
| `DesignComparison.save_json()` | Top-level `version`, `study`, `comparison`, `designs`; `save_csv()` writes the comparison table and preserves its column names. | `tests/test_planning.py`, `tests/test_api_contracts.py` |
| `ExperimentReport` exporters | Markdown, HTML, PDF and Excel are output formats, not alternate result schemas. `tables` keeps stable keys such as `data`, `design`, `quality`, `model`, `intervals`, `anova`, `effects`, `comparisons`, `assumptions`, `randomization` and `warnings`. | `tests/test_reports.py` |

### Boundary rules

The detailed input and failure contract is recorded in
[API boundary validation](#api-boundary-validation).

- Keep assignment, experimental and analysis units explicit. Do not infer
  randomization or independence from row order.
- Validate required columns, types, finite values, units, ranges and incompatible options
  at the public boundary. The validation tests should name the invalid argument or
  column and explain the correction.
- Preserve warnings, missing-data decisions, estimands, assumptions and exploratory
  status in result objects and reports. Uncalibrated sequential or unsupported causal
  methods are exploratory, not stable claims.
- Keep one implementation behind each canonical name. Compatibility modules and aliases
  re-export or delegate to it.

### Reproducibility and mutation contract

Public table paths should not mutate caller-owned pandas objects. Assignment attachment
preserves the left assignment table's row order and returns new frames. Seeded design and
assignment functions use local NumPy generators; the supplied seed determines the
generated order without consuming NumPy's legacy global random state. `assign_variants`
assigns variants by the position of each eligible row in the input table. A seeded
assignment therefore depends on the row order of `units`. Sort or order the unit table
before assigning, and keep the returned assignment table as the record of which unit
received which variant.

Result schemas use explicit column construction where the API promises a table schema.
Analysis tables follow the caller's factor order and observed level order, and report
`tables` follows the documented insertion order. The focused contracts for these rules
are in `tests/test_reproducibility_contracts.py`.

## API boundary validation

This section records the input contract that public table, design-transform and report
entry points are expected to meet, and how much of it the current release enforces. It
complements the [public API and compatibility matrix](#public-api-and-compatibility-matrix).
The contract is about input quality and failure semantics and does not change a
calculation for valid input.

### Current behavior

Public functions check their inputs one function at a time. Many reject a missing column,
a non-numeric response, a non-finite value or an incompatible option, but the exception
type, the message wording and the point of failure are not uniform. Some errors surface
from pandas, NumPy or SciPy and name an internal operation instead of the argument.
Callers should validate their own tables before a call and treat an exception as a blocker,
not as a result.

### Target contract

New and changed public functions should meet the following rules. They are the review
standard for contributions and they are not yet a guarantee for every existing function.

- Check that a table argument is a DataFrame with unique column names.
- Name a missing column in a `KeyError` and state the correction.
- Require numeric responses and covariates for model-based analysis. Boolean responses
  stay accepted for binary outcomes; categorical factors may be strings.
- Reject non-finite numeric values. Allow missing observations only where the function
  has an explicit complete-case policy, and keep the relevant warning or missing-data
  decision in the result or report.
- Keep factor, assignment, experimental-unit and analysis-unit columns distinct. Row
  order never supplies an identifier or a randomization claim.
- Require identifier columns that connect observations to be present. A repeated
  identifier may represent repeated readings, so uniqueness is not inferred from the
  column alone.
- Validate option combinations before numerical work, and name the invalid argument,
  column or option together with the correction.
- Keep compatibility aliases and serialized field names unchanged.

`doe4all.audit.audit_experiment` is the data-quality review boundary. It retains
excluded rows and reports blockers, missing cells, non-estimable terms and declared
unit limitations instead of silently presenting a clean estimate.
## Dependency and security hygiene

This section records the dependency, workflow and distribution boundary for R14 and R15.
It is versioned repository policy. It does not require local assistant files, a network
connection or optional documentation dependencies to run its static checks.

### Runtime and optional dependencies

The runtime foundation is intentionally limited to NumPy, pandas and SciPy. Matplotlib
is available only through the `plots` extra, and MkDocs, Material, mkdocstrings and
mkdocs-jupyter are available only through the `docs` extra. Plotting imports matplotlib
inside the plotting entry point, so importing the core package does not require it.
Development and notebook tools remain in the Poetry development group rather than in the
published runtime dependency set.

The dependency contract is checked by:

```bash
python tools/check_dependency_hygiene.py
poetry check --lock
```

`poetry.lock` is committed and generated by Poetry. Its content hash and Python range
must agree with `pyproject.toml`. Dependency updates should change the lockfile through
Poetry, retain package hashes, and be reviewed for supported Python versions, license
metadata and new transitive capability. The checker rejects unreviewed path, URL and Git
dependencies; it does not resolve packages or contact an index.

### Python support and metadata

The package declares Python `^3.10`, meaning Python 3.10 or later up to, but not
including, Python 4. CI exercises Python 3.10 through 3.15, plus Windows and macOS
coverage on Python 3.12. Those tested versions are declared as package classifiers.
The minimum supported version remains the compatibility boundary for examples and public
code.

The package metadata, `LICENSE`, `CITATION.cff` and built distribution metadata declare
MIT licensing. The release workflow runs `twine check --strict` and checks the wheel and
source archive contents before an artifact can reach a publishing job.

### Workflow permissions and credentials

CI, documentation builds and the distribution build use read-only repository access.
Checkout steps disable credential persistence. The publish jobs use GitHub OIDC
`id-token: write` only for trusted publishing and `actions: read` to download the
workflow artifact. They do not use passwords, PyPI tokens or repository secrets.
Publishing remains a human-triggered action: TestPyPI runs only from manual dispatch,
and PyPI runs from a published GitHub Release with the configured environment approval.
The documentation deploy job is separate and is the only job granted Pages write access.

Dependabot reviews both pip/Poetry manifests and GitHub Actions weekly. Action references
remain managed workflow inputs and should be reviewed with each Dependabot update for
permission changes and supply-chain risk.

### Repository and package contents

`.kiro/`, caches, coverage files, notebook checkpoints, local environments, temporary
files and build products are ignored and are never package or CI inputs. Generated
notebooks under `docs/notebooks/` are the deliberate exception: they are versioned public
outputs generated from `tools/notebooks/src/`. The repository hygiene checker verifies
that local state is not tracked and that workflows do not depend on `.kiro/`.

The release workflow builds from a clean checkout and runs:

```bash
python tools/check_dependency_hygiene.py --dist dist
python -m twine check --strict dist/*
```

The distribution check requires the package, `py.typed` and the MIT license while
rejecting tests, docs, tools, local assistant state and generated files from the wheel or
source archive. It does not publish, deploy or alter a release.

## Decision record

**API matrix rationale.** Import paths, aliases and serialized fields are user-visible
behavior even when the statistical formula is unchanged. One matrix makes the migration
rule explicit: new documentation uses `doe4all.data` and `doe4all.report`, while existing
callers keep working through compatibility paths.

**API boundary validation rationale.** Deep pandas, NumPy and SciPy errors often identify
an implementation operation instead of the caller's bad argument. A shared boundary layer
should make schema, type, finite-value and option failures actionable while preserving the
existing calculation after validation succeeds. The uniform layer is not part of this
release.

## Acceptance criteria

**API matrix.** The matrix is complete when each documented API area has a canonical
import and stability label, every compatibility alias has an identity or wrapper test,
serialized fields are listed, and the Personal API has a linked reference page. The
matrix and tests must remain valid without `.kiro/` files.

**API boundary validation.** A new or changed public table or transform path names missing
columns and invalid values, rejects incompatible options before fitting, preserves
caller-owned frames, retains audit data-quality blockers, and passes focused invalid-input
tests plus the existing numerical and compatibility suites.

**Dependency and security hygiene.** A dependency or workflow change is ready when the
runtime and optional dependency checks, Poetry lock check, repository hygiene check and
built-distribution content check pass; package and license metadata agree; supported
Python classifiers match CI; workflow permissions are least-privilege; and no
credentials or local artifacts enter Git, a package, or a CI prerequisite.
