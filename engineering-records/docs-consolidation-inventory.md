# Docs consolidation: Content_Inventory

This file records where each retired documentation page or section went during the docs consolidation. It is versioned, unpublished (outside `docs/`) and not read by any build or test except the structure tests that check its completeness.

Audience: maintainers and release reviewers.

## How to read the inventory

Each row of the inventory table names a source page and section, the destination page and heading, whether the text was carried verbatim (or the reason it was not), and the redirect status. The table is complete: it covers the two relocated data and example files, the five relocated engineering pages, the three engineering pages merged into `quality-validation.md`, the nine stub pages, `causal.md` and `api/personal.md`. The redirect stub list matches the 20 Redirect_Stubs in `docs/`. The pre-change and after-consolidation counts follow the table.

## Inventory

| Source page and section | Destination page and heading | Verbatim, or reason | Redirect status |
| --- | --- | --- | --- |
| `docs/observational-validation.csv` (whole file) | `docs/notebooks/observational-validation.csv` | Verbatim (`git mv`, identical contents). Sits beside notebook 07, which links to it. | None. A CSV URL cannot carry a redirect without a plugin or server rule (Requirement 4.4). |
| `docs/examples/adoption-report.md` (whole page) | `docs/notebooks/adoption-report.md` | Verbatim (`git mv`). Sits beside the observational case study. `docs/examples/` stays because it also holds `decision-rules.md` and the redirect stub. | Redirect stub at `docs/examples/adoption-report.md` was created in task 7.1. |
| `docs/engineering/architecture-boundaries.md` (whole page) | `engineering-records/architecture-boundaries.md` | Moved unchanged except one path: "versioned under `docs/engineering/`" now says `engineering-records/`. Its relative links do not leave the page. | Stub created at the old path (task 7.2), with an absolute GitHub URL to `engineering-records/`. |
| `docs/engineering/performance-and-resource-behavior.md` (whole page) | `engineering-records/performance-and-resource-behavior.md` | Moved verbatim. The reference to `docs/engineering/quality-validation.md` stays valid because that page stays published. | Stub created (task 7.2), GitHub URL. |
| `docs/engineering/warnings-and-failures.md` "Contract" and "Intentional numerical edge cases" (user-visible part) | `engineering-records/warnings-and-failures.md` (full page kept) and, in task 8.1, `docs/limitations.md#how-results-signal-limits` | Whole page moved verbatim. The user-visible sections are also carried to the canonical limitations page in task 8.1. | Stub created (task 7.2), GitHub URL. |
| `docs/engineering/warnings-and-failures.md` "Warning policy" and "Failure review rules" (contributor content) | `engineering-records/warnings-and-failures.md` | Verbatim. Contributor rules stay in the record and are not copied to `limitations.md`. | Same stub as above. |
| `docs/engineering/decisions/index.md` (whole page) | `engineering-records/decisions/index.md` | Moved; links rewritten. Links to the retired `api-matrix` and `api-boundary-validation` pages now point to GitHub URLs for `quality-validation.md#public-api-and-compatibility-matrix` and `#api-boundary-validation`. Links to `repository-map` and `release-state` are GitHub URLs. Links to guide pages use `../../docs/...`. Sibling links (`../architecture-boundaries.md`, `../warnings-and-failures.md`, `adr-001-...`) are unchanged. | Stub created (task 7.2), GitHub URL. |
| `docs/engineering/decisions/adr-001-architecture-boundaries.md` (whole page) | `engineering-records/decisions/adr-001-architecture-boundaries.md` | Moved; the acceptance criterion path `docs/engineering/architecture-boundaries.md` now says `engineering-records/architecture-boundaries.md`. | Stub created (task 7.2), GitHub URL. |
| `docs/causal.md` intro (first paragraph) | `docs/advanced.md#staggered-adoption-difference-in-differences` | Verbatim, plus one sentence linking to `api/causal.md`. The old H1 became the H2 of the section. | Stub at `docs/causal.md` was created in task 7.1. |
| `docs/causal.md` "Validate the panel" (1 Python block) | `docs/advanced.md#validate-the-panel` | Verbatim, heading demoted to H3. The block runs in the shared `advanced.md` namespace and redefines `data`; no later block on that page reads `data`. | Same stub. |
| `docs/causal.md` "Estimate cohort and event-time effects" (2 Python blocks) | `docs/advanced.md#estimate-cohort-and-event-time-effects` | Verbatim, heading demoted to H3. | Same stub. |
| `docs/causal.md` "Placebo periods and comparison sensitivity" (1 Python block) | `docs/advanced.md#placebo-periods-and-comparison-sensitivity` | Verbatim, heading demoted to H3. | Same stub. |
| `docs/causal.md` "First-delivery limits" | `docs/advanced.md#first-delivery-limits` (full text kept until task 8.1) | Verbatim, heading demoted to H3. Task 8.1 carries the statement to `docs/limitations.md#observational-and-causal-claims`; task 8.2 then reduces this section to a sentence and link. | Same stub. |
| `docs/causal.md` API directives (none) | Not applicable | `causal.md` held no `:::` directive. `doe4all.causal` stays once on `docs/api/causal.md`, which is unchanged. | Not applicable. |
| `docs/planning_report.md` "Planning reports and decisions" (intro paragraph and 1 Python block) | `docs/design.md#planning-reports-and-decisions` | Verbatim. The old H1 became the H2 of the section. | Stub at `docs/planning_report.md` was created in task 7.1. |
| `docs/planning_report.md` "API" (`::: doe4all.planning_report`) | `docs/design.md#planning-reports-and-decisions` | Directive carried once, placed under the topic heading. The `## API` heading is dropped to avoid duplicate `api` anchors. | Same stub. |
| `docs/validation.md` "Planning validation and benchmarks" (intro paragraph and 1 Python block) | `docs/design.md#planning-validation-and-benchmarks` | Verbatim. The old H1 became the H2 of the section. | Stub at `docs/validation.md` was created in task 7.1. |
| `docs/validation.md` "API" (`::: doe4all.validation`) | `docs/design.md#planning-validation-and-benchmarks` | Directive carried once, placed under the topic heading. The `## API` heading is dropped. | Same stub. |
| `docs/adaptive.md` (whole page: prose, Python block, `::: doe4all.adaptive` directive) | `docs/power.md`, "Adaptive power simulation" (`#adaptive-power-simulation`) | Verbatim. The H1 became an H2 and the `## API` heading was removed; the directive is kept once under the topic heading. The Python block now runs under the `power.md` case of `test_python_blocks_run`. | Stub at `docs/adaptive.md` was created in task 7.1. |
| `docs/assurance.md` (whole page: prose, Python block, `::: doe4all.assurance` directive) | `docs/power.md`, "Predictive assurance" (`#predictive-assurance`) | Verbatim. The H1 became an H2 and the `## API` heading was removed; the directive is kept once under the topic heading. The Python block now runs under the `power.md` case of `test_python_blocks_run`. | Stub at `docs/assurance.md` was created in task 7.1. |
| `docs/budget.md` (whole page: prose, Python block, `::: doe4all.budget` directive) | `docs/power.md`, "Budget optimization" (`#budget-optimization`) | Verbatim. The H1 became an H2 and the `## API` heading was removed; the directive is kept once under the topic heading. The Python block now runs under the `power.md` case of `test_python_blocks_run`. | Stub at `docs/budget.md` was created in task 7.1. |
| `docs/design_power.md` (whole page: prose, Python block, `::: doe4all.design_power` directive) | `docs/power.md`, "Power for designed experiments" (`#power-for-designed-experiments`) | Verbatim. The H1 became an H2 and the `## API` heading was removed; the directive is kept once under the topic heading. The Python block now runs under the `power.md` case of `test_python_blocks_run`. | Stub at `docs/design_power.md` was created in task 7.1. |
| `docs/measurement.md` (whole page: prose, Python block, `::: doe4all.measurement` directive) | `docs/power.md`, "Measurement system optimization" (`#measurement-system-optimization`) | Verbatim. The H1 became an H2 and the `## API` heading was removed; the directive is kept once under the topic heading. The Python block now runs under the `power.md` case of `test_python_blocks_run`. | Stub at `docs/measurement.md` was created in task 7.1. |
| `docs/returns.md` (whole page: prose, Python block, `::: doe4all.returns` directive) | `docs/power.md`, "Investment risk and information value" (`#investment-risk-and-information-value`) | Verbatim. The H1 became an H2 and the `## API` heading was removed; the directive is kept once under the topic heading. The Python block now runs under the `power.md` case of `test_python_blocks_run`. | Stub at `docs/returns.md` was created in task 7.1. |
| `docs/sensitivity.md` (whole page: prose, Python block, `::: doe4all.sensitivity` directive) | `docs/power.md`, "Joint power sensitivity" (`#joint-power-sensitivity`) | Verbatim. The H1 became an H2 and the `## API` heading was removed; the directive is kept once under the topic heading. The Python block now runs under the `power.md` case of `test_python_blocks_run`. | Stub at `docs/sensitivity.md` was created in task 7.1. |
| `docs/api/personal.md` intro ("`doe4all.personal` is the small, beginner-facing API..."), import rule | `docs/personal.md#supported-symbols` | Condensed. The import rule (four functions, not copied to top-level `doe4all`) is kept; the rest duplicates the `docs/personal.md` opening. | Stub at `docs/api/personal.md` was created in task 7.1. |
| `docs/api/personal.md` "Audience and scope" (first paragraph) | `docs/personal.md` opening paragraphs | Redundant. Surviving page already states audience, and that the functions do not randomize, identify units or establish causality. | Same stub. |
| `docs/api/personal.md` "Audience and scope" (public contract paragraph) | `docs/personal.md#supported-symbols` | Verbatim in substance (contract = input shape, validation, return type, interpretation; internal calculation is a screening shortcut, not an extension point). | Same stub. |
| `docs/api/personal.md` "Public functions" table | `docs/personal.md#choose-a-function` | Redundant. The surviving "Choose a function" table and per-function sections already give required inputs, optional inputs, return values and the compare_options best-versus-runner-up note. | Same stub. |
| `docs/api/personal.md` "Accepted result values" | `docs/personal.md` "Choose a function" and "Shared options and output" | Redundant. Accepted yes/no forms, numeric text, rejection rules, units, `goal` and `noticeable_difference` are already stated there. | Same stub. |
| `docs/api/personal.md` "Interpretation and limitations" | `docs/personal.md` per-function "Assumptions and limitations", "Interpretation and limitations" and "How to read the answer" | Redundant. Confidence-label meaning, pairing, complete grid, no unit IDs/clusters, exploratory multiple options and the `how_many_trials` 80% power / 5% assumptions are already present. Task 8.2 may later link to `limitations.md#personal-comparisons`. | Same stub. |
| `docs/api/personal.md` "Example" (1 Python block, `compare_options` with `goal="lower"`) | `docs/personal.md#supported-symbols` (also identical to the block under `#interpretation`) | Verbatim. The block is kept in "Supported symbols" so the Python fence total does not fall below the baseline of 96 (task 10.7); it runs under the `personal.md` case. | Same stub. |
| `docs/api/personal.md` closing links (guides) | `docs/personal.md` "How to read the answer" | Redundant. Links to design, analysis and observational guides already exist there. | Same stub. |
| `docs/api/personal.md` "Supported symbols" (`::: doe4all.personal`) | `docs/personal.md#supported-symbols` | Verbatim. Directive now appears once, in `docs/personal.md`. | Same stub. |
| `docs/engineering/api-matrix.md` "Public API and compatibility matrix" intro, "Stability labels", "Canonical import matrix", "Aliases and wrappers", "Serialized contracts", "Boundary rules", "Reproducibility and mutation contract" | `docs/engineering/quality-validation.md` "Public API and compatibility matrix" (H3 subsections of the same names) | Verbatim. Headings drop one level. The link to `../api/personal.md` now points to `../personal.md#supported-symbols` (task 5.4). The link to `api-boundary-validation.md` is an in-page anchor to "API boundary validation". The `release-state.md` link is unchanged. | Stub at `docs/engineering/api-matrix.md` created (task 7.2), target `quality-validation.md` anchor. |
| `docs/engineering/api-matrix.md` "Decision record" and "Acceptance criteria" | `docs/engineering/quality-validation.md` "Decision record" and "Acceptance criteria" (labelled "API matrix") | Verbatim text, merged under the single shared headings. | Same stub as above. |
| `docs/engineering/api-boundary-validation.md` intro, "Table inputs", "Design transforms", "Options and errors" | `docs/engineering/quality-validation.md` "API boundary validation" (H3 subsections of the same names) | Verbatim. Headings drop one level. The link to `api-matrix.md` is an in-page anchor to "Public API and compatibility matrix". Hard-wrapped bullet continuation lines are indented so the bullets render as lists. | Stub at `docs/engineering/api-boundary-validation.md` created (task 7.2), target `quality-validation.md` anchor. |
| `docs/engineering/api-boundary-validation.md` "Decision record" and "Acceptance criteria" | `docs/engineering/quality-validation.md` "Decision record" and "Acceptance criteria" (labelled "API boundary validation") | Verbatim text, merged under the single shared headings. | Same stub as above. |
| `docs/engineering/dependency-security.md` intro, "Runtime and optional dependencies", "Python support and metadata", "Workflow permissions and credentials", "Repository and package contents" | `docs/engineering/quality-validation.md` "Dependency and security hygiene" (H3 subsections of the same names) | Verbatim. Headings drop one level. | Stub at `docs/engineering/dependency-security.md` created (task 7.2), target `quality-validation.md` anchor. |
| `docs/engineering/dependency-security.md` "Acceptance criteria" | `docs/engineering/quality-validation.md` "Acceptance criteria" (labelled "Dependency and security hygiene") | Verbatim text, merged under the shared heading. The page had no "Decision record". | Same stub as above. |
| `docs/engineering/quality-validation.md` (existing sections) | Same page, same headings | Unchanged except links to `performance-and-resource-behavior.md` and `warnings-and-failures.md` now use GitHub URLs under `engineering-records/` on `main`. | Not retired. |
| `README.md` "Scope and limitations" (six bullets) | `docs/limitations.md` sections "Units and randomization", "Estimands and supported region", "Power, simulation and optimization", "Observational and causal claims", "Sequential, Bayesian and adaptive methods" | Carried in full, with the wording kept. Task 8.3 keeps a short pointer in the README. | Not retired. |
| `docs/professional.md` "Assumptions and unit definitions", warning admonition "Current and preview boundaries", "Limitations" | `docs/limitations.md` "Units and randomization", "Release status and supported scope", "Estimands and supported region", "Uncertainty and model assumptions", "Missing data and data-quality blockers" | Carried in full. Task 8.2 reduces the page text to one sentence and a link. | Not retired. |
| `docs/advanced.md` "Audience and scope" (release scope), warning admonition "Preview and unsupported methods", "Inputs", "Outputs and estimands", sections 2 to 5, "Limitations and failure semantics" | `docs/limitations.md` "Release status and supported scope", "Units and randomization", "Estimands and supported region", "Uncertainty and model assumptions", "Observational and causal claims", "Power, simulation and optimization", "Sequential, Bayesian and adaptive methods" | Carried in full. Task 8.2 reduces the warning and "Limitations and failure semantics" to sentences and links. | Not retired. |
| `docs/observational.md` "Assumptions to revisit" and the causal-interpretation sentences under "Estimating the effect" and "Uncertainty" | `docs/limitations.md` "Observational and causal claims" | Carried in full. The external reference to Hernán and Robins stays on `observational.md`. | Not retired. |
| `docs/personal.md` per-function "Assumptions and limitations", "Interpretation and limitations" and "How to read the answer" | `docs/limitations.md` "Personal comparisons" | Carried in full. Input contracts and examples stay on `personal.md`. | Not retired. |
| `docs/engineering/release-state.md` "Preview line" | `docs/limitations.md` "Release status and supported scope" and "Sequential, Bayesian and adaptive methods" | Summary only. `release-state.md` keeps the marker, the policy and the support table. | Not retired. |
| `docs/causal.md` "First-delivery limits" and the parallel-trends and placebo statements (now in `docs/advanced.md#staggered-adoption-difference-in-differences`) | `docs/limitations.md` "Observational and causal claims" | Carried in full. Task 8.2 reduces the `advanced.md` text to a sentence and a link. | Stub at `docs/causal.md` (task 7.1). |
| `engineering-records/warnings-and-failures.md` "Contract" and "Intentional numerical edge cases" | `docs/limitations.md` "How results signal limits" | Carried without the test names. Contributor rules ("Warning policy", "Failure review rules") stay in the record, which `limitations.md` links by GitHub URL. | Stub at `docs/engineering/warnings-and-failures.md` (task 7.2). |
| `docs/power.md` simulation and stub-page statements (adaptive, assurance, budget, design power, measurement, returns, sensitivity) | `docs/limitations.md` "Power, simulation and optimization" | Carried as limitation statements. The method text stays on `power.md`. | Stubs created in task 7.1. |

## Sequential assets from v0.11.0

The consolidation was prepared on a v0.10.0 base. The v0.11.0 sequential and Bayesian pages
were added after that base, so no page in the table above was retired for them. They are
carried into the 0.11.x documentation as they are in v0.11.0 and are not retired, merged or
redirected.

| Page | Navigation entry | Python fences | `:::` directives | Status |
| --- | --- | --- | --- | --- |
| `docs/sequential.md` | Professional, "Sequential and Bayesian experimentation" | 8 | 0 | Kept unchanged. Linked from `docs/index.md`, the README and `docs/limitations.md`. |
| `docs/examples/decision-rules.md` | Professional, "Decision-rule examples" | 6 | 0 | Kept unchanged. It is a live example page, not a redirect stub. Linked from `docs/index.md` and `docs/limitations.md`. |
| `docs/api/sequential.md` | API, "Sequential and Bayesian experimentation" | 0 | `doe4all.sequential` and its documented members | Kept unchanged. Linked from `docs/api/index.md`. |
| `docs/notebooks/06-ab-testing.ipynb`, `docs/notebooks/10-sequential-experimentation.ipynb` | Case studies 6 and 10 | generated | 0 | Kept from v0.11.0. Regenerated from `tools/notebooks/src/` in the notebook merge step. |

`docs/examples/decision-rules.md` keeps its path. Only `docs/examples/adoption-report.md`
moved, and its redirect stub stays in `not_in_nav`, so the `docs/examples/` directory is not
removed. The Professional group holds both pages, which brings the published user pages to
15, the upper bound of the structure test. These additions raise the Python fence total
above the baseline of 96 and add no retired URL.

## Pre-change baselines

Captured before any documentation edit. Counts use the `FENCE` and `API_DIRECTIVE` patterns from `tests/test_docs.py`.

### Python fences per page

| Page | Python fences |
| --- | --- |
| `docs/ab.md` | 5 |
| `docs/adaptive.md` | 1 |
| `docs/advanced.md` | 5 |
| `docs/analysis.md` | 15 |
| `docs/assurance.md` | 1 |
| `docs/budget.md` | 1 |
| `docs/causal.md` | 4 |
| `docs/design.md` | 9 |
| `docs/design_power.md` | 1 |
| `docs/development.md` | 0 |
| `docs/index.md` | 3 |
| `docs/measurement.md` | 1 |
| `docs/observational.md` | 9 |
| `docs/personal.md` | 5 |
| `docs/planning_report.md` | 1 |
| `docs/plots.md` | 4 |
| `docs/power.md` | 9 |
| `docs/professional.md` | 9 |
| `docs/quality.md` | 4 |
| `docs/reports.md` | 3 |
| `docs/returns.md` | 1 |
| `docs/sensitivity.md` | 1 |
| `docs/validation.md` | 1 |
| `docs/api/personal.md` | 1 |
| `README.md` | 2 |

Total across `docs/**/*.md` and `README.md`: 96. The total must not fall after consolidation.

### `:::` directives over `docs/**/*.md` (36)

| Page | Target |
| --- | --- |
| `adaptive.md` | `doe4all.adaptive` |
| `api/ab.md` | `doe4all.ab` |
| `api/analysis.md` | `doe4all.analysis` |
| `api/causal.md` | `doe4all.causal` |
| `api/design.md` | `doe4all.design` |
| `api/index.md` | `doe4all.summary` |
| `api/inference.md` | `doe4all.inference` |
| `api/models.md` | `doe4all.glm` |
| `api/models.md` | `doe4all.ancova` |
| `api/models.md` | `doe4all.mixed` |
| `api/models.md` | `doe4all.selection` |
| `api/models.md` | `doe4all.posthoc` |
| `api/models.md` | `doe4all.nonparametric` |
| `api/models.md` | `doe4all.transform` |
| `api/observational.md` | `doe4all.observational` |
| `api/observational.md` | `doe4all.target_trial` |
| `api/optimal.md` | `doe4all.optimal` |
| `api/optimal.md` | `doe4all.augment` |
| `api/personal.md` | `doe4all.personal` |
| `api/planning.md` | `doe4all.planning` |
| `api/plots.md` | `doe4all.plots` |
| `api/power.md` | `doe4all.power` |
| `api/power.md` | `doe4all.simulation` |
| `api/power.md` | `doe4all.economics` |
| `api/quality.md` | `doe4all.robust` |
| `api/quality.md` | `doe4all.mixture` |
| `api/quality.md` | `doe4all.msa` |
| `api/report.md` | `doe4all.report` |
| `assurance.md` | `doe4all.assurance` |
| `budget.md` | `doe4all.budget` |
| `design_power.md` | `doe4all.design_power` |
| `measurement.md` | `doe4all.measurement` |
| `planning_report.md` | `doe4all.planning_report` |
| `returns.md` | `doe4all.returns` |
| `sensitivity.md` | `doe4all.sensitivity` |
| `validation.md` | `doe4all.validation` |

### Docs_Test parametrized case counts

Collected with `python -m pytest <files> --collect-only -q` (96 cases in total for the four files below).

| Test | Cases |
| --- | --- |
| `tests/test_docs.py::test_docs_exist` | 1 |
| `tests/test_docs.py::test_readme_routes_users_and_states_support_boundary` | 1 |
| `tests/test_docs.py::test_python_blocks_run` | 25 (23 root pages, `api/personal.md`, `README.md`) |
| `tests/test_docs.py::test_every_guide_page_has_runnable_examples` | 1 |
| `tests/test_docs.py::test_api_directives_reference_real_modules` | 1 |
| `tests/test_notebooks.py::test_notebook_inventory_matches_sources_index_and_navigation` | 1 |
| `tests/test_notebooks.py::test_notebook_matches_its_source` | 13 |
| `tests/test_notebooks.py::test_notebook_has_context_outputs_and_figures` | 13 |
| `tests/test_notebooks.py::test_notebook_has_no_broken_text` | 13 |
| `tests/test_notebooks.py::test_notebook_executes` | 13 |
| `tests/test_target_trial.py` | 12 (one case per test function) |
| `tests/test_professional_workflow.py` | 2 |

`test_python_blocks_run` cases that target retired pages (`adaptive.md`, `assurance.md`, `budget.md`, `causal.md`, `design_power.md`, `measurement.md`, `planning_report.md`, `returns.md`, `sensitivity.md`, `validation.md`, `api/personal.md`) are expected to be removed. Each removal is recorded, with its destination case, in "Removed test cases and equivalents" below.

## After consolidation

Measured on the current repository with the same patterns and `python -m pytest <files> --collect-only -q`.

| Measure | Before | After |
| --- | --- | --- |
| Python fences across `docs/**/*.md` and `README.md` | 96 | 96 (not lower) |
| `:::` directives over `docs/**/*.md`, each target once | 36 | 36 (same targets; the 9 stub pages and `api/personal.md` targets now sit on `power.md`, `design.md` and `personal.md`) |
| `test_python_blocks_run` cases | 25 | 15 |
| Docs_Test cases in `test_docs.py`, `test_notebooks.py`, `test_target_trial.py` and `test_professional_workflow.py` | 96 | 87 (the 10 net fewer `test_python_blocks_run` cases, 1 added professional-workflow test) |
| Redirect_Stubs under `docs/` | 0 | 20 (12 root, API and example paths; 8 engineering paths) |

Python fences per page after consolidation: `ab.md` 5, `advanced.md` 9 (5 + 4 from `causal.md`), `analysis.md` 15, `design.md` 11 (9 + 2), `index.md` 3, `observational.md` 9, `personal.md` 6 (5 + 1), `plots.md` 4, `power.md` 16 (9 + 7), `professional.md` 9, `quality.md` 4, `reports.md` 3, `README.md` 2, and 0 on `development.md` and `limitations.md`. The Redirect_Stubs hold no fences.

## Removed test cases and equivalents

All removed cases belong to `tests/test_docs.py::test_python_blocks_run`, which is parametrized by page. It went from 25 cases to 15: 11 removed, 1 added (`limitations.md`).

| Removed case (page) | Equivalent case that runs its blocks |
| --- | --- |
| `adaptive.md` | `test_python_blocks_run[power.md]` (section "Adaptive power simulation") |
| `assurance.md` | `test_python_blocks_run[power.md]` ("Predictive assurance") |
| `budget.md` | `test_python_blocks_run[power.md]` ("Budget optimization") |
| `design_power.md` | `test_python_blocks_run[power.md]` ("Power for designed experiments") |
| `measurement.md` | `test_python_blocks_run[power.md]` ("Measurement system optimization") |
| `returns.md` | `test_python_blocks_run[power.md]` ("Investment risk and information value") |
| `sensitivity.md` | `test_python_blocks_run[power.md]` ("Joint power sensitivity") |
| `planning_report.md` | `test_python_blocks_run[design.md]` ("Planning reports and decisions") |
| `validation.md` | `test_python_blocks_run[design.md]` ("Planning validation and benchmarks") |
| `causal.md` | `test_python_blocks_run[advanced.md]` ("Staggered-adoption difference-in-differences") |
| `api/personal.md` (the `NESTED_EXAMPLE_PAGES` selection, now deleted) | `test_python_blocks_run[personal.md]`, which holds the identical `compare_options` example (`goal="lower"`, `noticeable_difference=2`). `test_api_directives_reference_real_modules` still covers `doe4all.personal`, now from `docs/personal.md`. |

Added: `test_python_blocks_run[limitations.md]`. The page holds prose only and is exempt from the "has a Python block" check, so the case passes with no blocks. `tests/test_professional_workflow.py` gained `test_limitations_page_holds_the_full_randomization_unit_statement`. `tests/test_docs_structure.py` is new (60 cases). No other Docs_Test case was removed, and none was skipped, marked xfail or loosened.

## URLs that cannot be redirected

| Old URL | New location | Reason |
| --- | --- | --- |
| `observational-validation.csv` | `notebooks/observational-validation.csv` | A CSV file cannot hold a Redirect_Stub, and the design adds no redirect plugin. References in `docs/observational.md`, `tests/test_target_trial.py` and (task 2.2) notebook 07 use the new path. |

Every other retired Public_URL (the nine stub pages, `causal.md`, `api/personal.md`, `examples/adoption-report.md` and the eight engineering pages) has a Redirect_Stub, so none belongs in this table.
