# Changelog

All notable changes to doe4all are recorded here. The project is alpha software, so
minor releases may include API changes before `1.0.0`.

## [Unreleased]

## [0.11.1] - 2027-01-01

### Changed

- Version metadata, citation, security policy, release-state page and release checks now
  declare `0.11.1` as the current release and `0.11.0` as the previous release. The
  sequential and Bayesian functionality released in 0.11.0 stays exploratory where it
  is uncalibrated.

- Documentation consolidation reduces the published guides to 14 user pages plus three
  engineering pages, without changing anything under `doe4all/`. The sequential and
  Bayesian guide, its API page and the decision-rule examples remain in the navigation.
  - New `docs/limitations.md` is the single full statement of limitations and assumptions.
    The README and the Personal, Professional, Advanced, Observational and release-state pages
    now keep one summary sentence and link to it.
  - Merged user pages: `adaptive`, `assurance`, `budget`, `design_power`, `measurement`,
    `returns` and `sensitivity` are now sections of `power.md`. `planning_report` and
    `validation` are now sections of `design.md`. `causal` is now a section of `advanced.md`.
    `api/personal` is now the "Supported symbols" section of `personal.md`.
  - Merged engineering pages: `engineering/api-matrix`, `engineering/api-boundary-validation`
    and `engineering/dependency-security` are now sections of
    `engineering/quality-validation.md`. The published engineering pages are
    `repository-map`, `release-state` and `quality-validation`.
  - Relocated engineering pages: `architecture-boundaries`,
    `performance-and-resource-behavior`, `warnings-and-failures`, `decisions/index` and
    `decisions/adr-001-architecture-boundaries` moved to the unpublished `engineering-records/`
    directory, which `CONTRIBUTING.md` links. The content inventory is
    `engineering-records/docs-consolidation-inventory.md`.
  - Relocated data files: `docs/observational-validation.csv` moved to
    `docs/notebooks/observational-validation.csv` (this URL cannot be redirected), and
    `docs/examples/adoption-report.md` moved to `docs/notebooks/adoption-report.md`.
  - Every retired page URL keeps a redirect stub that is excluded from the navigation.
    Documentation structure tests in `tests/test_docs_structure.py` check redirects, links,
    API directives and the single limitations statement.

- CI now exercises every supported Python version, validates clean source and wheel
  installations in isolation, checks release metadata, and requires explicit confirmation
  before TestPyPI or GitHub Pages deployment.

- Dependency, package-content and workflow checks now keep optional features isolated,
  validate the Poetry lock and metadata, and reject local assistant or generated artifacts
  from CI and distributions.

- Runtime behavior is unchanged from 0.11.0. Stricter boundary validation, stable
  `assign_variants` ordering and additional numerical warnings are not part of this
  release.

## [0.11.0] - 2027-01-01

### Added

- Sequential protocols that retain the fixed-horizon A/B analysis as the default and
  explicitly select precision adjustment, scheduled monitoring or Bayesian conversion
  decisions.
- Assignment-unit precision and ratio-metric analysis with pre-treatment history,
  missingness counts, practical thresholds and guardrail-aware decision rules.
- Planned 50%, 75% and 100% monitoring with Lan--DeMets alpha spending,
  O'Brien--Fleming-type boundaries, resumable state and exploratory handling for
  unscheduled or uncalibrated looks.
- Beta-binomial posterior probabilities, credible intervals, expected loss and
  prior/threshold/loss sensitivity for conversion metrics.
- Shareable sequential reports in Markdown and HTML, including protocol, data quality,
  estimates, stopping state, posterior/loss tables, limitations and next action.

### Documentation

- Added the sequential and Bayesian experimentation guide and API reference.
- Added decision-rule examples for adoption, guardrail harm, inconclusive evidence,
  review-data blockers and exploratory segments.
- Released the sequential and Bayesian workflow with fixed-horizon preservation,
  planned monitoring, Bayesian decisions, staged design history and confirmation.

## [0.10.0]

### Added

- Fixed-horizon A/B testing interface with separate planning, assignment, observation,
  audit and analysis steps.
- Conversion score intervals, Welch mean comparisons, Holm-adjusted contrast families,
  SRM checks, A/A diagnostics, guardrails and original-assignment decisions.

## [0.9.0]

### Added

- Staggered-adoption difference-in-differences for permanent treatment panels.
- Unit-period validation, first-adoption cohorts, not-yet-treated and never-treated controls,
  cluster-aware uncertainty, event-time aggregation and placebo periods.
- Causal-inference documentation and tests for the 2x2 reduction and invalid comparison groups.

## [0.8.0]

### Added

- Target-trial protocols and observational reports with support checks, fixed-scale
  balance, effective sample size, separate matched populations and loss tables.
- ATE and ATT inverse-probability weighting, refitted bootstrap and cross-fitted
  AIPW for ATE with influence-function intervals.
- Sensitivity to calipers, extreme weights, excluded people, hidden confounders
  and missing outcomes. Case 07 includes simulation results and a DoubleML check.

### Changed

- Nearest propensity matching uses an ordered search with original-row tie breaking.

## [0.7.9]

### Added

- Planning validation and benchmarks with `validate_plans`, `benchmark_planning`.

## [0.7.8]

### Added

- Planning reports and decisions with `PlanningReport`, `create_planning_report`, `interpret_planning`.

## [0.7.7]

### Added

- Predictive assurance with `AssuranceResult`, `assurance`.

## [0.7.6]

### Added

- Investment risk and information value with `investment_analysis`.

## [0.7.5]

### Added

- Measurement system optimization with `optimize_measurement`.

## [0.7.4]

### Added

- Adaptive power simulation with `SimulationCheck`, `StudyOutcome`, `simulate_studies`, `simulate_trial`.

## [0.7.3]

### Added

- Power for designed experiments with `design_power`, `anova_power`.

## [0.7.2]

### Added

- Joint power sensitivity with `power_sensitivity`, `sensitivity_drivers`.

## [0.7.1]

### Added

- Budget optimization with `BudgetOptimization`, `minimum_detectable_effect`, `optimize_budget`.

## [0.7.0]

### Added

- Compare two-arm experiments by cost, power and precision with a budget limit and a resource estimate for the target power.
- Simulate randomized blocks, repeated runs within assignment units, losses, noise and batch shifts with failure counts and Monte Carlo intervals.
- Calculate net benefit and break-even volume and compare reading, part and instrument costs using crossed gauge R&R.

## [0.6.0] - 2026-12-31
### Added
- Added reproducible experiment reports built from the existing audit, analysis and interpretation objects.
- Added Markdown, self-contained HTML, static PDF and Excel exporters with independent optional dependencies.
- Added confounding maps, response-surface views with units and region context, and report figure helpers.
- Added documented process, field, digital-product and authorized real-data cases with dictionaries, provenance, licenses and seeds.

## [0.5.0] - 2026-12-31

### Added

- Added automatic design recognition from study cards and executed data, including
  alternatives for ambiguous replication and detection of blocks and center points.
- Added structured experiment audits for missing cells, pseudoreplication, unit crossings,
  non-estimable terms, plan changes and independent-replicate identification.
- Added process and model audits with execution order, blocks, lag, residual influence,
  reproducible process simulations, sensitivity analysis and validation by independent unit.
- Added traceable natural-language interpretation with practical-effect decisions,
  confirm/expand/review actions and separate mean and new-unit prediction intervals.
- Added complete residual, execution-order and influence plots.

### Documentation

- Updated the README with runnable 0.5.0 diagnosis, audit, interpretation and validation
  examples and their outputs.

## [0.4.2] - 2026-12-31

### Added

- Added PRESS residuals and leave-one-independent-unit-out cross-validation.
- Added arbitrary linear contrast tables with adjusted p-values and confidence intervals.
- Added optional mixed-model results and variance components to `AnalysisResult`.
- Added model-validation examples and tests for the advanced analysis APIs.

## [0.4.1] - 2026-12-31

### Added

- Added balanced generalized subsets for mixed-level factorial grids.
- Added blocked full factorials and blocked central-composite designs.
- Added repeated center points for pure-error estimation.
- Added constrained extreme-vertices mixture designs.
- Added supersaturated screening designs.
- Added unit-hypercube sample scaling to natural factor bounds.

### Documentation

- Expanded the personal experiments guide with a function chooser, workflow, lower-is-better
  example, output interpretation and common data mistakes.
- Improved the README with the advanced-analysis quickstart, input requirements, dynamic
  badges, current release status, execution outputs and clearer limitations.
- Changed the analysis-report example to print its result tables instead of showing only
  non-executed expressions.
- Removed the separate version-verification command from the README.
- Simplified README availability wording now that the documented APIs are part of the release.

## [0.4.0] - 2026-12-31

### Added

- Added `analyze_experiment` for imported experiment tables with ANOVA, effect sizes,
  practical-difference thresholds, randomization-unit checks and model-based comparisons.
- Added `simple_effects` with simultaneous confidence intervals and adjusted p-values for
  factor comparisons within observed levels of other factors.
- Added missing-cell, disconnected-factor and non-estimable-term diagnostics, including
  residual degrees of freedom and warnings when an interaction cannot be separated.
- Added planned contrasts with labels, preplanned-versus-exploratory status and global
  comparison families.
- Added categorical and continuous factor declarations, linear trend summaries and
  natural-unit comparisons.
- Added covariate-adjusted comparisons and adjusted means.
- Added residual diagnostics, Shapiro-Wilk and Levene checks, lack-of-fit summaries,
  leverage, Cook's distance and pure-error reporting.
- Added practical-effect classifications: clear practical effect, statistically clear
  but small, practically large but inconclusive, and no clear effect.
- Added repeated-observation checks for declared randomization units and error-unit
  aggregation for block and split-plot comparisons.

### Documentation

- Added the advanced inference API reference and analysis guide examples.
- Updated the README, API index and roadmap for the restricted-design extensions.
- CI now requires a `CHANGELOG.md` entry for user-facing source or documentation changes.

## [0.3.1] - 2026-12-31

### Fixed

- Planning proposals now reject candidate designs that violate factor limits,
  prohibited levels or prohibited combinations.
- Interaction planning allocates enough runs for the requested main-effect and
  two-factor-interaction model before trying a D-optimal candidate.
- Decimal run costs no longer lose an available run because of float floor-division
  rounding.
- Optimal-design searches accept full-rank designs whose determinant is small only
  because the factor units are small.

### Changed

- Screening proposals use declared working levels, while response-surface proposals
  use declared physical limits when available.
- Central-composite and Box-Behnken factor counts now use the same integer validation as
  the other design generators.
- Positive numeric arguments reject infinite values, including axial-point constants.
- New study cards and citation metadata report version `0.3.1`.

### Documentation

- Updated the observational-study and sequential-experimentation notebooks with clearer
  warnings, retained historical responses and common-grid prediction comparisons.

## [0.3.0] - 2026-12-31

### Added

- Versioned study cards with factor metadata, physical limits, prohibited combinations,
  change costs, budgets and preplanned versus exploratory analysis fields.
- Budget-aware design proposals and comparison reports for factorial, fractional,
  screening, response-surface and D-optimal candidates.
- Randomized replicated factorial run sheets with `run` and `replicate` identifiers.
- CSV and JSON export for run sheets, study cards and design comparisons.
- Partially crossed, nested, mixture-process and batch design helpers.
- Alias-extension reporting for single-factor foldovers such as `D = ABC`.
- Default exclusion of run-sheet metadata from design diagnostics.

### Documentation

- Added the design planning API reference and an end-to-end temperature-pressure example.
- Standardized public examples on `import doe4all as doe`.
- Improved the README with installation guidance, scope, limitations and release links.
- Added contributor and citation metadata.

## [0.2.1]

- Corrected statistical edge cases and expanded analysis, observational, simulation and
  notebook coverage.
- Strengthened CI, documentation, packaging and release checks.

## [0.2.0]

- Added personal experiment helpers and the associated quickstart notebook.
- Expanded the technical design, analysis and model APIs.

[Unreleased]: https://github.com/JEstebanMejiaV/doe4all/compare/v0.11.1...HEAD
[0.11.1]: https://github.com/JEstebanMejiaV/doe4all/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.11.0
[0.10.0]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.10.0
[0.5.0]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.5.0
[0.4.2]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.4.2
[0.4.1]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.4.1
[0.4.0]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.4.0
[0.3.1]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.3.1
[0.3.0]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.3.0
[0.2.1]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.2.1
[0.2.0]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.2.0
