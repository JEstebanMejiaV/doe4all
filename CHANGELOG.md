# Changelog

All notable changes to doe4all are recorded here. The project is alpha software, so
minor releases may include API changes before `1.0.0`.

## [Unreleased]

- Improve the README with installation guidance, scope, limitations and release links.
- Add contributor and citation metadata.

## [0.3.0] - Unreleased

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

## [0.2.1]

- Corrected statistical edge cases and expanded analysis, observational, simulation and
  notebook coverage.
- Strengthened CI, documentation, packaging and release checks.

## [0.2.0]

- Added personal experiment helpers and the associated quickstart notebook.
- Expanded the technical design, analysis and model APIs.

[Unreleased]: https://github.com/JEstebanMejiaV/doe4all/compare/v0.2.1...HEAD
[0.3.0]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.3.0
[0.2.1]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.2.1
[0.2.0]: https://github.com/JEstebanMejiaV/doe4all/releases/tag/v0.2.0
