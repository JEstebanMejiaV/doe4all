# Implementation Plan: doe-library

## Overview

Extend the existing doe4all package (Python 3.10 or later, numpy, pandas, scipy) into a complete design of experiments library. Work proceeds from shared internals, to design generators, to analysis, power and observational modules, then plots and package integration. Property-based tests use Hypothesis with at least 100 examples. Tasks marked with `*` are optional.

## Tasks

- [x] 1. Set up shared internals and project configuration
  - [x] 1.1 Create `_validate.py` and `_tables.py`
    - Add argument-checking helpers that raise `ValueError`, `TypeError` or `KeyError` with messages naming the argument
    - Add constant tables: Plackett-Burman generator rows, Taguchi arrays (L4, L8, L9, L12, L16, L18), BIBD parameter catalog
    - _Requirements: 14.3, 14.7, 2.3, 3.4_
  - [x] 1.2 Create `_formula.py`
    - Parse main effects, `A:B`, `A*B` and `I(A**2)` terms and build model matrices from a DataFrame
    - Raise `KeyError` for columns not in the data
    - _Requirements: 9.1, 7.8_
  - [x] 1.3 Create `_linmodel.py`
    - Implement OLS with QR pivoting returning coefficients, standard errors, residuals, leverage and rank
    - Raise `ValueError` listing aliased terms when the model matrix is rank deficient
    - _Requirements: 9.1, 9.2, 9.6_
  - [x] 1.4 Update `pyproject.toml` and test configuration
    - Add `hypothesis` and `pytest` to dev dependencies, add `matplotlib` as an optional `plots` extra
    - Add a Hypothesis profile with `max_examples=100` in `tests/conftest.py`
    - _Requirements: 14.2_

- [x] 2. Implement factorial and screening designs
  - [x] 2.1 Extend `full_factorial` with `replicates`
    - Keep the existing behavior, add the replicates argument and level validation
    - _Requirements: 1.1, 1.2, 1.6, 1.8_
  - [x] 2.2 Implement `resolution` and `alias_structure`, and harden `fractional_factorial`
    - Compute the defining relation by symmetric difference of generator words
    - Raise `ValueError` naming any word that uses a non-base letter
    - _Requirements: 1.3, 1.4, 1.5, 1.7_
  - [x] 2.3 Implement `plackett_burman`, `taguchi` and `definitive_screening`
    - Raise `ValueError` stating the supported maximum when k is too large
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_
  - [ ]* 2.4 Write property test for full factorial completeness
    - **Property 1: Full factorial completeness**
    - **Validates: Requirements 1.1, 1.2, 1.6**
  - [ ]* 2.5 Write property test for fractional factorial generator relation
    - **Property 2: Fractional factorial generator relation**
    - **Validates: Requirements 1.3**
  - [ ]* 2.6 Write property test for resolution and aliasing
    - **Property 3: Resolution and aliasing consistency**
    - **Validates: Requirements 1.4, 1.5**
  - [ ]* 2.7 Write property test for orthogonal screening designs
    - **Property 4: Orthogonal screening designs**
    - **Validates: Requirements 2.1, 2.2, 2.4**
  - [ ]* 2.8 Write example and edge-case tests for factorial and screening designs
    - Taguchi arrays shape and orthogonality, invalid generator word, empty factor, screening k above maximum
    - _Requirements: 1.7, 1.8, 2.3, 2.5_

- [x] 3. Implement blocked and restricted-randomization designs
  - [x] 3.1 Implement `randomized_block`, `latin_square`, `graeco_latin` and `bibd`
    - Raise `ValueError` when the requested design does not exist
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.7_
  - [x] 3.2 Implement `confound_blocks` and `split_plot`
    - Add `block` and `whole_plot` columns respectively
    - _Requirements: 3.5, 3.6_
  - [ ]* 3.3 Write property test for blocked and square structure
    - **Property 5: Blocked and square structure**
    - **Validates: Requirements 3.1, 3.2, 3.3**
  - [ ]* 3.4 Write property test for confounding and split-plot structure
    - **Property 6: Confounding and split-plot structure**
    - **Validates: Requirements 3.5, 3.6**
  - [ ]* 3.5 Write example and edge-case tests for blocked designs
    - BIBD parameter sets, Graeco-Latin for n=2 and n=6, nonexistent BIBD
    - _Requirements: 3.4, 3.7_

- [x] 4. Implement response surface, mixture, space-filling and optimal designs
  - [x] 4.1 Extend `central_composite` and `box_behnken` with input validation
    - Raise `ValueError` stating the minimum k
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.8_
  - [x] 4.2 Implement `simplex_lattice`, `simplex_centroid` and `latin_hypercube`
    - _Requirements: 4.5, 4.6, 4.7_
  - [x] 4.3 Implement `d_optimal` with `DOptimalResult`
    - Fedorov exchange with seeded random starts; raise `ValueError` if n_runs is below the parameter count
    - _Requirements: 5.1, 5.2, 5.3, 5.4_
  - [ ]* 4.4 Write property test for response surface geometry
    - **Property 7: Response surface geometry**
    - **Validates: Requirements 4.1, 4.2, 4.3, 4.4**
  - [ ]* 4.5 Write property test for mixture designs
    - **Property 8: Mixture designs sum to one**
    - **Validates: Requirements 4.5, 4.6**
  - [ ]* 4.6 Write property test for Latin hypercube stratification
    - **Property 9: Latin hypercube stratification**
    - **Validates: Requirements 4.7**
  - [ ]* 4.7 Write property test for D-optimal selection
    - **Property 10: D-optimal selection**
    - **Validates: Requirements 5.1, 5.2**
  - [ ]* 4.8 Write edge-case tests for k minimums and D-optimal run count
    - _Requirements: 4.8, 5.4_

- [x] 5. Implement randomization, evaluation and coding
  - [x] 5.1 Extend `randomize` with a run column, replicates validation and seeded shuffling
    - _Requirements: 6.1, 6.2, 6.3, 6.7_
  - [x] 5.2 Implement `evaluate_design` and `DesignReport`
    - Report run count, maximum absolute pairwise correlation and D-efficiency
    - _Requirements: 6.4_
  - [x] 5.3 Implement `encode` and `decode`
    - _Requirements: 6.5, 6.6_
  - [ ]* 5.4 Write property test for randomization
    - **Property 12: Randomization is a permutation**
    - **Validates: Requirements 6.1, 6.2**
  - [ ]* 5.5 Write property test for design evaluation
    - **Property 13: Design evaluation metrics**
    - **Validates: Requirements 6.4**
  - [ ]* 5.6 Write property test for coding round trip
    - **Property 14: Coding round trip**
    - **Validates: Requirements 6.5, 6.6**
  - [ ]* 5.7 Write edge-case test for replicates below 1
    - _Requirements: 6.7_

- [x] 6. Checkpoint: design generators
  - Run `pytest` and confirm all design tests pass, ask the user if questions arise.

- [x] 7. Implement analysis
  - [x] 7.1 Implement `anova` (multi-factor, block and split-plot) and keep `anova_oneway`
    - Include total and residual rows; raise errors for single-level factors, no residual df and missing columns
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8_
  - [x] 7.2 Extend `factorial_effects` validation and implement `lenth`
    - Return `LenthResult` with PSE, margin of error and active effects
    - _Requirements: 8.1, 8.2, 8.5, 8.6_
  - [x] 7.3 Implement `tukey` and `dunnett`
    - Wrap scipy and return adjusted p-values and confidence intervals as DataFrames
    - _Requirements: 8.3, 8.4_
  - [x] 7.4 Implement `fit`, `diagnostics` and `check_assumptions` with `FitResult`
    - _Requirements: 9.1, 9.2, 9.3, 9.6_
  - [x] 7.5 Implement `curvature_test` and `lack_of_fit`
    - _Requirements: 9.4, 9.5_
  - [x] 7.6 Implement `rsm_fit`, `RSMResult` and `steepest_path`
    - Compute the stationary point, classify it from eigenvalues, generate the ascent or descent path
    - _Requirements: 10.1, 10.2, 10.3, 10.4_
  - [x] 7.7 Implement `desirability` and `Target`
    - Derringer-Suich functions with multi-start bounded optimization
    - _Requirements: 10.5_
  - [ ]* 7.8 Write property test for ANOVA decomposition
    - **Property 15: ANOVA decomposition and reference equivalence**
    - **Validates: Requirements 7.1, 7.2, 7.4**
  - [ ]* 7.9 Write property test for effect recovery
    - **Property 16: Effect recovery**
    - **Validates: Requirements 8.1**
  - [ ]* 7.10 Write property test for Lenth scale equivariance
    - **Property 17: Lenth scale equivariance**
    - **Validates: Requirements 8.2**
  - [ ]* 7.11 Write property test for post-hoc equivalence with scipy
    - **Property 18: Post-hoc equivalence with scipy**
    - **Validates: Requirements 8.3, 8.4**
  - [ ]* 7.12 Write property test for least-squares equivalence
    - **Property 19: Least-squares equivalence**
    - **Validates: Requirements 9.1, 10.1**
  - [ ]* 7.13 Write property test for diagnostic identities
    - **Property 20: Diagnostic identities**
    - **Validates: Requirements 9.2**
  - [ ]* 7.14 Write property test for lack-of-fit decomposition
    - **Property 21: Lack-of-fit decomposition**
    - **Validates: Requirements 9.5**
  - [ ]* 7.15 Write property test for stationary point and path
    - **Property 22: Stationary point and path**
    - **Validates: Requirements 10.2, 10.3, 10.4**
  - [ ]* 7.16 Write property test for desirability optimum
    - **Property 23: Desirability optimum**
    - **Validates: Requirements 10.5**
  - [ ]* 7.17 Write example and edge-case tests for analysis
    - Split-plot ANOVA example, block term, curvature example, assumption tests against scipy, and every analysis error case
    - _Requirements: 7.3, 7.5, 7.6, 7.7, 7.8, 8.5, 8.6, 9.3, 9.4, 9.6_

- [x] 8. Checkpoint: analysis
  - Run `pytest` and confirm all analysis tests pass, ask the user if questions arise.

- [x] 9. Implement power and sample size
  - [x] 9.1 Create `power.py`
    - Implement `power_ttest`, `sample_size_ttest`, `power_anova`, `sample_size_anova` and `power_factorial` with noncentral t and F distributions
    - Round sample sizes up; raise `ValueError` for alpha or power outside (0, 1)
    - _Requirements: 11.1, 11.2, 11.3, 11.4, 11.5, 11.6_
  - [ ]* 9.2 Write property test for power and sample size consistency
    - **Property 24: Power and sample size consistency**
    - **Validates: Requirements 11.1, 11.2, 11.3, 11.4, 11.5**
  - [ ]* 9.3 Write edge-case tests for invalid alpha and power
    - _Requirements: 11.6_

- [x] 10. Extend observational tools
  - [x] 10.1 Harden `propensity_scores`, `balance_table` and `match_nearest`
    - Validate that both treatment groups are present; keep caliper behavior
    - _Requirements: 12.1, 12.2, 12.3, 12.4, 12.10_
  - [x] 10.2 Implement `ate_aipw`, `ate_stratified` and `diff_in_diff`
    - _Requirements: 12.5, 12.6, 12.8, 12.9_
  - [x] 10.3 Implement `bootstrap_ci`
    - Seeded percentile bootstrap over unit indices
    - _Requirements: 12.7_
  - [ ]* 10.4 Write property test for propensity score bounds
    - **Property 25: Propensity score bounds**
    - **Validates: Requirements 12.1**
  - [ ]* 10.5 Write property test for SMD antisymmetry
    - **Property 26: SMD antisymmetry**
    - **Validates: Requirements 12.2**
  - [ ]* 10.6 Write property test for matching
    - **Property 27: Matching equals brute force**
    - **Validates: Requirements 12.3, 12.4**
  - [ ]* 10.7 Write property test for estimator identities
    - **Property 28: Estimator identities**
    - **Validates: Requirements 12.5, 12.8, 12.9**
  - [ ]* 10.8 Write property test for bootstrap interval ordering
    - **Property 29: Bootstrap interval ordering**
    - **Validates: Requirements 12.7**
  - [ ]* 10.9 Write example and edge-case tests for observational tools
    - AIPW on simulated data, missing treatment group error
    - _Requirements: 12.6, 12.10_

- [x] 11. Implement plots
  - [x] 11.1 Create `plots.py`
    - Implement `normal_plot`, `half_normal_plot`, `main_effects_plot`, `interaction_plot`, `residual_plots`, `contour_plot` and `balance_plot` with a lazy matplotlib import that raises `ImportError` naming the `plots` extra
    - _Requirements: 13.1, 13.2, 13.3, 13.4, 13.5, 13.6_
  - [ ]* 11.2 Write plot tests
    - Use the Agg backend and assert each function returns an Axes or Figure; hide matplotlib to check the `ImportError`
    - _Requirements: 13.1, 13.2, 13.3, 13.4, 13.5, 13.6_

- [x] 12. Integrate the package
  - [x] 12.1 Update `doe4all/__init__.py`
    - Re-export every public function and keep `__all__` in sync
    - _Requirements: 14.1_
  - [x] 12.2 Update `README.md`
    - Add installation instructions and a usage example for design, analysis, power, observational and plots
    - _Requirements: 14.6_
  - [ ]* 12.3 Write property test for seed determinism
    - **Property 11: Seed determinism**
    - **Validates: Requirements 5.3, 6.3, 12.7, 14.4**
  - [ ]* 12.4 Write package smoke tests
    - Every name in `__all__` is importable, has a docstring and type annotations, and is referenced by a test; invalid argument types raise `TypeError` or `ValueError`
    - _Requirements: 14.1, 14.3, 14.5, 14.7_

- [x] 13. Final checkpoint
  - Run the full test suite and confirm it passes, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster first release.
- Each property test is linked to one design property and requires at least 100 Hypothesis examples.
- `poetry.lock` must be regenerated with `poetry lock` after the dependency changes in task 1.4.
- Existing tests in `tests/test_doe4all.py` must keep passing throughout.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "1.3", "1.4"] },
    { "id": 1, "tasks": ["2.1", "7.1", "9.1", "10.1"] },
    { "id": 2, "tasks": ["2.2", "7.2", "10.2"] },
    { "id": 3, "tasks": ["2.3", "7.3", "10.3"] },
    { "id": 4, "tasks": ["3.1", "7.4"] },
    { "id": 5, "tasks": ["3.2", "7.5"] },
    { "id": 6, "tasks": ["4.1", "7.6"] },
    { "id": 7, "tasks": ["4.2", "7.7"] },
    { "id": 8, "tasks": ["4.3", "5.1"] },
    { "id": 9, "tasks": ["5.2"] },
    { "id": 10, "tasks": ["5.3"] },
    { "id": 11, "tasks": ["2.4", "2.5", "2.6", "2.7", "2.8", "3.3", "3.4", "3.5", "4.4", "4.5", "4.6", "4.7", "4.8", "5.4", "5.5", "5.6", "5.7", "7.8", "7.9", "7.10", "7.11", "7.12", "7.13", "7.14", "7.15", "7.16", "7.17", "9.2", "9.3", "10.4", "10.5", "10.6", "10.7", "10.8", "10.9", "11.1"] },
    { "id": 12, "tasks": ["6", "8", "11.2", "12.1"] },
    { "id": 13, "tasks": ["12.2", "12.3", "12.4"] },
    { "id": 14, "tasks": ["13"] }
  ]
}
```
