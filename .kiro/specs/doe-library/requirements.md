# Requirements Document

## Introduction

doe4all is a Python package for the design and analysis of experiments (DOE) and observational studies. An initial version already provides basic factorial, blocked, Latin square and response surface generators, one-way ANOVA, factorial effects and propensity score tools. This spec extends doe4all into a complete DOE library covering the full workflow: generating designs, randomizing and blocking, evaluating design quality, analyzing results, planning sample size, and handling observational data.

All public functions work on pandas DataFrames, are deterministic when a seed is supplied, and depend only on numpy, pandas and scipy (matplotlib is optional for plots).

## Glossary

- **Package**: The doe4all Python package.
- **Design_Module**: The `doe4all.design` module that generates experimental designs.
- **Analysis_Module**: The `doe4all.analysis` module that analyzes experimental results.
- **Power_Module**: The `doe4all.power` module that computes power and sample size.
- **Observational_Module**: The `doe4all.observational` module for non-randomized studies.
- **Plot_Module**: The `doe4all.plots` module that draws diagnostic and effect plots.
- **Design**: A pandas DataFrame in which each row is an experimental run and each column is a factor.
- **Coded_Units**: Factor levels expressed as -1 (low) and +1 (high), with 0 for the center.
- **Factor**: A controlled input variable of an experiment.
- **Response**: The measured outcome of a run.
- **Resolution**: The roman-numeral resolution of a fractional factorial design.
- **Alias_Structure**: The mapping of each effect to the effects it is confounded with.
- **ANOVA_Table**: A DataFrame with sum of squares, degrees of freedom, mean square, F statistic and p-value per source.
- **Seed**: An integer passed to a function to make its random output reproducible.
- **Propensity_Score**: The estimated probability of treatment given covariates.
- **SMD**: Standardized mean difference of a covariate between treated and control groups.

## Requirements

### Requirement 1: Factorial Designs

**User Story:** As an experimenter, I want to generate factorial designs, so that I can study several factors at once.

#### Acceptance Criteria

1. WHEN a mapping of factor names to level lists is supplied, THE Design_Module SHALL return a full factorial Design with one row per combination of levels.
2. WHEN a full factorial Design is requested with a replicates count of n, THE Design_Module SHALL return n copies of every combination.
3. WHEN a generator string such as "a b c abc" is supplied, THE Design_Module SHALL return a two-level fractional factorial Design in Coded_Units.
4. WHEN a fractional factorial Design is generated, THE Design_Module SHALL report its Resolution.
5. WHEN a fractional factorial Design is generated, THE Design_Module SHALL provide its Alias_Structure up to a requested interaction order.
6. WHEN a factor is declared with three or more levels in a mixed-level request, THE Design_Module SHALL return a Design containing every level of that factor.
7. IF a generator word uses a letter that is not a base factor, THEN THE Design_Module SHALL raise a ValueError naming the word.
8. IF a factor has no levels, THEN THE Design_Module SHALL raise a ValueError naming the factor.

### Requirement 2: Screening and Orthogonal Arrays

**User Story:** As an experimenter, I want screening and orthogonal array designs, so that I can find important factors with few runs.

#### Acceptance Criteria

1. WHEN a number of factors up to 11 is supplied for a Plackett-Burman request, THE Design_Module SHALL return a Design in which every pair of columns is orthogonal.
2. WHEN a Plackett-Burman Design is generated, THE Design_Module SHALL return a number of runs that is a multiple of 4 and greater than the number of factors.
3. WHEN a Taguchi orthogonal array name such as "L8" or "L9" is supplied, THE Design_Module SHALL return the corresponding orthogonal array.
4. WHEN a definitive screening design is requested for k factors, THE Design_Module SHALL return a Design with 2k+1 runs in Coded_Units.
5. IF the requested number of factors exceeds what the chosen screening design supports, THEN THE Design_Module SHALL raise a ValueError stating the supported maximum.

### Requirement 3: Blocked and Restricted Randomization Designs

**User Story:** As an experimenter, I want blocked and restricted-randomization designs, so that I can remove nuisance variation.

#### Acceptance Criteria

1. WHEN treatments and a block count are supplied, THE Design_Module SHALL return a randomized complete block Design in which every treatment appears exactly once per block.
2. WHEN a list of treatments is supplied for a Latin square request, THE Design_Module SHALL return a Design in which every treatment appears exactly once in each row and each column.
3. WHEN two sets of treatments of equal size n are supplied and a Graeco-Latin square exists for n, THE Design_Module SHALL return a Design in which each pair of treatments appears exactly once.
4. WHEN a block size smaller than the number of treatments is supplied, THE Design_Module SHALL return a balanced incomplete block Design if one exists for the parameters.
5. WHEN a two-level factorial Design and a confounding effect are supplied, THE Design_Module SHALL assign runs to two blocks so that the effect is confounded with blocks.
6. WHEN hard-to-change and easy-to-change factors are supplied, THE Design_Module SHALL return a split-plot Design with a whole-plot identifier column.
7. IF a requested Latin square, Graeco-Latin square or balanced incomplete block Design does not exist for the supplied parameters, THEN THE Design_Module SHALL raise a ValueError.

### Requirement 4: Response Surface, Mixture and Space-Filling Designs

**User Story:** As an experimenter, I want response surface, mixture and space-filling designs, so that I can model curvature and optimize processes.

#### Acceptance Criteria

1. WHEN k factors are supplied, THE Design_Module SHALL return a central composite Design with cube, axial and center points.
2. WHERE the rotatable option is selected, THE Design_Module SHALL set the axial distance to the fourth root of the number of cube points.
3. WHERE the face-centered option is selected, THE Design_Module SHALL set the axial distance to 1.
4. WHEN k is at least 3, THE Design_Module SHALL return a Box-Behnken Design with the requested number of center points.
5. WHEN a number of mixture components and a lattice degree are supplied, THE Design_Module SHALL return a simplex-lattice Design in which every row sums to 1.
6. WHEN a number of mixture components is supplied for a simplex-centroid request, THE Design_Module SHALL return a Design in which every row sums to 1.
7. WHEN a sample size and number of factors are supplied, THE Design_Module SHALL return a Latin hypercube Design with exactly one point in each of n equal-probability strata per factor.
8. IF k is below the minimum for the requested design type, THEN THE Design_Module SHALL raise a ValueError stating the minimum.

### Requirement 5: Optimal Designs

**User Story:** As an experimenter, I want optimal designs, so that I can run an efficient experiment when standard designs do not fit.

#### Acceptance Criteria

1. WHEN a candidate set, a model formula and a run count are supplied, THE Design_Module SHALL return a D-optimal Design selected from the candidate set.
2. WHEN a D-optimal Design is returned, THE Design_Module SHALL report its D-efficiency.
3. WHEN a Seed is supplied for an optimal design search, THE Design_Module SHALL return the same Design on every call.
4. IF the run count is smaller than the number of model parameters, THEN THE Design_Module SHALL raise a ValueError.

### Requirement 6: Randomization and Design Evaluation

**User Story:** As an experimenter, I want to randomize and evaluate designs, so that I can run them correctly and judge their quality.

#### Acceptance Criteria

1. WHEN a Design is supplied for randomization, THE Design_Module SHALL return the Design with its rows in random order and a run-order column starting at 1.
2. WHEN a replicates count is supplied for randomization, THE Design_Module SHALL repeat the Design that many times before shuffling.
3. WHEN the same Seed is supplied twice, THE Design_Module SHALL return identical randomized Designs.
4. WHEN a coded Design is supplied for evaluation, THE Design_Module SHALL report the run count, the maximum absolute pairwise column correlation and the D-efficiency.
5. WHEN a Design in Coded_Units and a mapping of factor names to low and high values are supplied, THE Design_Module SHALL return the Design in natural units.
6. WHEN a Design in natural units and the same mapping are supplied for coding, THE Design_Module SHALL return the original Coded_Units Design.
7. IF a replicates count is below 1, THEN THE Design_Module SHALL raise a ValueError.

### Requirement 7: ANOVA

**User Story:** As an analyst, I want ANOVA for common designs, so that I can test factor effects on the Response.

#### Acceptance Criteria

1. WHEN a Response and a single factor are supplied, THE Analysis_Module SHALL return a one-way ANOVA_Table.
2. WHEN a Response and two or more factors are supplied, THE Analysis_Module SHALL return a multi-factor ANOVA_Table with main effects and interactions up to a requested order.
3. WHEN a block column is supplied, THE Analysis_Module SHALL include the blocking term in the ANOVA_Table.
4. WHEN an ANOVA_Table is produced, THE Analysis_Module SHALL include the total sum of squares and the residual row.
5. WHEN a design contains a split-plot structure, THE Analysis_Module SHALL test whole-plot effects against the whole-plot error term.
6. IF a factor has fewer than two levels in the data, THEN THE Analysis_Module SHALL raise a ValueError naming the factor.
7. IF the data have no residual degrees of freedom, THEN THE Analysis_Module SHALL raise a ValueError.
8. IF a required column is missing from the data, THEN THE Analysis_Module SHALL raise a KeyError naming the column.

### Requirement 8: Effect Estimation and Post-Hoc Comparisons

**User Story:** As an analyst, I want effect estimation and post-hoc comparisons, so that I can identify which factors and levels matter.

#### Acceptance Criteria

1. WHEN a two-level Design in Coded_Units and a Response are supplied, THE Analysis_Module SHALL return effect estimates for main effects and interactions up to a requested order.
2. WHEN effect estimates from an unreplicated factorial are supplied, THE Analysis_Module SHALL compute Lenth's pseudo standard error and flag effects that exceed the margin of error.
3. WHEN a one-way layout is supplied for Tukey comparison, THE Analysis_Module SHALL return adjusted p-values and confidence intervals for every pair of levels.
4. WHEN a control level is supplied for Dunnett comparison, THE Analysis_Module SHALL return adjusted p-values for every other level against the control.
5. WHEN a Design in Coded_Units is not coded with -1 and +1 only, THE Analysis_Module SHALL raise a ValueError.
6. IF the Response length differs from the Design length, THEN THE Analysis_Module SHALL raise a ValueError.

### Requirement 9: Model Fitting and Diagnostics

**User Story:** As an analyst, I want to fit models and check their assumptions, so that I can trust the conclusions.

#### Acceptance Criteria

1. WHEN a Design, a Response and a model formula are supplied, THE Analysis_Module SHALL return coefficient estimates, standard errors, t statistics, p-values, R-squared and adjusted R-squared.
2. WHEN a fitted model is supplied for diagnostics, THE Analysis_Module SHALL return residuals, standardized residuals, leverage and Cook's distance.
3. WHEN a fitted model is supplied for assumption checks, THE Analysis_Module SHALL return the Shapiro-Wilk test of residual normality and Levene's test of equal variances.
4. WHEN a Design contains center points and a model without curvature is fitted, THE Analysis_Module SHALL return a curvature test.
5. WHEN replicated runs exist, THE Analysis_Module SHALL return a lack-of-fit test.
6. IF the model matrix is rank deficient, THEN THE Analysis_Module SHALL raise a ValueError listing the aliased terms.

### Requirement 10: Response Surface Analysis

**User Story:** As a process engineer, I want response surface analysis, so that I can find optimal factor settings.

#### Acceptance Criteria

1. WHEN a response surface Design and Response are supplied, THE Analysis_Module SHALL fit a second-order model.
2. WHEN a second-order model is fitted, THE Analysis_Module SHALL return the stationary point in Coded_Units.
3. WHEN a second-order model is fitted, THE Analysis_Module SHALL classify the stationary point as a maximum, minimum or saddle from the eigenvalues of the quadratic coefficient matrix.
4. WHEN a direction of improvement is requested, THE Analysis_Module SHALL return points along the path of steepest ascent or descent.
5. WHEN multiple Responses and desirability targets are supplied, THE Analysis_Module SHALL return the factor settings that maximize overall desirability within the factor bounds.

### Requirement 11: Power and Sample Size

**User Story:** As an experimenter, I want power and sample size calculations, so that I can plan an experiment before running it.

#### Acceptance Criteria

1. WHEN an effect size, a significance level and a power target are supplied for a two-sample comparison, THE Power_Module SHALL return the required sample size per group.
2. WHEN an effect size, a significance level and a sample size are supplied, THE Power_Module SHALL return the achieved power.
3. WHEN a number of groups, an effect size, a significance level and a power target are supplied for a one-way ANOVA, THE Power_Module SHALL return the required sample size per group.
4. WHEN an effect, an error standard deviation and a two-level factorial Design are supplied, THE Power_Module SHALL return the power to detect that effect.
5. WHEN the sample size from a calculation is not an integer, THE Power_Module SHALL round it up to the next integer.
6. IF a significance level or power target is outside the open interval (0, 1), THEN THE Power_Module SHALL raise a ValueError.

### Requirement 12: Observational Study Tools

**User Story:** As a researcher, I want observational study tools, so that I can estimate causal effects when randomization is not possible.

#### Acceptance Criteria

1. WHEN covariates and a binary treatment indicator are supplied, THE Observational_Module SHALL return Propensity_Scores between 0 and 1.
2. WHEN covariates and a treatment indicator are supplied, THE Observational_Module SHALL return a balance table with group means and SMD per covariate.
3. WHEN Propensity_Scores and a treatment indicator are supplied, THE Observational_Module SHALL return matched treated and control pairs by nearest neighbour.
4. WHERE a caliper is supplied, THE Observational_Module SHALL drop matched pairs whose score distance exceeds the caliper.
5. WHEN Propensity_Scores, a treatment indicator and a Response are supplied, THE Observational_Module SHALL return the average treatment effect by inverse probability weighting.
6. WHEN covariates, a treatment indicator and a Response are supplied for doubly robust estimation, THE Observational_Module SHALL return the augmented inverse probability weighting estimate of the average treatment effect.
7. WHEN a Response and a bootstrap count are supplied, THE Observational_Module SHALL return a bootstrap confidence interval for the estimated effect.
8. WHEN Propensity_Scores are supplied for stratification, THE Observational_Module SHALL return the stratified effect estimate over the requested number of strata.
9. WHEN a Design with pre-period and post-period outcomes for treated and control groups is supplied, THE Observational_Module SHALL return the difference-in-differences estimate.
10. IF the treatment indicator does not contain both groups, THEN THE Observational_Module SHALL raise a ValueError.

### Requirement 13: Diagnostic and Effect Plots

**User Story:** As an analyst, I want standard diagnostic and effect plots, so that I can interpret results visually.

#### Acceptance Criteria

1. WHERE matplotlib is installed, THE Plot_Module SHALL draw normal and half-normal plots of effects.
2. WHERE matplotlib is installed, THE Plot_Module SHALL draw main effect and interaction plots.
3. WHERE matplotlib is installed, THE Plot_Module SHALL draw residual diagnostic plots.
4. WHERE matplotlib is installed, THE Plot_Module SHALL draw contour plots of a fitted response surface.
5. WHERE matplotlib is installed, THE Plot_Module SHALL draw a covariate balance plot of SMD before and after matching.
6. IF matplotlib is not installed, THEN THE Plot_Module SHALL raise an ImportError that names the optional dependency.

### Requirement 14: Package Quality

**User Story:** As a user, I want a consistent, documented and tested package, so that I can rely on it in my work.

#### Acceptance Criteria

1. THE Package SHALL export every public function from its top-level namespace.
2. THE Package SHALL depend only on numpy, pandas and scipy at runtime, with matplotlib as an optional extra.
3. THE Package SHALL include type annotations and a docstring for every public function.
4. WHEN a function takes a Seed, THE Package SHALL return identical results for identical inputs and Seed.
5. THE Package SHALL include automated tests for every public function.
6. THE Package SHALL include a README with an installation guide and a usage example for each module.
7. IF a function receives an argument of an invalid type or value, THEN THE Package SHALL raise a ValueError or TypeError with a message naming the argument.
