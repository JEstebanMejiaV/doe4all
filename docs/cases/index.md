# Case studies

Ten worked examples that follow the way the library is used on real problems:
a question from the shop floor, the lab or the clinic, a plan, the analysis and a
decision. Every page is self-contained: copy its code into a script and it runs.

!!! note "About the data"
    The numbers in these pages are **simulated** so that the pages run anywhere.
    A function named `lab`, `part_size` or similar stands in for your plant, field
    or clinic and has a known "truth" with measurement noise. To use the recipe on
    your own project, replace that function by your measurements in a pandas
    `DataFrame` with the same columns; the analysis code does not change.

| # | Case | You will learn |
| --- | --- | --- |
| [1](01-process-optimization.md) | Optimizing a chemical process | Screening with a fractional factorial, Lenth's method, curvature, response surface, two-response desirability, confirmation runs |
| [2](02-robust-design-molding.md) | A molded part insensitive to the shop floor | Taguchi inner and outer arrays, signal-to-noise ratios, adjustment factors |
| [3](03-field-trials.md) | Field trials | Sample size, blocks, Latin square, split plot, mixed model |
| [4](04-formulation-mixture.md) | Formulating a cream | Mixture designs, pseudo-components, Scheffé models, multi-response search |
| [5](05-measurement-and-capability.md) | Gauge and process capability | Gauge R&R, ndc, Cp and Cpk, separating gauge from process |
| [6](06-ab-testing.md) | An online A/B test | Power by simulation, binomial GLM, multiple comparisons, interactions |
| [7](07-observational-study.md) | Effects without randomizing | Propensity scores, balance, matching, IPW and AIPW, bootstrap, difference-in-differences |
| [8](08-counts-and-times.md) | Defect counts and repair times | Poisson with exposure, overdispersion, gamma GLM |
| [9](09-multicenter-trial.md) | A multicenter trial | Sample size, ANCOVA, slope homogeneity, mixed model with sites |
| [10](10-sequential-experimentation.md) | Experimenting in stages | Fold-over, model search, augmenting a design, reading a ridge |

## Which function for which question?

| Your situation | Start with |
| --- | --- |
| Many factors, few runs | `fractional_factorial`, `plackett_burman`, `definitive_screening`, then `lenth` |
| Confounding left after screening | `foldover`, `alias_structure` |
| Find the best settings of 2 to 4 factors | `central_composite`, `rsm_fit`, `desirability` |
| An irregular region or a fixed run budget | `optimal_design`, `augment_d_optimal` |
| Components that add to 100 % | `simplex_lattice`, `mixture_fit` |
| Units grouped in blocks, plots or sites | `randomized_block`, `latin_square`, `split_plot`, `mixed_model` |
| A response that must be stable under noise | `taguchi`, `crossed_array`, `taguchi_analysis` |
| Is the measurement good enough? Is the process capable? | `gauge_rr`, `capability` |
| Counts, proportions, positive skewed times | `glm` (Poisson, binomial, gamma) |
| A covariate measured before treatment | `ancova`, `adjusted_means`, `homogeneity_of_slopes` |
| Several comparisons at once | `tukey`, `games_howell`, `adjust_pvalues` |
| Assumptions fail | `box_cox`, `welch_anova`, `kruskal`, `permutation_anova` |
| How many runs do I need? | `power_ttest`, `sample_size_anova`, `power_design`, `simulate_power` |
| Treatment was not randomized | `propensity_scores`, `ate_aipw`, `match_nearest`, `diff_in_diff` |

## A checklist that applies to every case

1. **State the question and the decision** before choosing a design.
2. **Plan the size** with a power calculation, using realistic noise.
3. **Randomize** the run order (`randomize`), and block what you cannot control.
4. **Check the assumptions** (`diagnostics`, `check_assumptions`, `lack_of_fit`).
5. **Report intervals**, not only p-values.
6. **Confirm** the recommended settings with new runs before changing anything.
