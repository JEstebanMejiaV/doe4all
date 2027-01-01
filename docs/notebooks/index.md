# Case studies: worked notebooks

Thirteen realistic worked examples, each a Jupyter notebook with its **code, narrative and
results**: the printed output of every step and the plots are stored in the file, so you
can read them here or on GitHub without running anything. The first ten cases use the
full doe4all library; Cases 11 and 12 show the beginner-friendly `doe4all.personal`
flow; Case 13 shows reproducible reports and four export formats.

!!! note "About the data"
    The numbers in these notebooks are **simulated** so that they run anywhere and so that
    you can check that the analysis finds what is really there. A function named `lab`,
    `part_size` or similar stands in for your plant, field or clinic, with a known truth
    and measurement noise. To use a recipe on your own project, replace that function by
    your measurements in a pandas `DataFrame` with the same column names; the analysis
    code does not change.

## The notebooks

| # | Notebook | You will learn |
| --- | --- | --- |
| 1 | [Optimizing a chemical process](01-process-optimization.ipynb) | Screening with a fractional factorial, Lenth's method, curvature, response surface, two-response desirability, confirmation runs |
| 2 | [A molded part insensitive to the shop floor](02-robust-design-molding.ipynb) | Taguchi inner and outer arrays, signal-to-noise ratios, adjustment factors |
| 3 | [Field trials](03-field-trials.ipynb) | Sample size, blocks, Latin square, split plot, mixed model |
| 4 | [Formulating a cream](04-formulation-mixture.ipynb) | Mixture designs, pseudo-components, Scheffé models, ternary maps, multi-response search |
| 5 | [Gauge and process capability](05-measurement-and-capability.ipynb) | Gauge R&R, ndc, Cp and Cpk, control chart, separating gauge from process |
| 6 | [An online A/B test](06-ab-testing.ipynb) | Power by simulation, binomial GLM, multiple comparisons, segment effects, the cost of peeking |
| 7 | [Effects without randomizing](07-observational-study.ipynb) | Voluntary adoption, support, ATE and ATT, matching, IPW, cross-fitted AIPW, losses, hidden confounding and difference-in-differences |
| 8 | [Defect counts and repair times](08-counts-and-times.ipynb) | Poisson with exposure, overdispersion, quasi-Poisson, gamma regression |
| 9 | [A multicenter trial](09-multicenter-trial.ipynb) | Sample size, ANCOVA, slope homogeneity, adjusted means, mixed model with clinics |
| 10 | [Experimenting in stages](10-sequential-experimentation.ipynb) | Fold-over, model search, reusing prior runs, comparing prediction variance on a common grid |
| 11 | [Strength training experiments anyone can run](11-strength-training.ipynb) | Plain-language experiments with `doe4all.personal`: comparing options, testing combinations, before and after |
| 12 | [Personal quickstart](12-personal-quickstart.ipynb) | Edit a few lists or dictionaries, run the simple functions and read the answer |
| 13 | [Reporting a twelve-run experiment](13-reporting-12-runs.ipynb) | Reuse one analysis in Markdown, interactive HTML, PDF and Excel |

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

## Running and rebuilding the notebooks

Install the package (`pip install doe4all` or `pip install -e ".[plots]"`) and Jupyter,
then open any file in `docs/notebooks/`. The notebooks are generated from plain-text
sources in `tools/notebooks/src` (the "percent" format, easy to review in a pull
request). After editing a source, rebuild and re-execute the notebooks with:

```bash
python tools/notebooks/build.py          # all of them
python tools/notebooks/build.py 03 07    # only notebooks 03 and 07
```

A test checks that every notebook matches its source, has stored outputs and no
errors, and (in CI) that it still executes from start to finish.
