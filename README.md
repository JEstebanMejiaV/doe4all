# doe4all

[![PyPI version](https://img.shields.io/pypi/v/doe4all?label=PyPI%20version&cacheSeconds=300)](https://pypi.org/project/doe4all/)
[![GitHub release](https://img.shields.io/github/v/release/JEstebanMejiaV/doe4all?label=GitHub%20release&cacheSeconds=300)](https://github.com/JEstebanMejiaV/doe4all/releases)
[![Python](https://img.shields.io/pypi/pyversions/doe4all.svg)](https://pypi.org/project/doe4all/)
[![Full CI](https://github.com/JEstebanMejiaV/doe4all/actions/workflows/ci-full.yml/badge.svg?branch=main&cacheSeconds=300)](https://github.com/JEstebanMejiaV/doe4all/actions/workflows/ci-full.yml)
[![Documentation](https://img.shields.io/badge/docs-online-4c8bf5.svg)](https://jestebanmejiav.github.io/doe4all/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/JEstebanMejiaV/doe4all/blob/main/LICENSE)

**doe4all** is a Python package for planning, running and analyzing experiments and
observational studies. It takes you from a question and a budget to a randomized run
sheet, and from the measured results to effects, uncertainty and diagnostics.
Everything is a pandas `DataFrame`, so each step can be inspected, edited or exported.

- **Plan:** factorial, fractional, generalized-subset, screening, blocked, split-plot,
  response-surface, mixture, nested and optimal designs, compared under the same budget
  and model.
- **Analyze:** ANOVA, advanced inference for imported experiments, practical effects,
  planned comparisons, linear and generalized linear models, mixed models,
  multiple comparisons, response surfaces and residual diagnostics.
- **Plan the sample size:** analytical power for common tests and simulation for any
  design and model.
- **Learn from non-randomized data:** propensity scores, balance checks, matching,
  weighting and difference-in-differences.
- **Start simple:** [`doe4all.personal`](https://jestebanmejiav.github.io/doe4all/personal/)
  answers everyday questions in plain English, without statistical vocabulary.

## Install

```bash
pip install doe4all
pip install "doe4all[plots]"   # adds matplotlib plots
```

Python 3.10 or later is supported. The project is currently **alpha software**: the API
may change before `1.0.0`, and compatibility changes are recorded in the
[change log](https://github.com/JEstebanMejiaV/doe4all/blob/main/CHANGELOG.md).
The current stable PyPI release is `0.4.0`; restricted-design extensions are being
prepared for `0.4.1`. The examples below use the conventional alias `import doe4all as doe`.

Verify the installed version with:

```bash
python -c "import doe4all; print(doe4all.__version__)"
```

```text
0.4.0
```


## Everyday questions in 30 seconds

Pass the repeated results of each option as a dictionary:

```python
from doe4all.personal import compare_options

print(compare_options({
    "coffee": [7, 8, 6, 7],
    "tea": [5, 6, 5, 6],
}))
```

```text
coffee gave the highest results: 7 on average, 1.5 more than tea (5.5). This is
likely, but not certain: a gap this large would be unusual by luck alone, and a few
more trials would make it clearer.
Confidence: likely
```

The module also provides `compare_before_after`, `compare_settings` and
`how_many_trials`. See the [everyday experiments guide](https://jestebanmejiav.github.io/doe4all/personal/)
or open the [personal quickstart in Google Colab](https://colab.research.google.com/github/JEstebanMejiaV/doe4all/blob/main/docs/notebooks/12-personal-quickstart.ipynb).

## A complete technical experiment

> The current PyPI release is `0.4.0`. This section uses the planning APIs
> (`StudySpec`, `propose_designs` and `randomized_factorial`). The imported-experiment
> analysis is documented in the [analysis guide](https://jestebanmejiav.github.io/doe4all/analysis/).
> Install from `main` only if you need the 0.4.1 restricted-design extensions before
> the next PyPI release.

The goal: find the temperature and pressure that make a molded part strongest, with a
budget of 12 parts.

### 1. Describe the study and compare designs

A study card records the decisions made before any data are collected. The planner
then proposes designs that fit the budget and the physical limits, and compares them
on the same model.

```python
import doe4all as doe

study = doe.StudySpec(
    question="Which temperature and pressure give the strongest part?",
    factors={
        "temperature": doe.FactorSpec("temperature", levels=(150, 180), limits=(140, 190)),
        "pressure": doe.FactorSpec("pressure", levels=(10, 20), limits=(5, 25)),
    },
    experimental_unit="one independently molded part",
    measurement_unit="MPa",
    response="strength",
    budget=12,
    seed=7,
)
comparison = doe.propose_designs(study, objective="interaction")
print(comparison.to_frame()[["alternative", "runs", "within_budget", "residual_df", "pure_error_df"]])
```

```text
           alternative  runs  within_budget  residual_df  pure_error_df
0       full factorial    12           True            8              8
1  D-optimal candidate     4           True            0              0
```

Both designs estimate the interaction, but only the replicated full factorial leaves
degrees of freedom to estimate the noise. `study.save_json(...)` stores the versioned
study card and `comparison.save_csv(...)` stores the comparison.

### 2. Generate the run sheet

Four combinations, three independent parts each, in random order:

```python
runs = doe.randomized_factorial(
    {"temperature": [150, 180], "pressure": [10, 20]},
    replicates=3,
    seed=7,
)
print(runs.head())
```

```text
   run  temperature  pressure  replicate
0    1          150        10          2
1    2          180        10          2
2    3          180        10          3
3    4          150        10          1
4    5          150        20          1
```

`run` is the execution order and `replicate` identifies each planned part. Export the
sheet with `doe.save_design_csv(runs, "runs.csv")`.

### 3. Record the results and analyze them

Here the measurements are simulated. In a real study, fill the `strength` column with
the measured values.

```python
import numpy as np

cell_means = {(150, 10): 50, (180, 10): 58, (150, 20): 62, (180, 20): 54}
rng = np.random.default_rng(1)
runs["strength"] = [
    cell_means[t, p] + rng.normal(0, 1)
    for t, p in zip(runs["temperature"], runs["pressure"])
]

print(runs.pivot_table("strength", "pressure", "temperature").round(1))
print(doe.anova(runs, "strength", ["temperature", "pressure"]).round(3))
```

```text
temperature   150   180
pressure
10           49.5  58.5
20           62.4  54.5

                       sum_sq  df  mean_sq        F  p_value
temperature             0.939   1    0.939    3.902    0.084
pressure               59.764   1   59.764  248.232    0.000
temperature:pressure  213.911   1  213.911  888.484    0.000
Residual                1.926   8    0.241      NaN      NaN
Total                 276.540  11      NaN      NaN      NaN
```

On average, temperature seems to do nothing. The interaction shows why: raising the
temperature helps at low pressure and hurts at high pressure. Changing one factor at a
time would have missed this.

The [design guide](https://jestebanmejiav.github.io/doe4all/design/) and the
[analysis guide](https://jestebanmejiav.github.io/doe4all/analysis/) explain each step.

## Imported experiment analysis

Use `doe.analyze_experiment` when the run sheet was created outside doe4all. The report
combines ANOVA, practical effects, planned comparisons, simultaneous intervals,
estimability checks, randomization-unit warnings, residual diagnostics and lack-of-fit
information. See the [advanced analysis guide](https://jestebanmejiav.github.io/doe4all/analysis/)
and the [inference API reference](https://jestebanmejiav.github.io/doe4all/api/inference/).

```python
report = doe.analyze_experiment(
    runs,
    response="strength",
    factors=["temperature", "pressure"],
    randomized_by={"temperature": "run", "pressure": "run"},
    practical_difference=2,
)
print(report.comparisons[
    ["factor", "level1", "level2", "estimate", "lower", "upper", "interpretation"]
].to_string(index=False))
print("warnings:", report.warnings)
```

```text
     factor  level1  level2  estimate  lower  upper          interpretation
temperature     150     180    -9.004 -10.106 -7.901  clear_practical_effect
temperature     150     180     7.885   6.782  8.987  clear_practical_effect
   pressure      10      20   -12.907 -14.010 -11.805  clear_practical_effect
   pressure      10      20     3.981   2.878   5.083  clear_practical_effect
warnings: ()
```

The main result is organized as several tables. Each block below is a separate
execution cell; the cells share the `report` object.

### Model terms and effect sizes

```python
print(report.anova.loc[
    ["temperature", "pressure", "temperature:pressure"],
    ["F", "p_value"],
].round(3))
print(report.effects.loc[
    ["temperature", "pressure", "temperature:pressure"],
    ["eta_sq", "practical_difference"],
].round(3))
```

```text
                            F  p_value
 temperature             3.902    0.084
 pressure              248.232    0.000
 temperature:pressure  888.484    0.000
                      eta_sq  practical_difference
 temperature            0.003                  2.0
 pressure               0.216                  2.0
 temperature:pressure   0.774                  NaN
```

### Comparisons and intervals

```python
print(report.comparisons[
    ["factor", "level1", "level2", "estimate", "lower", "upper", "interpretation"]
].to_string(index=False))
```

```text
     factor  level1  level2  estimate  lower  upper          interpretation
 temperature     150     180    -9.004 -10.106 -7.901  clear_practical_effect
 temperature     150     180     7.885   6.782  8.987  clear_practical_effect
    pressure      10      20   -12.907 -14.010 -11.805  clear_practical_effect
    pressure      10      20     3.981   2.878   5.083  clear_practical_effect
```

### Estimability and diagnostics

```python
print("missing cells:", report.estimability["missing_cells"])
print(report.diagnostics[
    ["fitted", "residual", "leverage", "cooks_distance"]
].head(3).round(3).to_string(index=False))
print(report.assumptions.round(3).to_string(index=False))
print("warnings:", report.warnings)
```

```text
missing cells: []
 fitted  residual  leverage  cooks_distance
 49.502     0.844     0.333           0.554
 58.506     0.316     0.333           0.078
 58.506    -0.175     0.333           0.024
        test  statistic  p_value
shapiro_wilk      0.953    0.678
      levene      3.732    0.082
warnings: ()
```
The input table should include the measured response, every factor that changed, and the
identifier for each independent experimental unit. Add covariates, block identifiers or
whole-plot identifiers when the design used them. A repeated measurement is not an
independent replicate unless the experimental procedure made it independent.

The development branch also adds restricted-design helpers for mixed-level subsets,
blocked factorials and response surfaces, constrained mixture regions, supersaturated
screening and scaling samples from the unit hypercube.


## Choose a starting point

| I want to... | Start here |
| --- | --- |
| Answer a small everyday question | [`doe4all.personal`](https://jestebanmejiav.github.io/doe4all/personal/) |
| Compare designs for a question and a budget | [`doe4all.planning`](https://jestebanmejiav.github.io/doe4all/api/planning/) and the [design guide](https://jestebanmejiav.github.io/doe4all/design/) |
| Analyze an experiment imported from another tool | [`doe4all.inference`](https://jestebanmejiav.github.io/doe4all/api/inference/) and the [analysis guide](https://jestebanmejiav.github.io/doe4all/analysis/) |
| Generate a factorial, screening or response-surface design | [`doe4all.design`](https://jestebanmejiav.github.io/doe4all/api/design/) |
| Run ANOVA, estimate effects or check a model | [`doe4all.analysis`](https://jestebanmejiav.github.io/doe4all/api/analysis/) and the [analysis guide](https://jestebanmejiav.github.io/doe4all/analysis/) |
| Choose a sample size | [`doe4all.power`](https://jestebanmejiav.github.io/doe4all/api/power/) and the [power guide](https://jestebanmejiav.github.io/doe4all/power/) |
| Estimate an effect when treatment was not randomized | [`doe4all.observational`](https://jestebanmejiav.github.io/doe4all/api/observational/) |
| Fit GLMs or mixed models, or select a model | [Models and tests](https://jestebanmejiav.github.io/doe4all/api/models/) |
| Build optimal, robust or mixture designs | [Optimal designs](https://jestebanmejiav.github.io/doe4all/api/optimal/) and [quality](https://jestebanmejiav.github.io/doe4all/quality/) |
| Follow a worked example | [Case studies](https://jestebanmejiav.github.io/doe4all/notebooks/) |

## Modules

The core functions are available at the top level (`doe.fit`, `doe.full_factorial`).
Plots live in `doe4all.plots`, and the beginner functions stay in `doe4all.personal` so
the main API remains focused on technical work.

<details>
<summary>Module map</summary>

| Module | Main capabilities |
| --- | --- |
| `doe4all.planning` | Study cards, factor metadata, admissible candidates, design proposals and comparisons, alias reports, nested and partially crossed designs, batches, CSV and JSON export |
| `doe4all.design` | Factorial, fractional factorial, screening, blocked, split-plot, response-surface, mixture, space-filling and optimal designs |
| `doe4all.inference` | Imported-experiment analysis, estimability, planned comparisons, practical effects and diagnostics |
| `doe4all.analysis` | ANOVA, effects, linear models, confidence and prediction intervals, diagnostics, curvature and lack-of-fit checks, response surfaces and desirability |
| `doe4all.posthoc` | Pairwise comparisons and p-value adjustment |
| `doe4all.nonparametric` | Kruskal-Wallis, Friedman, Welch ANOVA and permutation ANOVA |
| `doe4all.transform` | Box-Cox and Yeo-Johnson transformations |
| `doe4all.power` | Power and sample size for t tests, ANOVA and factorial designs |
| `doe4all.simulation` | Power by simulation for arbitrary designs and models |
| `doe4all.observational` | Propensity scores, balance, matching, IPW, AIPW and difference-in-differences |
| `doe4all.glm` | Binomial, Poisson and gamma generalized linear models |
| `doe4all.ancova` | ANCOVA, adjusted means and equal-slope checks |
| `doe4all.mixed` | Mixed models for repeated measures, split-plots and random blocks |
| `doe4all.selection` | Hierarchical AIC, BIC and stepwise model selection |
| `doe4all.optimal` and `doe4all.augment` | D-, A-, I- and G-optimal designs, fold-over and design augmentation |
| `doe4all.robust`, `doe4all.mixture` and `doe4all.msa` | Taguchi methods, mixture optimization, gauge R&R and capability |
| `doe4all.plots` | Effect, main-effect, interaction, residual, contour, balance and design-space plots |

</details>

## Case studies

Twelve notebooks work through realistic problems with narrative, code, stored output
and plots: process optimization, robust design, field trials, mixtures, measurement
systems, A/B testing, observational studies, counts and times, multicenter trials,
sequential experimentation, strength training and a personal quickstart.

Browse the [case-study index](https://jestebanmejiav.github.io/doe4all/notebooks/).

## Documentation

The [documentation site](https://jestebanmejiav.github.io/doe4all/) has the guides, the
API reference and the case studies. The test suite runs every Python example in `docs/`
and in this README, so the examples stay in sync with the code.

## Scope and limitations

- The project is alpha software. Public APIs may change before `1.0.0`.
- The `0.4.0` inference layer reports model and design limitations, but it cannot repair
  missing cells, confounding or an invalid randomization procedure.
- The `0.4.1` restricted-design extensions are experimental; validate their statistical
  properties and process feasibility before using them for costly runs.
- Power calculations for dependent observations and complex sequential designs are
  not automatic. Use the validated methods in `doe4all.power` and
  `doe4all.simulation`, or plan those extensions separately.
- Observational estimates depend on assumptions such as exchangeability, positivity
  and a correctly specified model. Matching or weighting does not prove causality.
- A design can be statistically valid and still be infeasible in the process. Check
  physical limits, changeover costs, missing runs and the unit of randomization before
  collecting data.

## Releases and citation

- [Release notes](https://github.com/JEstebanMejiaV/doe4all/blob/main/CHANGELOG.md)
- [GitHub Releases](https://github.com/JEstebanMejiaV/doe4all/releases)
- [How to cite doe4all](https://github.com/JEstebanMejiaV/doe4all/blob/main/CITATION.cff)


To work on the code:

```bash
poetry install
pytest -n auto                   # fast tests in parallel
pytest --runslow                 # also execute the notebooks
black doe4all tests && isort --profile black doe4all tests && mypy
mkdocs build --strict
```

The [development guide](https://jestebanmejiav.github.io/doe4all/development/) covers
the full checks, notebook builds and the release process. Pull requests run lint, type
checks, the documentation build and tests on Python 3.10, 3.12 and 3.15 (Ubuntu) and
3.12 (Windows). The full 3.10–3.15 matrix and macOS run on `main` and weekly.

## Contributing

Bug reports and feature requests are welcome in the
[issue tracker](https://github.com/JEstebanMejiaV/doe4all/issues). Development setup,
tests, documentation and release instructions are in
[`CONTRIBUTING.md`](https://github.com/JEstebanMejiaV/doe4all/blob/main/CONTRIBUTING.md)
and the [development guide](https://jestebanmejiav.github.io/doe4all/development/).
For vulnerabilities, follow the
[security policy](https://github.com/JEstebanMejiaV/doe4all/blob/main/SECURITY.md).

## License

Released under the [MIT License](https://github.com/JEstebanMejiaV/doe4all/blob/main/LICENSE).
