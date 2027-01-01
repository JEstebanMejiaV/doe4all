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
The current version is `0.8.0`. The examples below use the conventional alias `import doe4all as doe`.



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

> This section uses the planning and diagnosis APIs introduced in `0.5.0`.
> `StudySpec`, `propose_designs`, `diagnose_experiment` and `interpret_analysis`
> keep the study card, executed table and conclusion connected.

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

## Can the budget detect the improvement?

For a two-group comparison, suppose one extra unit of strength matters, the
standard deviation is one unit and each part is assigned independently.

```python
import doe4all as doe

plans = doe.compare_plans(
    [8, 12, 16], minimum_effect=1, sigma=1, assignment_unit="part",
    costs=doe.PlanCosts(preparation=100, per_run=25), budget=400,
    alpha=0.05, target_power=0.80, n_sim=10000, seed=42,
)
print(plans.summary())
```

The three plans cost 300, 400 and 500. Only the first two fit the budget.
The best affordable power is 34.74% with 12 parts. Reaching 80% requires
34 parts at a cost of 950, an increase of 550 over the limit. See the
[power guide](https://jestebanmejiav.github.io/doe4all/power/) for losses,
batch effects, break-even volume and measurement options.

### From a budget limit to an independent check

Use the chosen run count in a new comparison and validate it with a fresh seed.
Review the loss and noise scenarios before treating the baseline size as sufficient.

```python
rates = doe.PlanCosts(preparation=100, per_run=25)
search = doe.optimize_budget(budget=400, minimum_effect=1, sigma=1, costs=rates)
target = search.cheapest_target
candidate = doe.compare_plans(
    [int(target.required_runs)], minimum_effect=1, sigma=1, assignment_unit="part",
    costs=rates, budget=target.required_cost, seed=42, n_sim=1000,
    benefit=doe.UnitBenefit(margin_per_unit=2, volume=300, horizon=3),
)
checks = doe.validate_plans(candidate, seed=123, n_sim=10000)
print(checks[["scenario", "rejection_rate", "mc_low", "mc_high", "issues"]])
print(doe.investment_analysis(candidate, prior_benefit=.6, implementation_cost=100))
print(doe.create_planning_report(candidate).interpretation.summary())
```

| Planning question | Guide |
| --- | --- |
| Which run and reading counts fit the budget? | [Budget optimization](docs/budget.md) |
| What happens when losses and noise rise together? | [Sensitivity and plots](docs/sensitivity.md) |
| Can this particular design detect an interaction? | [Design power](docs/design_power.md) |
| Can a custom closeout test run until Monte Carlo uncertainty is small enough? | [Adaptive simulation](docs/adaptive.md) |
| Is another operator or a gauge upgrade worth the cost? | [Measurement](docs/measurement.md) |
| What is the expected return after implementation costs? | [Investment](docs/returns.md) |
| What if the true effect and variation are uncertain? | [Assurance](docs/assurance.md) |
| How can the team review assumptions and limitations? | [Planning reports](docs/planning_report.md) |
| Does the chosen design pass an independent check? | [Validation](docs/validation.md) |

## Report the same calculation

The report layer reuses one audit, model, ANOVA table and interpretation across
Markdown, interactive HTML, static PDF and Excel. The optional exporters are called
only when you request them.

```python
case = doe.case_study("process")
report = doe.build_report(
    case.data,
    case.response,
    case.factors,
    title="Molding process: 12 runs",
    measurement_unit="MPa",
    units=case.units,
    unit="part",
    run="run",
    order="run",
)
report.to_markdown("report.md")
report.to_html("report.html")
report.to_pdf("report.pdf")
try:
    report.to_excel("report.xlsx")
except ImportError:
    print("Install openpyxl or xlsxwriter for Excel export")
```

The report keeps mean confidence intervals separate from prediction intervals for a
new piece. Its plots include effects, interactions, residuals, influence, confounding
and response surfaces. Surface plots retain units, fixed settings and the studied
region in their context. See the [reports and data guide](reports.md).

## Imported experiment analysis

Use `doe.diagnose_experiment` when the run sheet was created outside doe4all and you
want one proposal that connects the study card, the executed table and the conclusion.
Use `doe.analyze_experiment` directly when the design and unit structure are already
known. The analysis report combines ANOVA, practical effects, planned comparisons,
simultaneous intervals, estimability checks, randomization-unit warnings, residual
diagnostics and lack-of-fit information. The diagnosis adds missing-cell and plan
checks, alternatives when the unit is ambiguous, traceable claims and a next action.
See the [advanced analysis guide](https://jestebanmejiav.github.io/doe4all/analysis/)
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

### 5. Ask for a diagnosis and an interpretation
`diagnose_experiment` combines design recognition, the audit and the existing analysis.
It keeps the run identifier separate from the experimental unit, so a row order or a
unique run number is not mistaken for evidence of randomization.
```python
import pandas as pd

observed = runs.copy()
observed["part"] = observed["run"]
cell_means = {(150, 10): 50, (180, 10): 58, (150, 20): 62, (180, 20): 54}
observed["strength"] = [
    cell_means[(temperature, pressure)] + {1: -1, 2: 0, 3: 1}[replicate]
    for temperature, pressure, replicate in zip(
        observed["temperature"], observed["pressure"], observed["replicate"]
    )
]
diagnosis = doe.diagnose_experiment(
    observed,
    study=study,
    response="strength",
    factors=["temperature", "pressure"],
    unit="part",
    run="run",
    randomized_by={"temperature": "part", "pressure": "part"},
    practical_difference=5,
)
print(diagnosis.recognition.summary())
print(diagnosis.interpretation.summary())
```
```text
Compatible structures: factorial, replicated factorial.
temperature: 150 vs 180 at pressure=10: change -8 MPa, interval [-10.2466, -5.75339]. This contrast is statistically clear but unfavorable for a higher-is-better response.
temperature: 150 vs 180 at pressure=20: change +8 MPa, interval [5.75339, 10.2466]. The interval is separated from zero and exceeds the minimum useful change.
pressure: 10 vs 20 at temperature=150: change -12 MPa, interval [-14.2466, -9.75339]. This contrast is statistically clear but unfavorable for a higher-is-better response.
pressure: 10 vs 20 at temperature=180: change +4 MPa, interval [1.75339, 6.24661]. The change is clear but does not reach the minimum useful change.
The effect of temperature depends on pressure: the conditional effects are -8 MPa and +8 MPa.
The marginal average is +0 MPa and does not summarize these opposite changes.
The effect of pressure depends on temperature: the conditional effects are -12 MPa and +4 MPa.
Next action: Confirm the candidate combination on an independent unit.
```
The interpretation reports the conditional changes of `-8 MPa` and `+8 MPa` even
though their marginal average is `0 MPa`. Every claim keeps a source such as
`comparisons[0]`, and a candidate setting is sent to independent confirmation rather
than adopted automatically.

If the part identifier is removed, the audit blocks the replicated comparison instead
of counting repeated readings as independent:
```python
without_part = observed.drop(columns="part")
blocked_audit = doe.audit_experiment(
    without_part,
    response="strength",
    factors=["temperature", "pressure"],
    run="run",
)
blocked_result = doe.analyze_experiment(
    without_part, "strength", ["temperature", "pressure"]
)
blocked_interpretation = doe.interpret_analysis(
    blocked_result, audit=blocked_audit, study=study
)
print(blocked_interpretation.decision)
print(blocked_interpretation.narrative)
```
```text
review_data
temperature: 150 vs 180 at pressure=10: change -8 MPa, interval [-10.2466, -5.75339].
temperature: 150 vs 180 at pressure=20: change +8 MPa, interval [5.75339, 10.2466].
Missing the experimental-unit identifier (part or plot); readings cannot be counted as independent replicates.
```
The same audit reports missing cells, terms that are no longer estimable, changes from a
planned table and factors that vary inside a declared unit. Each issue names its impact
and the action needed to resolve it.
### 6. Review the process before confirming a result
Use an explicit execution-order column for process diagnostics. The audit keeps the
measurement and compares any justified exclusion through a separate sensitivity table:
```python
fit = doe.fit(observed, "strength", "temperature + pressure + temperature:pressure")
fit_audit = doe.audit_fit(fit, run="run", order="run")
print(fit_audit.diagnostics[
    ["row_id", "run", "order", "residual", "cooks_distance", "influential"]
].head().round(6).to_string(index=False))
print(doe.sensitivity_analysis(fit, excluded=[observed.index[-1]]).head().round(6).to_string(index=False))
print(doe.compare_models_by_unit(
    observed,
    "strength",
    {"main effects": "temperature + pressure", "interaction": "temperature + pressure + temperature:pressure"},
    unit="part",
).round(6).to_string(index=False))
```
```text
 row_id  run  order  residual  cooks_distance  influential
      0    1      1  0.000000        0.000000        False
      1    2      2  0.000000        0.000000        False
      2    3      3  1.000000        0.187500        False
      3    4      4 -1.000000        0.187500        False
      4    5      5 -1.000000        0.187500        False

                term  full_estimate  sensitivity_estimate    change  excluded_rows
           Intercept     -82.000000            -84.500000 -2.500000              1
         temperature       0.800000              0.816667  0.016667              1
            pressure       9.200000              9.450000  0.250000              1
 temperature:pressure      -0.053333             -0.055000 -0.001667              1

       model                                         formula  units  observations      press     rmse
main effects                          temperature + pressure     12            12 355.555556 5.443311
 interaction  temperature + pressure + temperature:pressure     12            12  18.000000 1.224745
```
With `pip install "doe4all[plots]"`, the complete residual view includes fitted values,
the normal plot, execution order, blocks, lag and influence by run:
```python
from doe4all import plots
figure = plots.residual_diagnostics_plot(fit_audit, order="order")
print("axes:", len(figure.axes))
```
```text
axes: 6
```
The development branch also adds restricted-design helpers for mixed-level subsets,
blocked factorials and response surfaces, constrained mixture regions, supersaturated
screening and scaling samples from the unit hypercube.


## Who is comparable when adoption is voluntary?

Use a common baseline and define the population before fitting an effect.
Case 07 distinguishes a population gain of 4 units from a gain of 5.2
among adopters.

```python
import doe4all as doe

trial = doe.TargetTrial(
    eligibility="Active at launch", baseline="2026-01-01", treatment="adopted",
    intervention="Adopt now", alternative="Wait four weeks",
    covariates=("experience",), post_treatment=("week_2",), follow_up="week 4",
    outcome="output", losses="Missed visit", contrast="ATE",
)
study = doe.observational_report(doe.simulate_adoption(seed=807), trial)
print(study.summary())
```

The [observational guide](https://jestebanmejiav.github.io/doe4all/observational/)
shows how to change the target to ATT, inspect overlap and explore missing
outcomes and hidden confounding. The report stops if the requested population
lacks support.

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
| `doe4all.audit` | Design recognition, plan reconciliation, experimental-unit audits, process diagnostics, sensitivity and validation by independent unit |
| `doe4all.interpretation` | Rule-based decisions, traceable natural-language conclusions, mean and prediction intervals, and next actions |
| `doe4all.analysis` | ANOVA, effects, linear models, confidence and prediction intervals, diagnostics, curvature and lack-of-fit checks, response surfaces and desirability |
| `doe4all.posthoc` | Pairwise comparisons and p-value adjustment |
| `doe4all.nonparametric` | Kruskal-Wallis, Friedman, Welch ANOVA and permutation ANOVA |
| `doe4all.transform` | Box-Cox and Yeo-Johnson transformations |
| `doe4all.power` | Power and sample size for t tests, ANOVA and factorial designs |
| `doe4all.economics` | Two-group planning, budget limits, sensitivity, net benefit and gauge R&R alternatives |
| `doe4all.simulation` | Power by simulation for arbitrary designs and models |
| `doe4all.observational` | Matching, IPW for ATE and ATT, cross-fitted AIPW, influence intervals and difference-in-differences |
| `doe4all.target_trial` | Protocols, comparability, loss tables and sensitivity reports |
| `doe4all.glm` | Binomial, Poisson and gamma generalized linear models |
| `doe4all.ancova` | ANCOVA, adjusted means and equal-slope checks |
| `doe4all.mixed` | Mixed models for repeated measures, split-plots and random blocks |
| `doe4all.selection` | Hierarchical AIC, BIC and stepwise model selection |
| `doe4all.optimal` and `doe4all.augment` | D-, A-, I- and G-optimal designs, fold-over and design augmentation |
| `doe4all.robust`, `doe4all.mixture` and `doe4all.msa` | Taguchi methods, mixture optimization, gauge R&R and capability |
| `doe4all.plots` | Effect, main-effect, interaction, confounding, complete residual, influence, execution-order, contour, response-surface, balance and design-space plots |

</details>

## Case studies

Thirteen notebooks work through realistic problems with narrative, code, stored output
and plots: process optimization, robust design, field trials, mixtures, measurement
systems, A/B testing, observational studies, counts and times, multicenter trials,
sequential experimentation, strength training, a personal quickstart and a complete
12-run reporting workflow in Markdown, HTML, PDF and Excel.

Browse the [case-study index](https://jestebanmejiav.github.io/doe4all/notebooks/).

## Documentation

The [documentation site](https://jestebanmejiav.github.io/doe4all/) has the guides, the
API reference and the case studies. The test suite runs every Python example in `docs/`
and in this README, so the examples stay in sync with the code.

## Scope and limitations

- The project is alpha software. Public APIs may change before `1.0.0`.
- The `0.6.0` reporting layer reuses one calculation across Markdown, interactive HTML,
  static PDF and Excel, and includes documented reproducible data cases. The audit and
  interpretation layer reports design alternatives, experimental-unit limitations,
  non-estimable comparisons, process diagnostics and practical next actions. It does
  not infer randomization from row order or repair a missing experimental-unit ID.
- Restricted-design helpers remain experimental; validate their statistical properties
  and process feasibility before using them for costly runs.
- `compare_plans` assumes equal allocation, Gaussian responses and equal numbers
  of runs per assignment unit. For other dependence structures or sequential
  decisions, use `simulate_power` with the intended assignment and analysis.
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
