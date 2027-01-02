# doe4all

[![PyPI version](https://img.shields.io/pypi/v/doe4all?label=PyPI%20version&cacheSeconds=300)](https://pypi.org/project/doe4all/)
[![Python](https://img.shields.io/pypi/pyversions/doe4all.svg)](https://pypi.org/project/doe4all/)
[![Full CI](https://github.com/JEstebanMejiaV/doe4all/actions/workflows/ci-full.yml/badge.svg?branch=main&cacheSeconds=300)](https://github.com/JEstebanMejiaV/doe4all/actions/workflows/ci-full.yml)
[![Documentation](https://img.shields.io/badge/docs-online-4c8bf5.svg)](https://jestebanmejiav.github.io/doe4all/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/JEstebanMejiaV/doe4all/blob/main/LICENSE)

**doe4all** is a Python package for planning and analyzing designed experiments and
observational studies. It keeps the study brief, run sheet, measured data, model,
uncertainty and audit evidence close together so a decision can be reviewed.

The current release line is `0.11.1`. The project is alpha software, so public APIs may
change before `1.0.0`. The sequential and Bayesian functionality is part of the released
line but exploratory: uncalibrated or unsupported uses are not stable conclusions. See the
[release state](docs/engineering/release-state.md) and [change log](CHANGELOG.md).

## Install

```bash
pip install doe4all
pip install "doe4all[plots]"  # optional matplotlib plots
```

Python 3.10 or later is supported. The examples below use the conventional alias
`import doe4all as doe`.

## Choose a route

| Route | Audience and inputs | Outputs and limits | Next step |
| --- | --- | --- | --- |
| [Personal](docs/personal.md) | A beginner with a small, low-stakes question and repeated lists or dictionaries. | A short comparison in plain English. It does not randomize, identify units or establish causality. | Read the [Personal API](docs/personal.md#supported-symbols) when the four simple functions fit. |
| [Professional](docs/professional.md) | An experiment owner, engineer or reviewer with a study brief, factor levels, budget, units and an execution table. | Designs, run sheets, analysis, audit, report, decision and independent confirmation. The assignment and analysis units must be supplied; they are not inferred from row order. | Follow the [end-to-end workflow](docs/professional.md). |
| [Advanced](docs/advanced.md) | A statistician or methodologist who can state the estimand, model, support region and uncertainty method. | Contrasts, models, power, observational estimates and optimization diagnostics conditional on their assumptions. Unsupported or uncalibrated methods remain exploratory. | Read [Advanced methods](docs/advanced.md) before choosing a model. |
| [API](docs/api/index.md) | A developer who needs public function signatures, result fields and import paths. | Contracts for the supported modules. New code should use `doe4all.data` and `doe4all.report`; compatibility paths remain available. | Browse the [API reference](docs/api/index.md). |
| [Engineering](docs/engineering/repository-map.md) | A maintainer or contributor changing the package, tests or documentation. | Repository layout, compatibility, release policy and validation commands. | Start with the [repository map](docs/engineering/repository-map.md). |

## Choose a starting point

| I want to... | Start here |
| --- | --- |
| Answer a small everyday question | `doe4all.personal` |
| Compare designs for a question and a budget | `doe4all.planning` and the [design guide](docs/design.md) |
| Analyze an experiment imported from another tool | `doe4all.inference` and the [analysis guide](docs/analysis.md) |
| Generate a factorial, screening or response-surface design | `doe4all.design` |
| Run ANOVA, estimate effects or check a model | `doe4all.analysis` and the [analysis guide](docs/analysis.md) |
| Choose a sample size | `doe4all.power` and the [power guide](docs/power.md) |
| Estimate an effect when treatment was not randomized | `doe4all.observational` |
| Plan, assign and analyze a fixed-horizon A/B test | `doe4all.ab` and the [A/B guide](docs/ab.md) |
| Monitor an A/B test at planned looks or compare posterior practical benefit | `doe4all.sequential` and the [sequential guide](docs/sequential.md) |
| Fit GLMs or mixed models, or select a model | [Models and tests](docs/api/models.md) |
| Build optimal, robust or mixture designs | [Optimal designs and quality](docs/quality.md) |
| Follow a worked example | [Case studies](docs/notebooks/index.md) |

## Modules

The core functions are available at the top level (`doe.fit`, `doe.full_factorial`).
Plots live in `doe4all.plots`, and the beginner functions stay in `doe4all.personal`
so the main API remains focused on technical work.

<details>
<summary>Module map</summary>

| Module | Main capabilities |
| --- | --- |
| `doe4all.personal` | Plain-English comparisons and a starting trial count for small, low-stakes questions |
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
| `doe4all.causal` | Staggered-adoption difference-in-differences with panel validation, event-time estimates and placebo checks |
| `doe4all.target_trial` | Protocols, comparability, loss tables and sensitivity reports |
| `doe4all.ab` | Fixed-horizon A/B planning, assignment, exposure and outcome records, SRM and A/A checks, guardrails and original-assignment analysis |
| `doe4all.sequential` | Sequential protocols, precision adjustment, planned monitoring with alpha spending, Beta-binomial decisions, staged design history and shareable reports. Uncalibrated uses stay exploratory |
| `doe4all.glm` | Binomial, Poisson and gamma generalized linear models |
| `doe4all.ancova` | ANCOVA, adjusted means and equal-slope checks |
| `doe4all.mixed` | Mixed models for repeated measures, split-plots and random blocks |
| `doe4all.selection` | Hierarchical AIC, BIC and stepwise model selection |
| `doe4all.optimal` and `doe4all.augment` | D-, A-, I- and G-optimal designs, fold-over and design augmentation |
| `doe4all.robust`, `doe4all.mixture` and `doe4all.msa` | Taguchi methods, mixture optimization, gauge R&R and capability |
| `doe4all.report` and `doe4all.data` | Reports in Markdown, HTML, PDF and Excel, and documented reproducible case data. `doe4all.reporting` and `doe4all.cases` remain compatibility paths |
| `doe4all.plots` | Effect, main-effect, interaction, confounding, complete residual, influence, execution-order, contour, response-surface, balance and design-space plots |

</details>

## Case studies

Thirteen notebooks work through realistic problems with narrative, code, stored output
and plots: process optimization, robust design, field trials, mixtures, measurement
systems, A/B testing, observational studies, counts and times, multicenter trials,
sequential experimentation, strength training, a personal quickstart and a complete
12-run reporting workflow in Markdown, HTML, PDF and Excel.

Browse the [case-study index](docs/notebooks/index.md).

## Quickstart: a small comparison

Use the Personal route when the observations are comparable and the decision is
low-stakes. The result is a plain-text summary, not a study record or causal estimate.

```python
from doe4all.personal import compare_options

answer = compare_options(
    {
        "coffee": [7, 8, 6, 7],
        "tea": [5, 6, 5, 6],
    }
)
print(answer)
```

For paired observations, use `compare_before_after`. For two-choice settings, use
`compare_settings`. For a starting count per option, use `how_many_trials`. The
[Personal guide](docs/personal.md) states the input contract and limits for each.

## Quickstart: plan, run and analyze

For a designed experiment, define the factors, preserve the assignment and experimental
units, and analyze the measured response with a model that matches the design. This
small example simulates measurements only to make the example reproducible.

```python
import numpy as np
import doe4all as doe

design = doe.full_factorial(
    {"temperature": [150, 180], "pressure": [10, 20]},
    replicates=2,
)
runs = doe.randomize(design, seed=7)
rng = np.random.default_rng(7)
runs["strength"] = (
    50
    + 0.08 * (runs["temperature"] - 150)
    + 0.7 * (runs["pressure"] - 10)
    + rng.normal(0, 0.5, len(runs))
)

anova = doe.anova(runs, "strength", ["temperature", "pressure"])
assert {"F", "p_value"} <= set(anova.columns)
print(doe.summary(anova))
```

This produces an ANOVA table for the observed run sheet. A real study should record the
experimental unit, assignment unit, execution order, response units and practical
threshold before data collection. Use the [Professional workflow](docs/professional.md)
for study cards, design comparison, audit, interpretation, reporting and independent
confirmation.

## What is covered

- **Design and execution:** factorial, fractional, screening, blocked, split-plot,
  response-surface, mixture and optimal designs, with run-sheet randomization and
  planning metadata.
- **Analysis and evidence:** ANOVA, contrasts, linear and generalized linear models,
  mixed models, diagnostics, estimability checks, practical effects and reports.
- **Planning:** analytical power, simulation, budget and measurement-system planning.
- **Other study structures:** fixed-horizon A/B tests, sequential and Bayesian
  experimentation with planned monitoring, and documented observational and
  staggered-adoption workflows with support and uncertainty checks.

The [API reference](docs/api/index.md) is the authoritative list of public symbols. The
[case-study index](docs/notebooks/index.md) contains reproducible worked examples.

## Evidence and reproducibility

- Python examples in this README and the root documentation pages are executed by
  [`tests/test_docs.py`](tests/test_docs.py).
- Public imports, compatibility aliases and serialized field names are checked by the
  [API contract tests](tests/test_api_contracts.py).
- Release metadata and support claims are checked with
  [`python tools/check_release_state.py`](tools/check_release_state.py).
- Notebook source files live under `tools/notebooks/src/`; generated notebooks and
  stored outputs are reviewed separately by the notebook checks.
- Use explicit seeds where randomness affects a result. Reports retain warnings,
  assumptions and data-quality findings instead of hiding them.

## Scope and limitations

Results depend on the units, estimand, data quality and assumptions you supply, and
sequential and Bayesian functionality is exploratory unless it is calibrated and supported. The
[limitations and assumptions page](docs/limitations.md) states each limitation in full.

## Development and citation

Install the development dependencies with Poetry and run the focused documentation and
release checks:

```bash
poetry install
pytest tests/test_docs.py tests/test_release.py
python tools/check_release_state.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full validation workflow, the
[engineering records section](CONTRIBUTING.md#engineering-records) for repository decisions, and
[CITATION.cff](CITATION.cff) for citation metadata. doe4all is released under the
[MIT License](LICENSE).
