# doe4all

[![PyPI](https://img.shields.io/pypi/v/doe4all.svg)](https://pypi.org/project/doe4all/)
[![Python](https://img.shields.io/pypi/pyversions/doe4all.svg)](https://pypi.org/project/doe4all/)
[![CI](https://github.com/JEstebanMejiaV/doe4all/actions/workflows/ci.yml/badge.svg)](https://github.com/JEstebanMejiaV/doe4all/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-online-4c8bf5.svg)](https://jestebanmejiav.github.io/doe4all/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**doe4all** is a Python package for designing and analyzing experiments and observational
studies. It covers the full path from a randomized run sheet to estimated effects,
uncertainty, diagnostics and a practical decision.

There are two ways to use it:

- [`doe4all.personal`](https://jestebanmejiav.github.io/doe4all/personal/) provides four
  simple functions for everyday questions and returns answers in plain English.
- The main `doe4all` API provides factorial, response-surface, mixture, quality,
  observational, power and model-based tools for technical studies.

## Install

```bash
pip install doe4all
pip install "doe4all[plots]"   # optional matplotlib support
```

Python 3.10 or later is supported.

## Everyday experiments in 30 seconds

Use `doe4all.personal` when you have repeated results from a small everyday comparison.
The function accepts ordinary dictionaries and returns the decision, the size of the
difference and a plain-language confidence label.

```python
from doe4all.personal import compare_options

print(compare_options({
    "coffee": [7, 8, 6, 7],
    "tea": [5, 6, 5, 6],
}))
```

The same module includes `compare_before_after` for paired measurements,
`compare_settings` for two-choice settings and `how_many_trials` for a starting number
of repetitions. See the [everyday experiments guide](https://jestebanmejiav.github.io/doe4all/personal/)
or open the [personal quickstart in Google Colab](https://colab.research.google.com/github/JEstebanMejiaV/doe4all/blob/main/docs/notebooks/12-personal-quickstart.ipynb).

## A first technical experiment

The core API uses pandas tables. This complete example creates a small randomized
factorial experiment, simulates a response and fits a model. The same objects can be
replaced with measurements from a real experiment.

```python
import numpy as np
import doe4all as doe

design = doe.full_factorial(
    {"temperature": [-1, 1], "pressure": [-1, 1], "speed": [-1, 1]},
    replicates=2,
)
runs = doe.randomize(design, seed=1)
rng = np.random.default_rng(1)
runs["yield"] = (
    80
    + 4 * runs["temperature"]
    - 2 * runs["pressure"]
    + 1.5 * runs["temperature"] * runs["pressure"]
    + rng.normal(scale=0.8, size=len(runs))
)

print(doe.anova(runs, "yield", ["temperature", "pressure", "speed"]))
fit = doe.fit(runs, "yield", "temperature + pressure + temperature:pressure")
print(fit.summary())
```

For a guided explanation, see [Designing experiments](https://jestebanmejiav.github.io/doe4all/design/)
and [Analyzing experiments](https://jestebanmejiav.github.io/doe4all/analysis/).

## Choose a starting point

| Question | Start here |
| --- | --- |
| I have a small everyday question | [`doe4all.personal`](https://jestebanmejiav.github.io/doe4all/personal/) |
| I need a factorial, screening or response-surface design | [`doe4all.design`](https://jestebanmejiav.github.io/doe4all/api/design/) and the [design guide](https://jestebanmejiav.github.io/doe4all/design/) |
| I need ANOVA, effects, models or diagnostics | [`doe4all.analysis`](https://jestebanmejiav.github.io/doe4all/api/analysis/) and the [analysis guide](https://jestebanmejiav.github.io/doe4all/analysis/) |
| I need sample size or power | [`doe4all.power`](https://jestebanmejiav.github.io/doe4all/api/power/) and the [power guide](https://jestebanmejiav.github.io/doe4all/power/) |
| Treatment was not randomized | [`doe4all.observational`](https://jestebanmejiav.github.io/doe4all/api/observational/) |
| I need GLMs, mixed models or model selection | [Models and tests](https://jestebanmejiav.github.io/doe4all/api/models/) |
| I need optimal, robust or mixture designs | [Optimal designs](https://jestebanmejiav.github.io/doe4all/api/optimal/) and [quality](https://jestebanmejiav.github.io/doe4all/quality/) |
| I want a worked example | [Case studies](https://jestebanmejiav.github.io/doe4all/notebooks/) |

## Modules

The public core functions are also available at the top level, for example
`import doe4all as doe`. The beginner functions intentionally remain under
`doe4all.personal` so the main API stays focused on technical workflows.

<details>
<summary>See the module map</summary>

| Module | Main capabilities |
| --- | --- |
| `doe4all.design` | Factorial, fractional factorial, screening, blocked, split-plot, response-surface, mixture, space-filling and optimal designs |
| `doe4all.analysis` | ANOVA, effects, linear models, confidence and prediction intervals, diagnostics, curvature and lack-of-fit checks, response surfaces and desirability |
| `doe4all.posthoc` | Pairwise comparisons and p-value adjustment |
| `doe4all.nonparametric` | Kruskal-Wallis, Friedman, Welch ANOVA and permutation ANOVA |
| `doe4all.transform` | Box-Cox and Yeo-Johnson transformations |
| `doe4all.power` | Power and sample size for t tests, ANOVA and factorial designs |
| `doe4all.observational` | Propensity scores, balance, matching, IPW, AIPW and difference-in-differences |
| `doe4all.glm` | Binomial, Poisson and gamma generalized linear models |
| `doe4all.ancova` | ANCOVA, adjusted means and equal-slope checks |
| `doe4all.mixed` | Mixed models for repeated measures, split-plots and random blocks |
| `doe4all.selection` | Hierarchical AIC, BIC and stepwise model selection |
| `doe4all.optimal` and `doe4all.augment` | D-, A-, I- and G-optimal designs, fold-over and design augmentation |
| `doe4all.robust`, `doe4all.mixture` and `doe4all.msa` | Taguchi methods, mixture optimization, gauge R&R and capability |
| `doe4all.simulation` | Power by simulation for arbitrary designs and models |
| `doe4all.plots` | Effect, main-effect, interaction, residual, contour, balance and design-space plots |

</details>

## Case studies

Twelve worked notebooks contain the narrative, code, stored output and plots. They cover
process optimization, robust design, field trials, mixtures, measurement systems, A/B
testing, observational studies, counts, multicenter trials, staged experimentation and
beginner-friendly personal experiments.

Browse the [case-study index](https://jestebanmejiav.github.io/doe4all/notebooks/) or open
the [personal quickstart in Colab](https://colab.research.google.com/github/JEstebanMejiaV/doe4all/blob/main/docs/notebooks/12-personal-quickstart.ipynb).

## Documentation

The [documentation site](https://jestebanmejiav.github.io/doe4all/) contains the guides,
API reference and runnable case studies. Every Python example in `docs/` and this README
is checked by the test suite.

## Development

```bash
poetry install
python tools/check_repository_hygiene.py
pytest                       # fast loop
pytest -n auto               # in parallel
pytest --runslow             # include notebook execution
HYPOTHESIS_PROFILE=ci RUN_SLOW=1 pytest -n auto   # CI-equivalent tests
black doe4all tests tools/check_repository_hygiene.py
isort --profile black doe4all tests tools/check_repository_hygiene.py
mypy
mkdocs build --strict
```

CI runs lint, types, documentation and a fast compatibility matrix on pull requests:
Python 3.10, 3.12 and 3.15 on Ubuntu plus Python 3.12 on Windows. The full Python
3.10–3.15 matrix and macOS run on `main`, weekly and by manual dispatch. Repository
hygiene is checked in both workflows.

## License

Released under the [MIT License](LICENSE).
