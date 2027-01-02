# doe4all

Python package for the design and analysis of experiments and observational
studies. It covers the whole workflow: generate and evaluate a design, randomize
the runs, analyze the results, plan sample size, and estimate effects from
observational data.

Every function takes and returns pandas objects, uses only numpy, pandas and
scipy (matplotlib is optional), and gives the same result for the same `seed`.

## Install

```bash
pip install doe4all            # numpy, pandas, scipy
pip install "doe4all[plots]"   # adds matplotlib
```

Python 3.10 or later.

## Everyday experiments

If you are new to experiments, start with [`doe4all.personal`](personal.md). It uses
ordinary lists and dictionaries and returns a short answer in plain English:

```python
from doe4all.personal import compare_options

print(compare_options({
    "coffee": [7, 8, 6, 7],
    "tea": [5, 6, 5, 6],
}))
```

The [everyday experiments guide](personal.md) also covers before-and-after measurements,
two-choice settings and choosing a starting number of trials.

## A first experiment

Design a 2³ factorial with two replicates, randomize the run order, "run" the
experiment (here the responses are simulated), and analyze it.

```python
import numpy as np
import doe4all as doe

design = doe.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]}, replicates=2)
runs = doe.randomize(design, seed=1)

rng = np.random.default_rng(1)
runs["y"] = (
    10 + 3 * runs["A"] - 2 * runs["B"] + 1.5 * runs["A"] * runs["B"]
    + rng.normal(scale=0.5, size=len(runs))
)

table = doe.anova(runs, "y", ["A", "B", "C"])
print(doe.summary(table))
```

The `summary` function prints any result as an aligned table. Result objects also
have a `.summary()` method, and `str(result)` gives the same text:

```python
fit = doe.fit(runs, "y", "A + B + A:B")
print(fit.summary())
print(doe.conf_int(fit))
```

```text
Linear model: y ~ A + B + A:B
=============================
Observations         16
Residual df          12
R-squared            0.9894
...
```

## Where next

- [Professional workflow](professional.md): connect a study brief, comparable design,
  execution record, unit-aware analysis, audit, report, decision and independent
  confirmation.
- [Case studies](notebooks/index.md): thirteen realistic worked notebooks, from process
  optimization to A/B testing, beginner-friendly personal experiments and a complete
  twelve-run report in four formats, each with context, code, output and plots.
- [Reports and data](reports.md): reusable reports, interactive factor exploration,
  independent exporters and documented reproducible case data.
- [Fixed-horizon A/B tests](ab.md): plan variants and metrics, assign locally, audit SRM
  and losses, estimate original-assignment effects and decide with guardrails.
- [Sequential and Bayesian experimentation](sequential.md): adjust for valid history,
  monitor only at planned looks, compare posterior practical benefit with expected loss,
  and report adopt, reject, inconclusive or review-data decisions.
- [Decision-rule examples](examples/decision-rules.md): combine primary evidence,
  guardrails, data-quality blockers and exploratory metrics.
- [Designing experiments](design.md): factorial, screening, blocked, response
  surface, mixture and optimal designs, and how to augment them.
- [Analyzing experiments](analysis.md): ANOVA (Types I, II and III), effects,
  models, post-hoc tests, GLMs, mixed models and model selection.
- [Power and sample size](power.md) covers analytical power, simulation, budgets and measurement options.
- [Observational studies](observational.md) covers comparability, ATE and ATT,
  matching, uncertainty, hidden confounding and missing outcomes.
- [Advanced causal inference](advanced.md#staggered-adoption-difference-in-differences):
  validate panels, estimate staggered-adoption effects, inspect event time and test
  placebo periods.
- [Limitations and assumptions](limitations.md): the single full statement of units,
  estimands, uncertainty, missing data and exploratory methods.
- [Robust design, mixtures and quality](quality.md): Taguchi, Scheffé models,
  gauge R&R and capability.

All Python examples in this site are run by the test suite, so they stay correct.
