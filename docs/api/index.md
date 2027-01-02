# API reference

Core public functions are also available at the top level, for example `doe4all.fit`.
The beginner functions for everyday experiments live under `doe4all.personal` and are
explained in the [Everyday experiments guide](../personal.md).

| Page | Modules |
| --- | --- |
| [Design](design.md) | `doe4all.design` |
| [Planning](planning.md) | `doe4all.planning` |
| [Optimal designs and augmentation](optimal.md) | `doe4all.optimal`, `doe4all.augment` |
| [Analysis](analysis.md) | `doe4all.analysis` |
| [Advanced inference](inference.md) | `doe4all.inference` |
| [Models and tests](models.md) | `doe4all.glm`, `doe4all.ancova`, `doe4all.mixed`, `doe4all.selection`, `doe4all.posthoc`, `doe4all.nonparametric`, `doe4all.transform` |
| [Power](power.md) | `doe4all.power`, `doe4all.simulation`, `doe4all.economics` |
| [Observational](observational.md) | `doe4all.observational` |
| [Causal inference](causal.md) | `doe4all.causal` |
| [Quality](quality.md) | `doe4all.robust`, `doe4all.mixture`, `doe4all.msa` |
| [Plots](plots.md) | `doe4all.plots` |
| [Reports](report.md) | `doe4all.report` |
| [Personal API](../personal.md#supported-symbols) | `doe4all.personal` |
| [A/B tests](ab.md) | `doe4all.ab` |
| [Sequential and Bayesian experimentation](sequential.md) | `doe4all.sequential` |
| [Data cases](../reports.md#reproducible-cases) | `doe4all.data` |

New documentation should use `doe4all.data` and `doe4all.report`. The existing
`doe4all.cases` and `doe4all.reporting` modules remain available as compatibility paths;
the full import and serialization contract is in the [API and compatibility matrix](../engineering/quality-validation.md#public-api-and-compatibility-matrix).

## Printing results

::: doe4all.summary
