# doe4all

Python package for the design and analysis of experiments and observational studies.

## Install

```bash
pip install .
```

## Modules

- `doe4all.design`: `full_factorial`, `fractional_factorial`, `randomize`, `randomized_block`, `latin_square`, `central_composite`, `box_behnken`.
- `doe4all.analysis`: `anova_oneway`, `factorial_effects`.
- `doe4all.observational`: `propensity_scores`, `balance_table`, `standardized_mean_difference`, `ate_ipw`, `match_nearest`.

## Example

```python
import doe4all as d

design = d.randomize(d.full_factorial({"A": [-1, 1], "B": [-1, 1]}), seed=1, replicates=2)
effects = d.factorial_effects(design[["A", "B"]], y)  # y: measured responses, same order
```

```python
ps = d.propensity_scores(X, treated)
ate = d.ate_ipw(y, treated, ps)
print(d.balance_table(X, treated))
```

## Development

```bash
poetry install
pytest
```
