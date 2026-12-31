# Predictive assurance

Use independent planning distributions estimated from external information. Assurance counts significant improvements in the desired direction. Mean two-sided power includes significant effects in either direction. The share of parameter draws attaining the target answers a third question. The Wilson limits describe Monte Carlo error, while the 5th, 50th and 95th power percentiles summarize uncertainty in the inputs.

```python
import doe4all as doe

result = doe.assurance(runs=24, effect_distribution=("normal", 1, .2),
    sigma_distribution=("uniform", .8, 1.5), target_power=.8,
    n_sim=10000, seed=42)
print(result)
```

## API

::: doe4all.assurance
