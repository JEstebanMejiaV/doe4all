# Power for designed experiments

Use a realized full or fractional factorial, an optimal schedule or a response surface matrix. Encode interaction and polynomial columns exactly as at closeout. Aliased terms and saturated fits stop the calculation. A coefficient for a coded ±1 main effect is half the high-minus-low difference. For split plots supply whole-plot IDs and random SDs. GLS assumes known variance ratios and does not estimate them by REML. For independent binomial or Poisson data specify the family and a simulation count.

```python
import doe4all as doe

print(doe.anova_power([10, 11, 12], n=8, n_sim=500, seed=3))
design = doe.full_factorial({"A": [-1,1], "B": [-1,1]}, replicates=3)
print(doe.design_power(design, "A * B",
    {"Intercept": 0, "A": 1, "B": 0, "A:B": .5}, "A:B", n_sim=500, seed=8))
```

## API

::: doe4all.design_power
