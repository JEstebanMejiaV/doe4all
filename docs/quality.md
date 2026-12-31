# Robust design, mixtures and quality

## Taguchi robust design

Cross a control-factor array (inner) with noise factors (outer). Each inner run
is measured at every outer run, and the signal-to-noise ratio (S/N) summarizes
the response over the noise.

```python
import numpy as np
import pandas as pd
import doe4all as doe

inner = doe.taguchi("L8")                                       # seven 2-level factors
outer = doe.full_factorial({"N1": [-1, 1], "N2": [-1, 1]})
layout = doe.crossed_array(inner, outer)
print(len(layout))                                            # 8 x 4 runs

rng = np.random.default_rng(0)
level = lambda col: np.where(inner[col] == 1, 1.0, -1.0)
strength = 50 + 6 * level("c1") + 2 * level("c3")
responses = strength[:, None] + rng.normal(scale=0.8, size=(8, 4))   # one row per inner run

result = doe.taguchi_analysis(inner, responses, kind="larger")
print(result.summary())
print(doe.signal_to_noise([[10.0, 11.0, 9.0]], "nominal"))
```

## Mixture experiments

Scheffé models have no intercept: the components sum to one.

```python
design = pd.concat([doe.simplex_lattice(3, 2), doe.simplex_centroid(3).tail(1)], ignore_index=True)
design["strength"] = (
    20 * design["x1"] + 35 * design["x2"] + 28 * design["x3"]
    + 30 * design["x1"] * design["x2"] + rng.normal(scale=0.3, size=len(design))
)
model = doe.mixture_fit(design, "strength", ["x1", "x2", "x3"], model="quadratic")
print(model.summary())

best = doe.mixture_optimum(model, maximize=True, upper={"x2": 0.7})
print(best)
```

## Measurement systems

A gauge R&R study measures every part with every operator several times.

```python
rows = []
part_effect = rng.normal(0, 5, 10)
operator_effect = rng.normal(0, 0.5, 3)
for p in range(10):
    for o in range(3):
        for _ in range(3):
            rows.append((p, o, 50 + part_effect[p] + operator_effect[o] + rng.normal(0, 0.4)))
study = pd.DataFrame(rows, columns=["part", "operator", "reading"])

grr = doe.gauge_rr(study, "reading", "part", "operator")
print(grr.summary())
```

## Process capability

```python
measurements = rng.normal(10.02, 0.12, 100)
cap = doe.capability(measurements, lsl=9.6, usl=10.4)
print(cap.summary())
```
