# Case 5: Can we trust the gauge, and is the process capable?

**The problem.** A shaft diameter is specified as 10.00 ± 0.10 mm. Parts are
measured with a digital caliper by several operators. Before anyone calls the
process capable you must answer two questions in this order:

1. Is the measurement system good enough? (gauge R&R)
2. Given that, is the *process* capable? (capability indices)

Answering the second question with a poor gauge is a common mistake: the gauge
noise inflates the apparent variation and hides what the process really does.

```python
import numpy as np
import pandas as pd
import doe4all as d

rng = np.random.default_rng(31)
```

## 1. Gauge R&R study

Choose 10 parts that span the real process variation, have 3 operators measure
every part twice, in random order, without knowing which part is which.

```python
parts, operators, repeats = 10, ["Ana", "Beto", "Carla"], 2
part_true = rng.normal(10.00, 0.045, parts)                 # real part-to-part variation
operator_bias = dict(zip(operators, rng.normal(0, 0.003, 3)))

rows = [
    (p + 1, op, r + 1, part_true[p] + operator_bias[op] + rng.normal(0, 0.004))
    for p in range(parts) for op in operators for r in range(repeats)
]
study = pd.DataFrame(rows, columns=["part", "operator", "repeat", "diameter"])
study = study.sample(frac=1, random_state=1).reset_index(drop=True)   # random run order
print(study.head())
```

```python
grr = d.gauge_rr(study, "diameter", "part", "operator")
print(grr.summary())
```

How to read it:

- **%StudyVar of Total Gauge R&R** is the share of the total spread that comes
  from the gauge. Below 10 % the gauge is good; 10 to 30 % may be acceptable
  depending on the use; above 30 % fix the gauge first.
- **Repeatability** is the noise of one operator measuring the same part again.
  **Reproducibility** is the difference between operators. A large reproducibility
  usually calls for training or a clearer procedure.
- **ndc** (number of distinct categories) says how many groups the gauge can tell
  apart. Five or more is the usual minimum.
- The **interaction** between part and operator (an operator who measures some
  parts differently) is pooled into the error when it is not significant. The
  summary reports whether that happened.

```python
components = grr.components[["pct_contribution", "pct_study_var"]]
print(components.round(2))
print("ndc =", int(grr.ndc))
```

In this study the gauge takes about 17 % of the study variation: in the marginal
zone. Repeatability is only 9 %, and the larger part is reproducibility (14 %),
with operators measuring slightly differently. So the fix is not a better caliper:
it is a common measuring procedure and a short training session. The ndc of 8 says
the gauge can already separate eight groups of parts, which is enough for process
monitoring.

## 2. Process capability

Now measure 100 consecutive parts from production.

```python
production = rng.normal(10.015, 0.021, 100)         # slightly off-center
cap = d.capability(production, lsl=9.90, usl=10.10)
print(cap.summary())
```

- **Cp** compares the tolerance width with the process spread, and ignores where
  the process is centered. **Cpk** also penalizes being off-center. Both use the
  *within* variation (short-term). **Pp** and **Ppk** use the *overall*
  variation, including drift.
- A common requirement is Cpk ≥ 1.33. The gap between Cp and Cpk is the price of
  the off-center mean: shifting the mean to 10.00 would recover it.
- `ppm_expected` is the predicted share of parts outside the specification, in
  parts per million, assuming a normal distribution.

```python
centered = production - production.mean() + 10.00
print("Cpk now     :", round(cap.cpk, 2))
print("Cpk centered:", round(d.capability(centered, 9.90, 10.10).cpk, 2))
```

## 3. Separating process from gauge

The measured variation includes the gauge's. Subtracting the gauge variance
estimated in the study gives the variation of the process itself.

```python
gauge_variance = grr.components.loc["Total Gauge R&R", "variance"]
observed_variance = production.var(ddof=1)
true_sigma = np.sqrt(max(observed_variance - gauge_variance, 0.0))
print("observed sigma:", round(np.sqrt(observed_variance), 4))
print("process sigma :", round(true_sigma, 4))
print("Pp corrected  :", round(0.20 / (6 * true_sigma), 2), " measured:", round(cap.pp, 2))
```

With a good gauge the correction is tiny. If it were large, the capability you
estimated would be wrong for a reason that has nothing to do with the process.
