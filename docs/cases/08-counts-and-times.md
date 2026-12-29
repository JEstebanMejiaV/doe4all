# Case 8: Defect counts and repair times

**The problem.** A plant records defects per shift on three production lines, and
the maintenance team records how long repairs take. Counts and times are not
normally distributed: counts are non-negative integers whose variance grows with
the mean, and times are positive and skewed. A linear model on the raw numbers
gives negative predictions and the wrong uncertainty. Generalized linear models
(GLMs) fit this kind of data directly.

```python
import numpy as np
import pandas as pd
import doe4all as d

rng = np.random.default_rng(14)
```

## 1. Defect counts per shift

Each record is a shift on a line, with the hours it ran (the *exposure*), the line
speed and the supplier of the main raw material. Longer shifts have more defects
simply because there was more time to make them.

```python
n = 240
shifts = pd.DataFrame(
    {
        "line": rng.choice(["L1", "L2", "L3"], n),
        "shift": rng.choice(["day", "night"], n),
        "supplier": rng.choice(["north", "south"], n),
        "speed": rng.normal(0, 1, n),                       # standardized line speed
        "hours": rng.choice([6.0, 8.0, 10.0], n),
    }
)
rate = np.exp(
    -0.5                                                   # baseline defects per hour
    + 0.25 * (shifts["shift"] == "night")
    + 0.30 * (shifts["line"] == "L3")
    + 0.35 * (shifts["supplier"] == "south")
    + 0.20 * shifts["speed"]
)
# Real counts are more variable than Poisson: add shift-to-shift heterogeneity
frailty = rng.gamma(shape=6.0, scale=1 / 6.0, size=n)
shifts["defects"] = rng.poisson(shifts["hours"] * rate * frailty).astype(float)
shifts["log_hours"] = np.log(shifts["hours"])
print(shifts.head())
```

A Poisson model with `offset="log_hours"` models the *rate per hour*:

```python
poisson = d.glm(
    shifts, "defects", "line + shift + supplier + speed", family="poisson", offset="log_hours"
)
print(poisson.summary())

rate_ratios = np.exp(poisson.coefficients["estimate"]).rename("rate ratio")
print(rate_ratios.round(2))
```

A rate ratio of 1.3 for `shift[night]` would mean 30 % more defects per hour at
night, with everything else equal.

## 2. Check for overdispersion

The Poisson model assumes the variance equals the mean. Compare the Pearson
chi-square with its degrees of freedom: a ratio well above 1 means the counts are
more variable than the model allows, and its standard errors are too small.

```python
pearson = d.glm_residuals(poisson, "pearson")
dispersion = float((pearson**2).sum() / poisson.df_resid)
print("dispersion:", round(dispersion, 2))
```

Here the ratio is clearly above 1 (the simulation added shift-to-shift
heterogeneity, as real plants have). The fix that keeps the same coefficients but
corrects the standard errors is a *quasi-Poisson* fit, which estimates the
dispersion:

```python
quasi = d.glm(
    shifts, "defects", "line + shift + supplier + speed",
    family="poisson", offset="log_hours", estimate_dispersion=True,
)
comparison = pd.DataFrame(
    {
        "coef": poisson.coefficients["estimate"],
        "se_poisson": poisson.coefficients["std_error"],
        "se_quasi": quasi.coefficients["std_error"],
    }
)
print(comparison.round(3))
```

The coefficients agree and the quasi-Poisson standard errors are larger, so
fewer effects remain significant. Use those for decisions.

## 3. Is a factor worth keeping?

Compare nested models with a deviance test. With estimated dispersion the test
is an F test.

```python
without_supplier = d.glm(
    shifts, "defects", "line + shift + speed",
    family="poisson", offset="log_hours", estimate_dispersion=True,
)
print(d.compare_glm(without_supplier, quasi))
```

## 4. Repair times: a gamma model

Repair times are positive and right-skewed, with the spread growing with the
mean. A gamma GLM with a log link models *ratios* of mean times.

```python
m = 180
repairs = pd.DataFrame(
    {
        "fault": rng.choice(["electrical", "mechanical", "software"], m),
        "technician_years": rng.uniform(0, 15, m),
    }
)
mean_hours = np.exp(
    0.8
    + 0.5 * (repairs["fault"] == "mechanical")
    - 0.3 * (repairs["fault"] == "software")
    - 0.04 * repairs["technician_years"]
)
repairs["hours"] = rng.gamma(shape=3.0, scale=mean_hours / 3.0)

gamma = d.glm(repairs, "hours", "fault + technician_years", family="gamma", link="log")
print(gamma.summary())
print(np.exp(gamma.coefficients["estimate"]).rename("time ratio").round(3))
```

Each year of experience multiplies the expected repair time by about 0.97 (the
`technician_years` time ratio): roughly 3 % faster per year. Mechanical faults take
about 1.7 times as long as electrical ones. Predict for specific cases:

```python
cases = pd.DataFrame(
    {"fault": ["mechanical", "mechanical", "software"], "technician_years": [2.0, 12.0, 5.0]}
)
cases["expected_hours"] = d.predict_glm(gamma, cases)
print(cases.round(2))
```

For the gamma family the canonical inverse link can fail when the data are
better described by a multiplicative model (the error message says so); the log
link used here is the usual choice for times and costs.
