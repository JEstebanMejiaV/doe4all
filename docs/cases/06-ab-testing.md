# Case 6: An online A/B test, from sample size to decision

**The problem.** An online shop tests two new checkout pages (B and C) against the
current one (control). The conversion rate is about 4 %, and the team cares about
a lift of 0.4 percentage points (4.0 % to 4.4 %). Two questions come before the
data: how much traffic is needed, and how will the three-way comparison be
analyzed without fooling ourselves?

```python
import numpy as np
import pandas as pd
from scipy import stats
import doe4all as d

rng = np.random.default_rng(10)
```

## 1. How much traffic do we need? (power by simulation)

A 4 % rate is far from the normal-approximation sweet spot for small samples, and
the analysis will be a chi-square test, so simulate the whole study: draw the
conversions, run the test, count how often it detects the lift.

```python
baseline, lift = 0.040, 0.004

def one_test(rng, n):
    control = rng.binomial(n, baseline)
    variant = rng.binomial(n, baseline + lift)
    table = [[control, n - control], [variant, n - variant]]
    return stats.chi2_contingency(table, correction=False)[1]     # p-value

for n in (20_000, 40_000, 60_000):
    result = d.simulate_power(lambda g: one_test(g, n), n_sim=400, alpha=0.05, seed=1)
    print(f"{n:>6} visitors per arm: power {result.power:.2f}  "
          f"(95% CI {result.ci[0]:.2f} to {result.ci[1]:.2f})")
```

Pick the smallest size that reaches 80 % power (about 40 000 visitors per arm
here), and decide the duration **before** looking at any data.

Because the study compares two variants with the control, split the 5 % false
positive budget: the test below uses a Holm correction for the two comparisons.

## 2. Run the test and tabulate

Traffic arrives from mobile and desktop users, with different baseline
conversion. Keep the data by variant, device and week: 24 cells.

```python
variants, devices = ("A_control", "B_page", "C_page"), ("mobile", "desktop")
cells = pd.DataFrame(
    [(v, dev, week) for v in variants for dev in devices for week in range(1, 5)],
    columns=["variant", "device", "week"],
)
cells["visitors"] = np.where(cells["device"] == "mobile", 6_500, 3_500)   # per week
true_rate = {                      # the truth the simulation will hide from the analysis
    ("A_control", "mobile"): 0.034, ("A_control", "desktop"): 0.050,
    ("B_page", "mobile"): 0.037, ("B_page", "desktop"): 0.055,
    ("C_page", "mobile"): 0.034, ("C_page", "desktop"): 0.058,
}
cells["conversions"] = [
    rng.binomial(int(n), true_rate[(v, dev)])
    for v, dev, n in zip(cells["variant"], cells["device"], cells["visitors"])
]
cells["rate"] = cells["conversions"] / cells["visitors"]
print(cells.groupby(["variant", "device"])[["visitors", "conversions"]].sum())
```

## 3. Model the rate

A binomial GLM with `visitors` as weights compares variants while adjusting for
device. Coefficients are differences from the *first level in alphabetical order*,
so the control is named `A_control` to make it the reference (a variant named
`B` would otherwise sort before `control` and silently become the baseline). Without that adjustment, a variant that happened to get more desktop
traffic would look better for the wrong reason.

```python
model = d.glm(cells, "rate", "variant + device", family="binomial", weights="visitors")
print(model.summary())

est = model.coefficients
print("odds ratios vs control:")
for name in ("variant[B_page]", "variant[C_page]"):
    lo, hi = est.loc[name, "estimate"] - 1.96 * est.loc[name, "std_error"], \
             est.loc[name, "estimate"] + 1.96 * est.loc[name, "std_error"]
    print(f"  {name}: {np.exp(est.loc[name, 'estimate']):.3f}  ({np.exp(lo):.3f} to {np.exp(hi):.3f})")
```

## 4. Decide without fooling yourself

Two variants means two tests, and every extra test raises the chance of a false
winner. Correct the p-values.

```python
raw = est.loc[["variant[B_page]", "variant[C_page]"], "p_value"]
adjusted = pd.Series(d.adjust_pvalues(raw.to_numpy(), method="holm"), index=raw.index)
print(pd.DataFrame({"raw p": raw, "Holm p": adjusted}).round(4))
```

Then ask whether the effect is the same on both devices. Compare the additive
model with one that lets each variant behave differently on each device:

```python
reduced = model
full = d.glm(cells, "rate", "variant * device", family="binomial", weights="visitors")
print(d.compare_glm(reduced, full))
```

A small p-value here means the winner depends on the device (for example, a
page that works on desktop but not on mobile), and rolling it out everywhere
would be a mistake. Look at the observed rates:

```python
by_device = cells.groupby(["device", "variant"])[["conversions", "visitors"]].sum()
by_device["rate"] = by_device["conversions"] / by_device["visitors"]
print(by_device.round(4))
```

Here page C does nothing on mobile (about 3.6 % for every variant) and lifts
desktop from about 4.7 % to 6.0 %, which is exactly what the interaction test
picks up. Report the effect per device in that case. Use the
confidence interval, not only the p-value: a variant can be "significant" and
still be worth less than the cost of changing the page.
