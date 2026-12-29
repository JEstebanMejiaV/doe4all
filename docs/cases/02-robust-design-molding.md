# Case 2: Making a molded part insensitive to the shop floor

**The problem.** An injection-molded housing must measure 25.00 mm. The average
is right, but parts scatter when the resin lot or the humidity changes, and you
cannot control either on the shop floor. You cannot remove the noise, so the goal
is to find machine settings under which the part barely reacts to it. That is
*robust parameter design*.

**The plan.**

- Four machine settings you control (the *inner array*), each at three levels,
  run on a Taguchi L9 array (9 runs).
- Two noise factors you can only control in the test (the *outer array*), a 2²
  design: humidity and resin lot.
- Every machine setting is tested under every noise condition (a *crossed
  array*, 9 × 4 = 36 measurements).
- Summarize each machine setting by its signal-to-noise (S/N) ratio. For a
  "hit the target" characteristic that is `10 log10(mean² / variance)`: bigger
  means more consistent.

```python
import numpy as np
import pandas as pd
import doe4all as d

rng = np.random.default_rng(7)

inner = d.taguchi("L9")                     # columns c1..c4 with levels 1, 2, 3
inner.columns = ["melt_temp", "inj_pressure", "cooling_time", "hold_pressure"]
outer = d.full_factorial({"humidity": [-1, 1], "resin_lot": [-1, 1]})

layout = d.crossed_array(inner, outer)
print(layout.shape)
print(layout.head(4))
```

## Run the experiment

`part_size` plays the shop floor: the melt temperature moves the average,
while injection pressure and cooling time decide how strongly humidity and lot
get through to the part.

```python
def part_size(row):
    """Stand-in for the press. Returns the measured dimension in mm."""
    centered = {k: row[k] - 2 for k in inner.columns}          # levels -1, 0, +1
    mean = 25.0 + 0.05 * centered["melt_temp"] + 0.03 * centered["cooling_time"] \
        - 0.02 * centered["hold_pressure"]
    sensitivity = 0.10 - 0.035 * centered["inj_pressure"] - 0.02 * centered["cooling_time"]
    noise_effect = sensitivity * (0.8 * row["humidity"] + 0.6 * row["resin_lot"])
    return mean + noise_effect + rng.normal(0, 0.01)

layout["dimension"] = layout.apply(part_size, axis=1)

# One row per machine setting, one column per noise condition
responses = layout.pivot(index="inner_run", columns="outer_run", values="dimension").to_numpy()
print(responses.round(3))
```

## Analysis

```python
result = d.taguchi_analysis(inner, responses, kind="nominal")
print(result.summary())
```

The importance table ranks the factors by how much they change the S/N ratio
(`delta_sn`), and `pct_contribution` says how much of the S/N variation each one
explains. Injection pressure and cooling time are the *robustness* factors:
choose their levels with the highest S/N.

Melt temperature barely affects the S/N, but it does move the average. That makes
it the **adjustment factor**: first pick the robust settings, then tune the
average with the factor that does not hurt robustness.

```python
levels = result.level_means
sn = levels.pivot(index="level", columns="factor", values="mean_sn")
mean_size = levels.pivot(index="level", columns="factor", values="mean_response")
print(sn.round(2))
print(mean_size.round(3))

choice = {k: int(v) for k, v in result.best_levels.items()}   # highest S/N level of each factor
# Adjustment factor: take the melt temperature whose average is closest to target
choice["melt_temp"] = int((mean_size["melt_temp"] - 25.0).abs().idxmin())
print("chosen levels:", choice)
```

## Confirmation run

Predict the S/N at the chosen settings, then test them under all noise
conditions and compare.

```python
setting = {k: v for k, v in choice.items()}
confirm = outer.assign(**setting)
confirm["dimension"] = confirm.apply(part_size, axis=1)

print("predicted S/N:", round(result.predicted_sn, 1), "dB")
print("measured  S/N:", d.signal_to_noise(confirm[["dimension"]].T.to_numpy(), "nominal").round(1)[0], "dB")
print("spread under noise (mm):", round(confirm["dimension"].std(), 4))
print("spread at the middle levels, run 5 (mm):", round(responses[4].std(ddof=1), 4))
```

The additive prediction is only approximate (here 53.0 dB predicted against about
54 dB measured), but the spread under noise should be clearly smaller than at the
middle levels. If it is not, an interaction between the control factors is at
work, and a follow-up experiment on the two robustness factors is the next step.
