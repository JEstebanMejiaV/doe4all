# Case 10: Experimenting in stages

**The problem.** A plasma etching tool has seven settings that could affect the
etch rate. Each run costs a wafer and an hour. Rather than commit to one big
design, work in stages and decide the next step from what the last one showed:

1. A small screening design (8 runs).
2. If it leaves doubt, add runs that resolve it: a **fold-over**.
3. Once the important factors are known, add the runs that a **response surface**
   needs, reusing what you already have.

```python
import numpy as np
import pandas as pd
import doe4all as d
from doe4all.analysis import rsm_formula

rng = np.random.default_rng(77)
factors = ["power", "pressure", "gas_flow", "temp", "time", "bias", "spacing"]


def etch(coded, day=0.0, noise=6.0):
    """Stand-in for the tool: etch rate in nm/min for coded settings.

    Note that temperature does nothing; what matters is power, pressure and the
    interaction between them.
    """
    p, pr, g, tm = (np.asarray(coded[k], float) for k in ["power", "pressure", "gas_flow", "time"])
    rate = 400 + 60 * p - 35 * pr + 25 * p * pr + 10 * g + 4 * tm - 25 * p**2 - 8 * pr**2
    return rate + day + rng.normal(0, noise, len(p))
```

## Stage 1: screen seven factors in eight runs

```python
generators = "a b c d=ab e=ac f=bc g=abc"           # the classic 2^(7-4) fraction
print("resolution:", d.resolution(generators))      # 3
stage1 = d.fractional_factorial(generators)
stage1.columns = factors
stage1["etch"] = etch(stage1)

effects = d.factorial_effects(stage1[factors], stage1["etch"], max_order=1)
print(effects.round(1))
print(d.lenth(effects["effect"]).summary())
```

Power is clearly active and pressure (-68) is nearly as large. Lenth's method is
conservative with only seven effects, so it flags power alone. But temperature
(+49) is also too large to ignore. In a resolution III design, main effects are
confounded with two-factor interactions, and the column for `temp` is the product
of the columns for `power` and `pressure`:

```python
print("temp is confounded with:", d.alias_structure(generators, max_order=2)["d"][:3], "...")
print("temp column equals power x pressure:",
      bool((stage1["temp"] == stage1["power"] * stage1["pressure"]).all()))
```

So the "temperature effect" may really be the power-by-pressure interaction. Eight
runs cannot tell them apart. Do not run a new experiment from scratch.

## Stage 2: fold over to separate them

A fold-over repeats the same runs with every sign reversed. In a resolution III
design that removes the confounding between main effects and two-factor
interactions. The second set of runs happens on another day, and tools drift, so
include a `day` term in the analysis.

```python
both = d.foldover(stage1[factors])                       # 16 runs, 'block' = 1 or 2
both["day"] = both["block"].map({1: -1.0, 2: 1.0})
both["etch"] = etch(both, day=np.where(both["block"] == 2, 8.0, 0.0))

main = d.fit(both, "etch", " + ".join(factors) + " + day")
print(main.coefficients[["estimate", "p_value"]].round(3))
```

Now the `temp` coefficient is near zero and the other candidates (bias, spacing)
stay quiet: temperature was an illusion created by the confounding. Let a
forward search, which respects hierarchy, propose the model from the main effects
and interactions. With only 16 runs, information criteria such as AIC and BIC
reward almost every extra term (the search refuses models with fewer than three
residual degrees of freedom, but still over-fits noise), so use partial F tests at
the 5 % level, which are steadier on small designs:

```python
chosen = d.select_model(
    both, "etch", factors + ["day"], max_order=2, direction="forward", criterion="pvalue"
)
print(chosen.summary())
```

The search recovers power, pressure and their interaction, plus gas flow, a small
real effect. Because the interaction is no longer hidden in the `temp` column, you
now know what to model in the next stage.

## Stage 3: add the runs a response surface needs

The factors that matter are power and pressure. To model curvature you need more
than two levels of each. You already have the four corner runs, so extend them
instead of starting over. Two options:

```python
quad = rsm_formula(["power", "pressure"])
square = d.full_factorial({"power": [-1.0, 1.0], "pressure": [-1.0, 1.0]})

# Option A: the standard central composite design (axial + center points)
ccd = d.add_axial_points(square, center=3)

# Option B: let the computer pick the best 5 extra runs from a candidate grid
grid = d.full_factorial(
    {"power": np.linspace(-1.4, 1.4, 7), "pressure": np.linspace(-1.4, 1.4, 7)}
)
cheaper = d.augment_d_optimal(square, grid, quad, n_add=5)

for name, design in {"central composite": ccd, "optimal augmentation": cheaper}.items():
    crit = d.design_criteria(design, quad, seed=1)
    print(f"{name:22s} runs={len(design):2d}  D-eff={crit['d_efficiency']:.2f}  "
          f"G-eff={crit['g_efficiency']:.2f}")
```

The composite design costs two more runs but has pure-error degrees of freedom
(from the center points) to test the model. Take it, randomize and run:

```python
ccd = d.randomize(ccd, seed=5)
ccd["etch"] = etch(ccd.assign(gas_flow=0.0, time=0.0))

surface = d.rsm_fit(ccd, "etch", ["power", "pressure"])
print(surface.summary())
print(d.lack_of_fit(surface.fit))
```

## Decide the next stage

```python
fit = d.fit(ccd, "etch", quad)
best = d.desirability(
    {"etch": fit},
    {"etch": d.Target("max", low=350, high=520)},
    {"power": (-1.41, 1.41), "pressure": (-1.41, 1.41)},
)
print(best.round(2))
print("stationary point of the surface:", surface.stationary_point.round(2).to_dict())
```

Look at what the surface says. One eigenvalue is almost zero, so the surface is a
rising ridge rather than a hill: the stationary point (power and pressure several
coded units away) lies far outside the tested region and must not be trusted, and
the best setting inside the region (low pressure, moderate power) sits on the
edge. The optimum is not yet bracketed. The next stage is to move the design in
that direction (see `d.steepest_path`) rather than to trust an extrapolation. Each
stage used the last one's information, and none of the runs was wasted.
