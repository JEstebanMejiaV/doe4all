# %% [markdown]
# # Case 1: Optimizing a chemical process
#
# | | |
# | --- | --- |
# | **Industry** | Specialty chemicals, batch manufacturing |
# | **Question** | Which settings maximize the yield of a reaction while keeping an impurity low? |
# | **Methods** | Fractional factorial screening, Lenth's method, curvature test, central composite design, response surface model, desirability, confirmation runs |
# | **Library functions** | `fractional_factorial`, `factorial_effects`, `lenth`, `curvature_test`, `central_composite`, `rsm_fit`, `desirability`, `predict_interval` |
#
# ## Question
#
# Which settings maximize the yield of a reaction while keeping an impurity low?
#
# ## Why it matters
#
# A plant makes an intermediate in 4,000-litre batches. Each batch takes half a day,
# uses expensive catalyst, and ends in a laboratory assay. Yield today is about 78 %,
# and every extra point is worth real money. But the customer also limits an impurity,
# and the process engineers know that the conditions that raise yield (more heat, more
# time) tend to raise impurity too. So the goal is a *compromise*, not just a maximum.
#
# Five factors could matter, and testing every combination at several levels would
# need hundreds of batches. The standard answer is to **experiment in stages**, so
# that each stage is small and uses what the previous one taught:
#
# 1. **Screen** with a fractional factorial and center points (19 batches).
# 2. **Model**: for the few that do, run a design that can describe curvature and fit
#    a response surface (about 19 batches).
# 3. **Optimize and confirm**: find the best compromise and check it with new batches.
#
# That is 38 batches before confirmation, and each decision is
# supported by data.
#
# ## Data
#
# These numbers are **simulated**, so the notebook runs anywhere and you can check that
# the analysis recovers what is really in the process. The function `lab` below plays
# the plant: it has a true yield and impurity surface plus measurement noise. In a real
# project you would replace `lab(...)` by the assay results, in a table with the same
# column names.

# %%
%matplotlib inline
%config InlineBackend.figure_format = "png"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import doe4all as doe
from doe4all import plots
from doe4all.analysis import rsm_formula

plt.rcParams.update(
    {"figure.figsize": (7, 4), "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3}
)
pd.set_option("display.precision", 3)
rng = np.random.default_rng(2024)

# %% [markdown]
# ## The factors and the simulated plant
#
# Every factor has a low and a high level in natural units. The design works in
# **coded units** (-1 = low, +1 = high, 0 = the middle), which puts all factors on the
# same scale and keeps the arithmetic well conditioned. `doe.decode` converts back to
# natural units when you need a run sheet for the operators.

# %%
ranges = {
    "temp": (60, 90),  # deg C
    "time": (30, 90),  # minutes
    "catalyst": (0.5, 1.5),  # % w/w
    "stirring": (200, 600),  # rpm
    "ph": (5.0, 7.0),
}
factors = list(ranges)


def lab(coded, noise=0.8):
    """Stand-in for the plant. Takes coded settings, returns (yield %, impurity %)."""
    t, m, c, s, p = (np.asarray(coded[k], float) for k in factors)
    yield_ = (
        78 + 5 * t + 2 * m + 3.5 * c + 0.6 * s + 0.2 * p
        + 1.5 * t * m - 4 * t**2 - 1.5 * m**2 - 3 * c**2
    )
    impurity = 2.0 + 0.6 * t + 0.5 * m + 0.3 * t * m + 0.05 * s
    n = len(t)
    return yield_ + rng.normal(0, noise, n), impurity + rng.normal(0, 0.08, n)


pd.DataFrame(ranges, index=["low (-1)", "high (+1)"]).T

# %% [markdown]
# ## Experiment
#
# ## Stage 1: Screening with a half fraction
#
# A full 2⁵ factorial has 32 runs. A **half fraction** (2⁵⁻¹) has 16 and loses very
# little here, because of the *resolution*: the generator `e = abcd` makes this a
# **resolution V** design, in which main effects are confounded only with
# four-factor interactions and two-factor interactions only with three-factor ones.
# Those high-order interactions are almost always negligible, so every main effect and
# two-factor interaction can be estimated cleanly.
#
# We add 3 **center points** (all factors at the middle level). They cost little and
# give two things: an estimate of pure noise, and a test of whether the response is
# curved, which a two-level design alone can never see.

# %%
generators = "a b c d e=abcd"
print("Resolution:", doe.resolution(generators))

screen = doe.fractional_factorial(generators)
screen.columns = factors  # a..e -> temp..ph
screen = doe.add_center_points(screen, 3)
runs = doe.randomize(screen, seed=11)  # random run order protects against drift

print(f"{len(runs)} batches: 16 corner points + 3 center points")
doe.decode(runs, ranges).head(8)

# %% [markdown]
# The table above is the **run sheet** the operators would receive, in natural units
# and in random order. Randomization matters: if you ran all the high-temperature
# batches first and the catalyst lot changed halfway, that change would be mistaken
# for a temperature effect.
#
# Now we "run" the batches. In real life this is where the plant does the work and
# the assays come back.

# %%
runs["yield_pct"], runs["impurity"] = lab(runs)
runs[["run", *factors, "yield_pct", "impurity"]].head(8)

# %% [markdown]
# ### Which effects are real?
#
# An **effect** is the average change in yield when a factor goes from low to high. We
# estimate all 5 main effects and 10 two-factor interactions from the 16 corner
# points. With no replicates there is no ordinary error term, so we use **Lenth's
# method**: it estimates the noise from the effects themselves, assuming most of them
# are zero, and draws a *margin of error*. Effects beyond it are "active".

# %%
corners = runs[(runs[factors].abs() == 1).all(axis=1)]
effects = doe.factorial_effects(corners[factors], corners["yield_pct"])
lenth = doe.lenth(effects["effect"])

print(lenth.summary())
effects.head(8)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plots.pareto_plot(effects["effect"], margin=lenth.margin_of_error, ax=axes[0])
plots.half_normal_plot(effects["effect"], ax=axes[1])
axes[0].set_title("Pareto chart of effects on yield")
axes[1].set_title("Half-normal plot of effects")
fig.tight_layout()

# %% [markdown]
# **How to read these plots**
#
# - **Pareto chart (left).** Bars are the size of each effect, largest first. The red
#   dashed line is Lenth's margin of error: bars above it are active. Here temperature,
#   catalyst, time, the temperature-by-time interaction and stirring cross the line.
# - **Half-normal plot (right).** If *no* effect were real, all points would fall along
#   a straight line through the origin. Points that peel off to the upper right are the
#   real effects; the cluster near the origin is noise.
#
# What we conclude: temperature, catalyst and time dominate, and temperature and time
# interact (a longer time helps more at high temperature). Stirring has a small but real
# positive effect, so run it at the high level. pH cannot be told apart from noise, so
# fix it at a convenient value.
#
# ### Is a straight-line model enough?
#
# For a linear response on this balanced design, the expected yield at the center
# equals the average at the corners. The repeated center batches give us an estimate
# of noise against which to judge the difference.

# %%
center = runs[(runs[factors] == 0).all(axis=1)]
gap = center["yield_pct"].mean() - corners["yield_pct"].mean()
print(f"Center minus corner mean yield = {gap:+.2f} percentage points")
doe.curvature_test(runs, "yield_pct", factors)

# %% [markdown]
# Mean yield at the center exceeds the corner average by about 9 percentage points
# (p ≈ 0.004). This gives evidence of overall curvature. The comparison cannot tell
# which factor bends the response or whether the maximum lies inside the region.
# Extra levels along each axis will let us estimate the separate quadratic terms.
#
# **Decision after stage 1:** carry temperature, time and catalyst into the next stage,
# set stirring high and pH at the middle. We drop from five factors to three.

# %% [markdown]
# ## Stage 2: A response surface on the three active factors
#
# A **central composite design (CCD)** adds *axial points* to a factorial so that
# squared terms can be estimated: 8 corners, 6 axial points and 5 center points, 19
# batches for 3 factors. The axial distance (about 1.68, called "rotatable") makes the
# prediction accuracy depend only on the distance from the center, not the direction.
#
# We have to make sure the design points and the region we trust line up: results are
# only reliable *inside* the region you ran.

# %%
active = ["temp", "time", "catalyst"]
ccd = doe.central_composite(3, center=5)
ccd.columns = active
ccd = doe.randomize(ccd, seed=12)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (x, y) in zip(axes, [("temp", "time"), ("temp", "catalyst"), ("time", "catalyst")]):
    ax.scatter(ccd[x], ccd[y], s=40, edgecolor="k", alpha=0.7)
    ax.set_xlabel(f"{x} (coded)")
    ax.set_ylabel(f"{y} (coded)")
    ax.set_aspect("equal")
fig.suptitle("Central composite design: projections of the 19 batches")
fig.tight_layout()

# %% [markdown]
# Each panel is a projection of the 3D design. The corners form a square, the axial
# points stick out on the axes, and the dark clump in the middle is the 5 center
# points, repeated on purpose so we can estimate noise and test model fit.
#
# Now run them. Stirring is held at its high level and pH at the middle.

# %%
ccd["yield_pct"], ccd["impurity"] = lab(ccd.assign(stirring=1.0, ph=0.0))
ccd.head()

# %%
surface = doe.rsm_fit(ccd, "yield_pct", active)
print(surface.summary())

# %% [markdown]
# **Reading the summary**
#
# - The **second-order model** has linear terms, squares and interactions. The squared
#   terms are all negative and significant: yield rises and then falls, a hill.
# - **Stationary point: maximum.** All the eigenvalues of the quadratic form are
#   negative, so the stationary point is a true peak, not a saddle. The model predicts
#   roughly 83 % there.
# - The `temp:time` interaction is significant, matching the screening stage.
# - The `catalyst` interactions are small: catalyst acts mostly on its own.
#
# A good-looking table is not proof the model is adequate. Two checks:

# %%
print("Lack of fit:")
display(doe.lack_of_fit(surface.fit))
fig = plots.residual_plots(surface.fit)
fig.suptitle("Residual diagnostics of the yield model")
fig.tight_layout()

# %% [markdown]
# - **Lack of fit.** The test compares the model's error with the *pure error* from the
#   repeated center points. A large p-value (here about 0.77) says the quadratic model
#   fits as well as the replicates allow: there is no evidence of missing structure.
# - **Residuals.** Left: no pattern against the fitted values (no funnel or curve).
#   Right: points close to the line, so errors look roughly normal.
#
# ### Seeing the surface
#
# Contour plots are the engineer's map of the process. Below, yield and impurity as a
# function of temperature and time, with catalyst at its midpoint, and the experimental
# points on top.

# %%
fit_yield = doe.fit(ccd, "yield_pct", rsm_formula(active))
fit_impurity = doe.fit(ccd, "impurity", "temp + time + temp:time")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
plots.contour_plot(fit_yield, "temp", "time", fixed={"catalyst": 0.0}, ax=axes[0])
plots.contour_plot(fit_impurity, "temp", "time", fixed={"catalyst": 0.0}, ax=axes[1])
axes[0].set_title("Yield (%)")
axes[1].set_title("Impurity (%)")
for ax in axes:
    ax.scatter(ccd["temp"], ccd["time"], c="white", edgecolor="k", s=25, zorder=3)
fig.tight_layout()

# %% [markdown]
# The two maps pull in opposite directions. Yield peaks in the upper right of the
# map, but impurity climbs steadily toward high temperature and long time. The "best"
# yield sits where impurity is already uncomfortably high.
#
# ## Stage 3: Optimize both responses at once
#
# We need a single score. A **desirability function** turns each response into a number
# between 0 (unacceptable) and 1 (ideal): yield should be as high as possible between
# 75 % and 90 %, impurity as low as possible between 2 % and 4 %. The overall
# desirability is the *geometric mean*, so a really bad value in one response cannot be
# hidden by a good one in the other.

# %%
targets = {
    "yield_pct": doe.Target("max", low=75, high=90),
    "impurity": doe.Target("min", low=2.0, high=4.0),
}
region = {name: (-1.68, 1.68) for name in active}  # stay inside the design region

best = doe.desirability({"yield_pct": fit_yield, "impurity": fit_impurity}, targets, region)
print(best.T.round(3).to_string())

natural = doe.decode(best[active], {k: ranges[k] for k in active})
print("\nRecommended settings in natural units:")
natural.round(2)

# %%
opt = best.iloc[0]
fig, ax = plt.subplots(figsize=(7, 4.8))
plots.contour_plot(fit_yield, "temp", "time", fixed={"catalyst": float(opt["catalyst"])}, ax=ax)
ax.scatter(ccd["temp"], ccd["time"], c="white", edgecolor="k", s=25, zorder=3, label="design")
ax.scatter([opt["temp"]], [opt["time"]], marker="*", s=300, c="red", edgecolor="k", zorder=4,
           label="best compromise")
ax.set_title(f"Yield contours at catalyst = {opt['catalyst']:.2f} (coded)")
ax.legend(loc="lower left")
fig.tight_layout()

# %% [markdown]
# The star marks the compromise: it is *not* the yield peak. It gives up about two
# points of yield for a much lower impurity, and it lies safely inside the region we
# tested. That is a decision the process owner can now make with the trade-off in front
# of them, instead of by feel.
#
# ## Confirm before you change the process
#
# A model prediction is a claim until a new batch supports it. Use a **prediction
# interval** (for individual batches), which is wider than the confidence interval of
# the mean, because a single batch has its own noise on top of the model's uncertainty.

# %%
optimum = best[active]
interval = doe.predict_interval(fit_yield, optimum, level=0.95, kind="prediction")

confirm = pd.concat([optimum] * 3, ignore_index=True).assign(stirring=1.0, ph=0.0)
observed, _ = lab(confirm)

fig, ax = plt.subplots(figsize=(5.5, 3.8))
pred = float(interval["fit"][0])
ax.errorbar([0], [pred], yerr=[[pred - float(interval["lower"][0])],
                               [float(interval["upper"][0]) - pred]],
            fmt="o", capsize=8, label="prediction and 95% interval")
ax.scatter(np.ones(3), observed, c="C3", s=60, label="confirmation batches")
ax.set_xticks([0, 1], ["model", "new batches"])
ax.set_ylabel("Yield (%)")
ax.legend()
fig.tight_layout()

print(interval.round(2).to_string())
print("Observed:", observed.round(1))

# %% [markdown]
# The three confirmation batches land inside the interval, around the predicted value.
# That is the signal to adopt the new settings.
#
# If they had fallen outside, the model would be missing something: look at the
# residuals, add batches near the optimum (case 10, *Experimenting in stages*, shows how)
# and refit.
#
# ## Pitfalls to avoid
#
# - **Skipping the center points.** Without them you cannot detect curvature, and a
#   linear model will send you in a straight line to a corner that is not the best place.
# - **Optimizing one response at a time.** The maximum-yield point here has an
#   impurity level that fails the specification.
# - **Trusting the model outside the region tested.** The stationary point or the
#   predicted optimum should lie inside the design region; if it does not, move the
#   design there first.
# - **Not randomizing.** Time-related drift (catalyst lots, ambient temperature) will
#   masquerade as factor effects.
#
# ## Answer
#
# - Screening (16 corners and 3 center batches) highlighted temperature, time,
#   catalyst and the temperature-by-time interaction. We set stirring high and
#   held pH at the midpoint because its effect was unclear.
# - A response surface (19 batches) showed a clear maximum for yield and a steadily
#   rising impurity.
# - The best compromise (about 80 °C, 65 minutes, 1.24 % catalyst, in natural units)
#   predicts roughly 81 % yield with impurity near 2.4 %, and three confirmation batches
#   agree.
#
# ## What to do next
#
# 1. Make impurity matter more: change `Target("min", low=2.0, high=4.0)` to
#    `high=3.0` and see how the recommended settings move.
# 2. Increase the measurement noise in `lab(noise=...)`. When does the Lenth margin stop
#    flagging stirring?
# 3. Replace the 5 center points by 2. What happens to the lack-of-fit test?
