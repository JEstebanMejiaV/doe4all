# %% [markdown]
# # Case 10: Experimenting in stages
#
# | | |
# | --- | --- |
# | **Industry** | Semiconductor manufacturing, any process with many settings and expensive runs |
# | **Question** | Which of seven tool settings drive the etch rate, and where is the best operating point? |
# | **Methods** | Resolution III screening, fold-over, stepwise model search, response surface from an existing design, optimal augmentation |
# | **Library functions** | `fractional_factorial`, `alias_structure`, `foldover`, `select_model`, `add_axial_points`, `augment_d_optimal`, `design_criteria`, `fds_curve`, `rsm_fit` |
#
# ## Question
#
# Which tool settings drive the etch rate, and where is the best operating point?
#
# ## Why it matters
#
# A plasma etching tool has **seven settings** that could affect the etch rate (nm/min).
# Each run costs a wafer and an hour. A full factorial would need 128 runs and a response
# surface in seven variables far more, so committing to one big design is wasteful, and a
# small one risks leaving you with an ambiguous answer.
#
# The efficient strategy is to work in **stages**, choosing each stage from what the last
# one showed:
#
# 1. **Screen** with a very small design (8 runs) to find the likely important factors.
# 2. If the result is ambiguous, **fold over**: add the mirror-image runs that resolve it.
# 3. Once the important factors are known, **augment** the existing runs to fit a response
#    surface, reusing everything already done.
#
# Nothing is wasted: every run of every stage enters the later analyses.
#
# ### Why do screening designs leave ambiguity?
#
# A 2⁷⁻⁴ design studies 7 factors in 8 runs. That is possible only because factors are
# **confounded** (aliased): the column that estimates the effect of factor D is identical
# to the column of the interaction A×B. The design cannot tell them apart. This is
# acceptable when interactions are small, but a big interaction masquerades as a main
# effect of the aliased factor. The notebook shows this happening and how a fold-over
# repairs it.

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
rng = np.random.default_rng(77)
factors = ["power", "pressure", "gas_flow", "temp", "time", "bias", "spacing"]

# %% [markdown]
# ## The simulated tool
#
# The function `etch` plays the tool. Its hidden truth: power, pressure and their
# **interaction** matter, there is curvature, gas flow and time are minor, and
# **temperature has no effect at all**. Watch what the screening design says about
# temperature.

# %%
def etch(coded, day=0.0, noise=6.0):
    """Stand-in for the tool: etch rate in nm/min for coded settings."""
    p, pr, g, tm = (np.asarray(coded[k], float) for k in ["power", "pressure", "gas_flow", "time"])
    rate = 400 + 60 * p - 35 * pr + 25 * p * pr + 10 * g + 4 * tm - 25 * p**2 - 8 * pr**2
    return rate + day + rng.normal(0, noise, len(p))


# %% [markdown]
# ## Data
#
# The measurements in this case are simulated so the known answer can be checked.
#
# ## Experiment
#
# ## Stage 1: screen seven factors in eight runs
#
# `a b c d=ab e=ac f=bc g=abc` is the classic 2⁷⁻⁴ design: factors a, b, c form a full
# 2³, and d, e, f, g are *generated* from products of them (for example d = a·b). Its
# **resolution is III**: main effects are confounded with two-factor interactions.

# %%
generators = "a b c d=ab e=ac f=bc g=abc"
print("resolution:", doe.resolution(generators))

stage1 = doe.fractional_factorial(generators)
stage1.columns = factors
stage1["etch"] = etch(stage1)
stage1

# %%
effects = doe.factorial_effects(stage1[factors], stage1["etch"], max_order=1)
lenth = doe.lenth(effects["effect"])
print(lenth.summary())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plots.pareto_plot(effects["effect"], margin=lenth.margin_of_error, ax=axes[0])
axes[0].set_title("Stage 1: estimated effects")
plots.half_normal_plot(effects["effect"], ax=axes[1])
axes[1].set_title("Stage 1: half-normal plot")
fig.tight_layout()

# %% [markdown]
# Power is clearly active and pressure (-68) is nearly as large. Lenth's method is
# conservative with only seven effects, so it flags power alone. But **temperature
# (+49) is also too large to ignore**. Is temperature a real factor? Check how it is
# confounded:

# %%
aliases = doe.alias_structure(generators, max_order=1)
print("temp (d) is confounded with:", aliases["d"][:3], "...")
same = bool((stage1["temp"] == stage1["power"] * stage1["pressure"]).all())
print("the temp column equals power x pressure:", same)

# %% [markdown]
# The column for temperature is *exactly* the product of the columns for power and
# pressure: `d = ab`. So the apparent "temperature effect" of about +49 could just as
# well be the **power × pressure interaction**. With eight runs there is no way to
# separate them. This is the typical outcome of a resolution III screen, and the reason
# not to stop at stage 1 when an effect is surprising.
#
# ## Stage 2: fold over to separate them
#
# A **fold-over** repeats the same eight runs with every sign reversed. The union (16
# runs) breaks the confounding between main effects and two-factor interactions. The mirror
# runs happen on another day, and tools drift, so we include a `day` term in the analysis.

# %%
both = doe.foldover(stage1[factors])  # 16 runs; 'block' is 1 (original) or 2 (fold-over)
both["day"] = both["block"].map({1: -1.0, 2: 1.0})
both["etch"] = etch(both, day=np.where(both["block"] == 2, 8.0, 0.0))

main = doe.fit(both, "etch", " + ".join(factors) + " + day")
main.coefficients[["estimate", "p_value"]].round(3)

# %%
# Effects as estimated by each stage (effect = 2 x coefficient for coded +-1 factors)
stage2_effects = 2 * main.coefficients.loc[factors, "estimate"]
comparison = pd.DataFrame({"stage 1 (8 runs)": effects["effect"], "stage 2 (16 runs)": stage2_effects})

fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(factors))
ax.bar(x - 0.2, comparison.loc[factors, "stage 1 (8 runs)"], width=0.4, label="stage 1 (8 runs)")
ax.bar(x + 0.2, comparison.loc[factors, "stage 2 (16 runs)"], width=0.4, label="stage 2 after fold-over")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x, factors)
ax.set_ylabel("Estimated effect on etch rate (nm/min)")
ax.set_title("The temperature effect disappears once the confounding is broken")
ax.legend()
fig.tight_layout()

# %% [markdown]
# Compare the bars. Power and pressure keep their large effects, but **temperature falls
# from +49 to about -7** (it is statistically indistinguishable from zero, p about 0.7),
# and the minor factors (bias, spacing, time) stay near zero. The temperature "effect" was
# an illusion created by the confounding with power × pressure.
#
# Let a **forward search** propose a model from the main effects and interactions. It
# respects hierarchy (an interaction is only added after its parents). With only 16 runs,
# information criteria such as AIC and BIC reward almost every extra term (the search
# refuses models with fewer than three residual degrees of freedom, but still over-fits
# noise), so we use partial F tests at the 5 % level, which are steadier on small designs.

# %%
chosen = doe.select_model(
    both, "etch", factors + ["day"], max_order=2, direction="forward", criterion="pvalue"
)
print(chosen.summary())

# %% [markdown]
# The search recovers **power, pressure and their interaction**, plus gas flow, a small
# real effect. Because the interaction is no longer hidden in the `temp` column, you now
# know what to model in the next stage.
#
# ## Stage 3: add the runs a response surface needs
#
# The factors that matter are power and pressure. To model curvature, each needs at least
# three levels. You already own the four corner runs (the points of the 2² factorial), so
# *extend* them instead of starting again. Two options:
#
# - **A. A central composite design:** add 4 axial points and 3 center points.
# - **B. Optimal augmentation:** let the computer pick the best 5 extra runs from a grid of
#   candidates so that the combined design is D-optimal for the quadratic model.

# %%
quad = rsm_formula(["power", "pressure"])
square = doe.full_factorial({"power": [-1.0, 1.0], "pressure": [-1.0, 1.0]})

ccd = doe.add_axial_points(square, center=3)  # option A
grid = doe.full_factorial(
    {"power": np.linspace(-1.4, 1.4, 7), "pressure": np.linspace(-1.4, 1.4, 7)}
)
cheaper = doe.augment_d_optimal(square, grid, quad, n_add=5)  # option B

rows = []
for name, design in {"central composite": ccd, "optimal augmentation": cheaper}.items():
    crit = doe.design_criteria(design, quad, seed=1)
    rows.append({"design": name, "runs": len(design), "D-efficiency": crit["d_efficiency"],
                 "G-efficiency": crit["g_efficiency"]})
pd.DataFrame(rows).set_index("design")

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (name, design) in zip(axes[:2], {"A: central composite (11 runs)": ccd,
                                           "B: optimal augmentation (9 runs)": cheaper}.items()):
    ax.scatter(design["power"], design["pressure"], s=70, edgecolor="k", alpha=0.7)
    ax.scatter(square["power"], square["pressure"], s=140, facecolors="none", edgecolors="red",
               label="runs already done")
    ax.set_xlabel("power (coded)")
    ax.set_ylabel("pressure (coded)")
    ax.set_title(name)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)
curves = {
    "central composite": doe.fds_curve(ccd, quad, seed=1),
    "optimal augmentation": doe.fds_curve(cheaper, quad, seed=1),
}
plots.fds_plot(curves, ax=axes[2])
axes[2].set_title("Prediction variance across the region")
fig.tight_layout()

# %% [markdown]
# **Left and middle:** both designs keep the four red corners and add points around them.
# Option A places a symmetric ring of points plus three at the center; option B pushes its
# five extra runs out to the edges and corners of the region, where D-optimal designs like
# them, and puts none at the center (note it uses two fewer runs).
#
# **Right:** the *fraction of design space* plot shows, for each fraction of the region,
# how large the scaled prediction variance is: a lower curve is better. The two criteria
# **disagree** here, and it is worth understanding why. D-efficiency (table above) favors
# option B (0.81 against 0.62): it estimates the *coefficients* of the model more
# precisely per run. But the FDS curve is lower for option A over most of the region (the
# blue curve is below the orange one up to about 85 % of the space): option A *predicts*
# better in the interior, because it has runs there, while option B is slightly better
# only in the extreme corners.
#
# So which one is better depends on what you need. Here we want to predict and optimize
# inside the region, and a design with replicated center points has **pure-error degrees of
# freedom** that let you *test* whether the model fits. Prefer A for that. Choose B when
# runs are scarce and the coefficients matter most. We take A.
#
# Randomize and run:

# %%
ccd = doe.randomize(ccd, seed=5)
ccd["etch"] = etch(ccd.assign(gas_flow=0.0, time=0.0))
surface = doe.rsm_fit(ccd, "etch", ["power", "pressure"])
print(surface.summary())

# %%
print("Lack of fit:")
display(doe.lack_of_fit(surface.fit))

# %% [markdown]
# The lack-of-fit test (p about 0.3) shows no evidence that the quadratic model misses
# structure, thanks to the replicated center points.
#
# ## Decide the next stage
#
# We ask for the best predicted etch rate within the region we actually tested, and also
# look at what the surface says about its stationary point.

# %%
fit = doe.fit(ccd, "etch", quad)
best = doe.desirability(
    {"etch": fit},
    {"etch": doe.Target("max", low=350, high=520)},
    {"power": (-1.41, 1.41), "pressure": (-1.41, 1.41)},
)
print(best.round(2).to_string())
print("stationary point of the surface:", surface.stationary_point.round(2).to_dict())

# %%
fig, ax = plt.subplots(figsize=(7, 5))
plots.contour_plot(fit, "power", "pressure", ax=ax)
ax.scatter(ccd["power"], ccd["pressure"], c="white", edgecolor="k", s=35, zorder=3, label="runs")
ax.scatter([best["power"][0]], [best["pressure"][0]], marker="*", s=300, c="red", edgecolor="k",
           zorder=4, label="best inside the region")
ax.add_patch(plt.Rectangle((-1.41, -1.41), 2.82, 2.82, fill=False, ec="k", ls="--"))
ax.set_title("Etch rate (nm/min): the best point sits on the edge of what was tested")
ax.legend(loc="lower left")
fig.tight_layout()

# %% [markdown]
# Look at what the surface says. One eigenvalue is almost zero, so the surface is a **rising
# ridge** rather than a hill: the stationary point (power and pressure several coded units
# away) lies far outside the tested region and must not be trusted, and the best setting
# inside the region (low pressure, moderate power) sits on the edge of the dashed square.
# The optimum is **not yet bracketed**. The next stage is to move the design in that
# direction (see `doe.steepest_path`) rather than to trust an extrapolation. Each stage
# used the last one's information, and none of the runs was wasted.
#
# ## Pitfalls to avoid
#
# - **Stopping after an ambiguous screen.** The temperature "effect" would have sent
#   engineers to control a variable that does nothing.
# - **Forgetting the day effect in a fold-over.** Runs done at different times may differ
#   by drift, which is why `day` is in the model.
# - **Trusting a stationary point far outside the region.** Extrapolation is not
#   experimentation.
# - **Letting AIC/BIC choose among many terms with few runs.** They over-fit in small
#   designs; prefer partial F tests or a pre-specified model.
# - **Restarting from scratch at each stage.** Augment instead.
#
# ## Answer
#
# - Seven factors were screened in 8 runs; an apparent temperature effect turned out to be
#   the power × pressure interaction (fold-over, 8 more runs).
# - Power, pressure and their interaction drive the etch rate; gas flow is minor; bias,
#   spacing, time and temperature are negligible.
# - A response surface from the four corner runs plus 7 new ones shows a rising ridge: the
#   best point inside the tested region is at low pressure and moderate power, on the
#   edge. The next experiment should extend the region in that direction.
# - In total: 8 + 8 + 7 = 23 runs, against 128 for a single full factorial.
#
# ## What to do next
#
# 1. Replace `criterion="pvalue"` by `"bic"` in `select_model` and count the terms chosen.
# 2. Make temperature a real factor (add `+ 20 * t` to the rate) and see how the stage 1
#    and stage 2 comparison changes.
# 3. Use `doe.steepest_path(fit_first_order, steps=5)` on a first-order fit to propose the
#    next experimental region.
