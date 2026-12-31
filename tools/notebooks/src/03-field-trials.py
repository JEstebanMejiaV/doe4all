# %% [markdown]
# # Case 3: Field trials with blocks and split plots
#
# | | |
# | --- | --- |
# | **Industry** | Agriculture, plant breeding and agronomy |
# | **Question** | Which wheat variety yields most? Do irrigation and fertilizer work together? |
# | **Methods** | Power analysis, randomized complete block design, Latin square, split-plot design, ANOVA with blocks, mixed model |
# | **Library functions** | `sample_size_anova`, `randomized_block`, `latin_square`, `split_plot`, `anova`, `effect_sizes`, `fit`, `conf_int`, `adjust_pvalues`, `mixed_model` |
#
# ## Question
#
# Which wheat variety yields most, and do irrigation and fertilizer work together?
#
# ## Why it matters
#
# Field experiments have a problem that laboratory ones do not: **the ground is not
# uniform**. Soil fertility, drainage and sun exposure change from one end of the field
# to the other. If one variety happens to be planted on the best corner, it will look
# better than it is. The remedy is not to hope for uniformity but to **design around
# it**:
#
# - **Blocking** groups similar plots together and compares varieties *within* each
#   block, so the field gradient cancels out of the comparison.
# - **Randomization** inside each block ensures that any remaining difference is not
#   systematically tied to a treatment.
# - Some factors can only be applied to **whole plots** (you cannot irrigate half a
#   square meter), which changes how the analysis must be done: a *split-plot* design.
#
# This notebook walks through four situations a field researcher meets in a single
# season.

# %%
%matplotlib inline
%config InlineBackend.figure_format = "png"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import doe4all as doe
from doe4all import plots

plt.rcParams.update(
    {"figure.figsize": (7, 4), "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3}
)
pd.set_option("display.precision", 3)
rng = np.random.default_rng(3)

# %% [markdown]
# ## Data
#
# The measurements in this case are simulated so the known answer can be checked.
#
# ## Experiment
#
# ## 1. How many plots do I need?
#
# Before sowing anything, decide how big the trial must be. Suppose the four varieties
# really differ in yield with a standard deviation of about 0.45 t/ha between their
# means, and that plots in the same block differ by about 0.5 t/ha (the experimental
# noise left after blocking). Their ratio is **Cohen's f**, the effect size the power
# calculation uses.

# %%
true_yield = {"Alba": 6.0, "Brio": 6.4, "Cima": 7.1, "Duna": 6.2}  # t/ha
f = np.std(list(true_yield.values())) / 0.5
n = doe.sample_size_anova(effect_size=f, k=4, alpha=0.05, power=0.80)
print(f"effect size f = {f:.2f}  ->  {n} plots per variety for 80% power")

# %% [markdown]
# Six plots per variety is a planning estimate for the **global one-way ANOVA**
# using the assumed within-block noise. Blocking changes the residual degrees of
# freedom. The calculation gives no power guarantee for an individual comparison
# after multiplicity correction. If the differences were half as large, the
# one-way calculation would call for about four times
# as many plots: the number grows with the square of the ratio of noise to effect.
# That is the cost of a noisy field, and the reason to block.

# %%
sizes = np.linspace(0.3, 1.2, 25)
needed = [doe.sample_size_anova(effect_size=e, k=4, power=0.8) for e in sizes]
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(sizes, needed, "o-", ms=4)
ax.axvline(f, color="red", ls="--", label=f"this trial (f = {f:.2f})")
ax.set_xlabel("Effect size f (spread of variety means / plot noise)")
ax.set_ylabel("Plots per variety")
ax.set_yscale("log")
ax.legend()
ax.set_title("Plots needed for 80% power, four varieties")
fig.tight_layout()

# %% [markdown]
# ## 2. Randomized complete block design
#
# Six blocks (six areas of the field with similar soil), each containing one plot of
# each variety in random order. `doe.randomized_block` produces the layout; each block
# gets its own random order.

# %%
layout = doe.randomized_block(list(true_yield), n_blocks=6, seed=3)
layout["position"] = layout.groupby("block").cumcount() + 1
plan = layout.pivot(index="block", columns="position", values="treatment")
plan.columns = [f"plot {c}" for c in plan.columns]
plan

# %%
fig, ax = plt.subplots(figsize=(7, 4))
codes = {v: i for i, v in enumerate(true_yield)}
grid = layout.pivot(index="block", columns="position", values="treatment")
ax.imshow(grid.replace(codes).to_numpy(dtype=float), cmap="Pastel1", aspect="auto")
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        ax.text(j, i, grid.iloc[i, j], ha="center", va="center", fontweight="bold")
ax.set_xticks(range(4), [f"plot {c}" for c in grid.columns])
ax.set_yticks(range(6), [f"block {b}" for b in grid.index])
ax.grid(False)
ax.set_title("Field layout: each variety appears once in every block")
fig.tight_layout()

# %% [markdown]
# Each row is a block with its own random order of the four varieties. Now the harvest.
# The simulated field has a large block effect (some blocks are simply better soil),
# which is exactly what the design is built to remove.

# %%
block_effect = rng.normal(0, 0.8, 6)  # fertility differences between blocks
layout["variety"] = layout["treatment"]
layout["yield_t_ha"] = (
    layout["variety"].map(true_yield)
    + block_effect[layout["block"] - 1]
    + rng.normal(0, 0.5, len(layout))
)
layout.head(8)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
order = list(true_yield)
axes[0].boxplot([layout.loc[layout["variety"] == v, "yield_t_ha"] for v in order], tick_labels=order)
axes[0].set_title("Yield by variety, blocks ignored")
axes[0].set_ylabel("Yield (t/ha)")
plots.interaction_plot(layout, "yield_t_ha", "variety", "block", ax=axes[1])
axes[1].set_title("The same data, one line per block")
fig.tight_layout()

# %% [markdown]
# **Left:** ignoring blocks, the boxes overlap heavily: the field-to-field spread buries
# the varieties. **Right:** each line is one block. The lines are roughly *parallel*,
# shifted up and down by block (block 2 is poor soil, block 1 is rich), and in five of
# the six blocks Cima (third from left) is the highest variety; only in block 1 does
# Alba top it. Blocking lets the analysis see this parallel structure.
#
# ### The analysis
#
# Include `block` in the ANOVA. The block term removes its share of the variation before
# the varieties are tested.

# %%
table = doe.anova(layout, "yield_t_ha", ["variety"], block="block")
print(doe.summary(table))
doe.effect_sizes(table)

# %% [markdown]
# - The **block** row is huge (F around 16): the blocks really differ. Without blocking,
#   all that variation would have gone into the error.
# - The **variety** effect is significant (p about 0.04).
# - `eta_sq` is the share of the total variation each term explains. Blocks explain about
#   76 %, varieties about 10 %.
#
# Compare with the analysis that ignores the blocks:

# %%
print(doe.anova(layout, "yield_t_ha", ["variety"]).loc["variety", ["F", "p_value"]].round(3))

# %% [markdown]
# Without the block term the variety test is nowhere near significant (p about 0.55). The
# same data, the same varieties, a different conclusion: blocking is what made the
# trial able to detect the difference.
#
# ### Which varieties differ?
#
# A significant ANOVA only says "somewhere". To compare varieties while keeping the block
# adjustment, fit the model and read the contrasts against a reference variety (the
# first alphabetically, Alba). Because we compare three varieties with the reference, we
# correct the p-values with Holm's method.

# %%
layout["block"] = layout["block"].astype(str)  # treat as a category, not a number
model = doe.fit(layout, "yield_t_ha", "variety + block")

mask = model.coefficients.index.str.startswith("variety")
contrasts = model.coefficients.loc[mask, ["estimate", "std_error", "p_value"]].copy()
contrasts["p_holm"] = doe.adjust_pvalues(contrasts["p_value"], "holm")
ci = doe.conf_int(model).loc[contrasts.index]
contrasts = contrasts.join(ci)
contrasts

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.2))
y = np.arange(len(contrasts))
ax.errorbar(contrasts["estimate"], y,
            xerr=[contrasts["estimate"] - contrasts["lower"], contrasts["upper"] - contrasts["estimate"]],
            fmt="o", capsize=5)
ax.axvline(0, color="red", ls="--")
ax.set_yticks(y, [i.replace("variety[", "").replace("]", "") for i in contrasts.index])
ax.set_xlabel("Yield difference from Alba (t/ha), individual 95% CI")
ax.set_title("Variety contrasts adjusted for blocks")
fig.tight_layout()

# %% [markdown]
# Cima averaged 0.94 t/ha more than Alba. The **individual** 95% interval
# (0.18 to 1.70 t/ha) excludes zero, consistent with the raw p-value of 0.018.
# Holm adjusts for all three comparisons with Alba. The smallest adjusted p-value
# is about 0.055, so none meets the family threshold of 0.05. The global ANOVA
# tests a different hypothesis and can still detect variation among varieties.
# More blocks could improve precision. A seventh block cannot guarantee a decision.
#
# Check the model's assumptions before trusting the numbers:

# %%
fig = plots.residual_plots(model)
fig.suptitle("Residuals of the blocked model")
fig.tight_layout()

# %% [markdown]
# No funnel in the residual-versus-fitted plot and points near the line in the normal
# plot: no sign of trouble.
#
# ## 3. Two blocking directions: the Latin square
#
# Suppose fertility changes along the *rows* of the field and moisture along the
# *columns*. A **Latin square** blocks both directions at once: each variety appears
# exactly once in every row and every column. A 4×4 square uses only 16 plots.

# %%
square = doe.latin_square(list(true_yield), seed=5)
row_effect, col_effect = rng.normal(0, 0.6, 4), rng.normal(0, 0.4, 4)
square["yield_t_ha"] = (
    square["treatment"].map(true_yield)
    + row_effect[square["row"] - 1] + col_effect[square["col"] - 1]
    + rng.normal(0, 0.3, len(square))
)

fig, ax = plt.subplots(figsize=(4.8, 4.2))
sq = square.pivot(index="row", columns="col", values="treatment")
ax.imshow(sq.replace(codes).to_numpy(dtype=float), cmap="Pastel1")
for i in range(4):
    for j in range(4):
        y_val = square[(square["row"] == i + 1) & (square["col"] == j + 1)]["yield_t_ha"].iloc[0]
        ax.text(j, i, f"{sq.iloc[i, j]}\n{y_val:.1f}", ha="center", va="center")
ax.set_xticks(range(4), [f"col {c}" for c in sq.columns])
ax.set_yticks(range(4), [f"row {r}" for r in sq.index])
ax.grid(False)
ax.set_title("Latin square: variety and yield (t/ha)")
fig.tight_layout()

# %%
doe.anova(square, "yield_t_ha", ["row", "col", "treatment"], max_order=1)

# %% [markdown]
# The ANOVA has three sources: rows, columns and varieties. Both blocking directions
# explain a lot, which is why the residual is so small (six degrees of freedom), and the
# varieties stand out with a very small p-value. With only 16 plots the Latin square
# achieved more than the blocked design did with 24, *because* two sources of variation
# were removed. The price is the assumption that rows, columns and varieties do not
# interact.
#
# ## 4. Split plot: irrigation (hard to change) × fertilizer (easy)
#
# Now the researchers want to study irrigation (rainfed, drip, sprinkler) together with
# fertilizer (standard or enriched). Irrigation equipment covers a *whole plot*, so the
# three irrigation systems are randomized over whole plots, and each whole plot is then
# split into two subplots, one per fertilizer. The two kinds of factor therefore have
# **different error terms**:
#
# - Irrigation is compared *between* whole plots, whose variation is large.
# - Fertilizer and the interaction are compared *within* whole plots, with less noise.

# %%
design = doe.split_plot(
    whole={"irrigation": ["rainfed", "drip", "sprinkler"]},
    sub={"fertilizer": ["standard", "enriched"]},
    replicates=4,
    seed=8,
)
print(f"{design['whole_plot'].nunique()} whole plots, {len(design)} subplots")
design.head(6)

# %%
irrigation_effect = {"rainfed": 0.0, "drip": 1.2, "sprinkler": 0.8}
whole_plot_error = rng.normal(0, 0.7, design["whole_plot"].nunique())
design["yield_t_ha"] = (
    5.5
    + design["irrigation"].map(irrigation_effect)
    + design["fertilizer"].map({"standard": 0.0, "enriched": 0.6})
    + 0.3 * (design["irrigation"] == "drip") * (design["fertilizer"] == "enriched")
    + whole_plot_error[design["whole_plot"] - 1]
    + rng.normal(0, 0.3, len(design))
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plots.interaction_plot(design, "yield_t_ha", "irrigation", "fertilizer", ax=axes[0])
axes[0].set_title("Irrigation × fertilizer (cell means)")
wp = design.groupby(["whole_plot", "irrigation"], as_index=False)["yield_t_ha"].mean()
for k, name in enumerate(["rainfed", "drip", "sprinkler"]):
    vals = wp.loc[wp["irrigation"] == name, "yield_t_ha"]
    axes[1].scatter(np.full(len(vals), k), vals, s=50, edgecolor="k")
axes[1].set_xticks(range(3), ["rainfed", "drip", "sprinkler"])
axes[1].set_ylabel("Mean yield of each whole plot (t/ha)")
axes[1].set_title("Whole plots vary a lot within each irrigation")
fig.tight_layout()

# %% [markdown]
# **Left:** irrigation matters (drip and sprinkler above rainfed) and enriched fertilizer
# adds yield everywhere; the lines are close to parallel, so the interaction is small.
# **Right:** each dot is one whole plot. Whole plots under the same irrigation scatter by
# about ±1 t/ha: that is the whole-plot error. Irrigation must beat *that* noise, not the
# much smaller subplot noise.
#
# The classical split-plot ANOVA uses a separate error term for each level:

# %%
doe.anova(design, "yield_t_ha", ["irrigation", "fertilizer"], whole_plot="whole_plot")

# %% [markdown]
# Notice the row `Whole-plot error` (9 degrees of freedom) and that **irrigation is tested
# against it**, which is why its F is about 8 instead of the much larger value you would
# get against the subplot residual. Fertilizer and the interaction are tested against the
# residual.
#
# A mixed model gives the same conclusion and also estimates how much variation comes
# from whole plots. Coefficients are differences from the first level of each factor in
# alphabetical order (drip, enriched), so `rainfed` is negative:

# %%
mixed = doe.mixed_model(design, "yield_t_ha", "irrigation * fertilizer", random=["whole_plot"])
print(mixed.summary())

# %% [markdown]
# The variance components tell the story: whole-plot variance (about 0.63) is several
# times the residual variance (about 0.13), so ignoring whole plots would be a serious
# mistake. A plain ANOVA that did so would test irrigation against the residual, making
# its F statistic about ten times too large and producing "significant" differences that
# the data do not support.
#
# ## Pitfalls to avoid
#
# - **Not blocking when the field is not uniform.** The varieties' differences disappear
#   in the noise (compare the two ANOVAs above).
# - **Analyzing a split plot as a completely randomized design.** The most common error
#   in agricultural statistics. Whenever a factor is applied to a group of units, tell the
#   analysis about the group.
# - **Too few blocks.** With three blocks, the error degrees of freedom are tiny and the
#   test is weak; plan with the power calculation.
# - **Reporting only p-values.** The contrast intervals show how much better a variety is,
#   which is what a farmer cares about.
#
# ## Answer
#
# - The six-block trial found evidence of overall variation among varieties.
#   Blocks accounted for about 76 % of the total variation.
# - Cima had the highest observed yield, about 0.94 t/ha above Alba.
#   The Holm-adjusted comparison is inconclusive at 5 %.
# - Drip irrigation and enriched fertilizer each increase yield, with no strong
#   interaction; irrigation must be judged against whole-plot error.
#
# ## What to do next
#
# 1. Set the block standard deviation to 0.1 (`rng.normal(0, 0.1, 6)`) and compare the
#    two ANOVAs. When does blocking stop mattering?
# 2. Change `replicates=4` in `split_plot` to 2. What happens to the degrees of freedom of
#    the whole-plot error?
# 3. Use `doe.sample_size_anova` with `power=0.9` and see how many more plots you need.
