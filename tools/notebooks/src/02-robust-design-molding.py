# %% [markdown]
# # Case 2: Making a molded part insensitive to the shop floor
#
# | | |
# | --- | --- |
# | **Industry** | Plastics, injection molding |
# | **Question** | Which machine settings make the part size stay on target even when humidity and the resin lot change? |
# | **Methods** | Taguchi L9 inner array, crossed noise array, signal-to-noise ratios, two-step optimization, confirmation run |
# | **Library functions** | `taguchi`, `full_factorial`, `crossed_array`, `signal_to_noise`, `taguchi_analysis` |
#
# ## Question
#
# Which machine settings keep the part size on target when humidity and the resin lot change?
#
# ## Why it matters
#
# An injection-molded housing must measure **25.00 mm**. On average the process hits
# the target, yet parts scatter: after a humid day or when a new resin lot arrives, a
# share of parts drifts out of tolerance. Humidity and resin lot cannot be controlled
# on the shop floor, so you cannot remove the noise.
#
# The question changes from *"which settings give the best average?"* to *"which
# settings make the part least sensitive to things I cannot control?"* This is
# **robust parameter design**, due to Genichi Taguchi, and it works by deliberately
# *provoking* the noise during the experiment.
#
# ### The vocabulary
#
# - **Control factors** (the *inner array*): machine settings you choose. Here, four
#   settings at three levels each, run in a Taguchi **L9** array: 9 runs instead of the
#   81 of the full grid.
# - **Noise factors** (the *outer array*): things that vary in production but that you
#   can *set* during the test: humidity and resin lot, a 2² design.
# - **Crossed array**: every control setting is tested under every noise condition, so
#   9 × 4 = 36 measurements.
# - **Signal-to-noise ratio (S/N)**: one number per control setting that rewards being
#   on target *and* consistent. For a "hit the target" characteristic it is
#   `10·log10(mean² / variance)`; more is better.
#
# The strategy has two steps: (1) pick the levels of the *robustness* factors that
# maximize S/N, then (2) use an *adjustment* factor, one that moves the average but not
# the spread, to put the mean exactly on target.

# %%
%matplotlib inline
%config InlineBackend.figure_format = "png"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import doe4all as doe

plt.rcParams.update(
    {"figure.figsize": (7, 4), "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3}
)
pd.set_option("display.precision", 3)
rng = np.random.default_rng(7)

# %% [markdown]
# ## Data
#
# The measurements in this case are simulated so the known answer can be checked.
#
# ## Experiment
#
# ## Planning the experiment
#
# `doe.taguchi("L9")` returns the standard orthogonal array with levels 1, 2, 3. Each
# column is balanced: every level appears three times, and every pair of columns shows
# all nine level combinations once. That is what lets us separate the effect of each
# factor from only 9 runs.

# %%
inner = doe.taguchi("L9")
inner.columns = ["melt_temp", "inj_pressure", "cooling_time", "hold_pressure"]
outer = doe.full_factorial({"humidity": [-1, 1], "resin_lot": [-1, 1]})

print("Inner array (control factors, levels 1-3):")
display(inner)
print("Outer array (noise factors, coded -1/+1):")
display(outer)

# %%
layout = doe.crossed_array(inner, outer)
print(f"{len(layout)} measurements = {len(inner)} control settings x {len(outer)} noise conditions")
layout.head(8)

# %% [markdown]
# ## Running the experiment
#
# `part_size` plays the molding machine. Its hidden truth: the melt temperature moves
# the *average* size, while injection pressure and cooling time decide how strongly
# humidity and the resin lot get through to the part. You would measure the 36 parts
# in the lab instead.

# %%
def part_size(row):
    """Stand-in for the press. Returns the measured dimension in mm."""
    c = {k: row[k] - 2 for k in inner.columns}  # levels -1, 0, +1
    mean = 25.0 + 0.05 * c["melt_temp"] + 0.03 * c["cooling_time"] - 0.02 * c["hold_pressure"]
    sensitivity = 0.10 - 0.035 * c["inj_pressure"] - 0.02 * c["cooling_time"]
    noise_effect = sensitivity * (0.8 * row["humidity"] + 0.6 * row["resin_lot"])
    return mean + noise_effect + rng.normal(0, 0.01)


layout["dimension"] = layout.apply(part_size, axis=1)

# One row per control setting, one column per noise condition
responses = layout.pivot(index="inner_run", columns="outer_run", values="dimension").to_numpy()
pd.DataFrame(responses, index=range(1, 10), columns=[f"noise {i}" for i in range(1, 5)]).round(3)

# %% [markdown]
# Each row is one control setting measured under the four noise conditions. Some rows
# are tight (the part barely changed), others spread over more than 0.4 mm. Plot it:

# %%
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, row in enumerate(responses, start=1):
    ax.vlines(i, row.min(), row.max(), color="0.6", lw=3, zorder=1)
    ax.scatter(np.full(4, i), row, c=range(4), cmap="viridis", s=45, zorder=2, edgecolor="k")
ax.axhline(25.0, color="red", ls="--", label="target 25.00 mm")
ax.set_xticks(range(1, 10))
ax.set_xlabel("Control setting (L9 run)")
ax.set_ylabel("Part size (mm)")
ax.set_title("Each vertical bar is the spread of one setting under the 4 noise conditions")
ax.legend()
fig.tight_layout()

# %% [markdown]
# A short bar means the setting is robust. Runs 3 and 9 are tight and close to the
# target; runs 1 and 4 are wide. This is the pattern that the S/N ratio summarizes.
#
# ## Analysis
#
# `taguchi_analysis` computes the S/N ratio and the mean of every row, then averages them
# by factor level. "Nominal" S/N is the right kind because the target is a specific value
# (not "as large as possible" or "as small as possible").

# %%
result = doe.taguchi_analysis(inner, responses, kind="nominal")
print(result.summary())

# %%
per_run = pd.concat(
    [inner, result.sn.rename("S/N (dB)"), result.mean.rename("mean (mm)")], axis=1
)
per_run.index = range(1, 10)
per_run.round(3)

# %% [markdown]
# **Reading the importance table**
#
# - `delta_sn` is the range of the average S/N across the levels of the factor: the
#   bigger it is, the more that factor controls robustness.
# - `pct_contribution` is the share of the S/N variation explained. Injection pressure
#   (about 68 %) and cooling time (about 29 %) explain nearly all of it. The remaining
#   two factors are irrelevant for robustness, so you can set them by cost or
#   convenience.
# - `best_levels` picks the level of each factor with the highest average S/N.
#
# The following plots show the same thing, factor by factor. Top row: S/N (higher is
# better). Bottom row: the average part size.

# %%
levels = result.level_means
sn = levels.pivot(index="level", columns="factor", values="mean_sn")[list(inner.columns)]
avg = levels.pivot(index="level", columns="factor", values="mean_response")[list(inner.columns)]

fig, axes = plt.subplots(2, 4, figsize=(13, 5.5), sharey="row")
for j, name in enumerate(inner.columns):
    axes[0, j].plot(sn.index, sn[name], "o-")
    axes[0, j].axhline(result.sn.mean(), color="0.5", ls=":")
    axes[0, j].set_title(name)
    axes[0, j].set_xticks([1, 2, 3])
    axes[1, j].plot(avg.index, avg[name], "s-", color="C1")
    axes[1, j].axhline(25.0, color="red", ls="--", lw=1)
    axes[1, j].set_xlabel("level")
    axes[1, j].set_xticks([1, 2, 3])
axes[0, 0].set_ylabel("mean S/N (dB)")
axes[1, 0].set_ylabel("mean size (mm)")
fig.suptitle("Effect of each control factor on robustness (top) and on the average (bottom)")
fig.tight_layout()

# %% [markdown]
# - **Top row.** The two steep lines are injection pressure (S/N rises from about 44 dB
#   at level 1 to 50 dB at level 3) and cooling time. Melt temperature and hold pressure
#   are nearly flat: they do not affect robustness.
# - **Bottom row.** Injection pressure leaves the average size untouched, and cooling
#   time moves it only a little (about 0.06 mm from level 1 to 3), so choosing their
#   best levels will not push the part off target. Melt temperature moves the mean the
#   most (about 0.1 mm) while leaving S/N flat: it is the **adjustment factor**.
#
# ## The two-step choice
#
# 1. Robustness factors at their best level: injection pressure 3, cooling time 3.
# 2. Adjustment factor: choose the melt-temperature level whose average is closest to
#    25.00 mm. Hold pressure does not matter; take the highest S/N level anyway.

# %%
choice = {k: int(v) for k, v in result.best_levels.items()}
choice["melt_temp"] = int((avg["melt_temp"] - 25.0).abs().idxmin())
print("Chosen levels:", choice)

# %% [markdown]
# ## Confirmation run
#
# The additive prediction of the Taguchi method assumes the factors do not interact, so
# you must test it. Run the chosen setting, and the current practice (all middle
# levels) for comparison, under the four noise conditions.

# %%
def run_setting(setting):
    runs = outer.assign(**setting)
    return runs.apply(part_size, axis=1).to_numpy()


current = run_setting({k: 2 for k in inner.columns})
chosen = run_setting(choice)

predicted = result.predicted_sn
sn_current = doe.signal_to_noise(current[None, :], "nominal")[0]
sn_chosen = doe.signal_to_noise(chosen[None, :], "nominal")[0]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(["current", "predicted", "chosen\n(measured)"], [sn_current, predicted, sn_chosen],
            color=["0.6", "C0", "C2"])
axes[0].set_ylabel("S/N (dB)")
axes[0].set_title("Signal-to-noise ratio")
for name, vals, color in [("current", current, "0.5"), ("chosen", chosen, "C2")]:
    axes[1].scatter([name] * 4, vals, s=60, c=color, edgecolor="k")
axes[1].axhline(25.0, color="red", ls="--", label="target")
axes[1].set_ylabel("Part size (mm)")
axes[1].set_title("The four noise conditions")
axes[1].legend()
fig.tight_layout()

print(f"spread under noise, current setting: {current.std(ddof=1):.3f} mm")
print(f"spread under noise, chosen setting : {chosen.std(ddof=1):.3f} mm")

# %% [markdown]
# The chosen setting reaches an S/N close to the 53 dB the model predicted (the blue
# and green bars agree within about a dB), and the part now moves roughly half as much when the
# noise changes. The current practice scatters visibly more.
#
# A rule of thumb: every 6 dB of S/N *halves* the standard deviation. Going from the
# current setting to the chosen one is worth several dB.
#
# ## Pitfalls to avoid
#
# - **Picking the best run instead of the best levels.** The best row of the L9 is not
#   necessarily the best combination, because the L9 only contains 9 of the 81.
# - **Skipping the confirmation.** The method rests on additivity; an interaction among
#   the control factors would show up as a prediction that does not match.
# - **Adjusting the mean first.** Do step 1 (robustness), then step 2 (mean). Doing it
#   backwards often buys back the sensitivity you just removed.
# - **Using the wrong S/N.** "Larger is better" and "smaller is better" exist too (for
#   strength, wear, or defects). Choose by what the customer wants.
#
# ## Answer
#
# - Injection pressure and cooling time determine how sensitive the part is to humidity
#   and the resin lot; melt temperature only shifts the average.
# - Recommended setting: injection pressure level 3, cooling time level 3, melt
#   temperature level 2 (to land on 25.00 mm), hold pressure level 2.
# - Part-to-part spread under noise roughly halves, confirmed by a new run.
#
# ## What to do next
#
# 1. Change `kind="nominal"` to `"smaller"` after redefining the response as the
#    deviation `abs(size - 25)`. How does the ranking of factors change?
# 2. Increase the repeatability noise in `part_size` (`rng.normal(0, 0.01)`). When does
#    the importance table stop identifying the robustness factors?
# 3. Add a column to the outer array (say, `operator`) and see how `crossed_array` grows.
