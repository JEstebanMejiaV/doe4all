# %% [markdown]
# # Case 8: Defect counts and repair times
#
# | | |
# | --- | --- |
# | **Industry** | Manufacturing operations, maintenance |
# | **Question** | What drives defects per shift? How long do repairs take, and what shortens them? |
# | **Methods** | Poisson regression with exposure, overdispersion check, quasi-Poisson, deviance test, gamma regression with log link |
# | **Library functions** | `glm`, `glm_residuals`, `compare_glm`, `predict_glm` |
#
# ## Question
#
# What drives defects per shift, and what shortens repair times?
#
# ## Why it matters
#
# A plant records the number of defects per production shift on three lines, and the
# maintenance team records how many hours each repair takes. These two kinds of data look
# ordinary but break the assumptions of a standard linear regression:
#
# - **Counts** are non-negative integers, and their variance grows with the mean. A linear
#   model can predict negative defects and uses a constant variance that is wrong.
# - **Repair times** are positive and right-skewed (most repairs are short, a few are very
#   long), and the spread grows with the mean.
#
# **Generalized linear models (GLMs)** fit these data directly. Instead of modeling the
# mean as a straight line, they model a transformation of it (the *link*) and use an
# appropriate distribution for the noise: Poisson for counts, gamma for positive skewed
# times.
#
# The data below are simulated with known effects so we can see that the models recover
# them. In particular the defect counts are *more variable than Poisson*, as real plants
# are, which lets us demonstrate the overdispersion check.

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
rng = np.random.default_rng(14)

# %% [markdown]
# ## Data
#
# The measurements in this case are simulated so the known answer can be checked.
#
# ## Experiment
#
# ## 1. Defect counts per shift
#
# Each record is one shift on a line: how many hours it ran (the **exposure**), the line
# speed (standardized), the shift (day/night) and the supplier of the main raw material.
# Longer shifts have more defects simply because there was more time to make them, so the
# model should describe the *rate per hour*, not the raw count.

# %%
n = 240
shifts = pd.DataFrame(
    {
        "line": rng.choice(["L1", "L2", "L3"], n),
        "shift": rng.choice(["day", "night"], n),
        "supplier": rng.choice(["north", "south"], n),
        "speed": rng.normal(0, 1, n),
        "hours": rng.choice([6.0, 8.0, 10.0], n),
    }
)
rate = np.exp(
    -0.5  # baseline: defects per hour
    + 0.25 * (shifts["shift"] == "night")
    + 0.30 * (shifts["line"] == "L3")
    + 0.35 * (shifts["supplier"] == "south")
    + 0.20 * shifts["speed"]
)
# Real counts are more variable than Poisson: add shift-to-shift heterogeneity
frailty = rng.gamma(shape=6.0, scale=1 / 6.0, size=n)
shifts["defects"] = rng.poisson(shifts["hours"] * rate * frailty).astype(float)
shifts["log_hours"] = np.log(shifts["hours"])
shifts.head()

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].hist(shifts["defects"], bins=range(0, int(shifts["defects"].max()) + 2), edgecolor="k")
axes[0].set_xlabel("Defects per shift")
axes[0].set_ylabel("Shifts")
axes[0].set_title("Counts are skewed and discrete")
for sh, color in [("day", "C0"), ("night", "C3")]:
    sub = shifts[shifts["shift"] == sh]
    axes[1].scatter(sub["speed"], sub["defects"] / sub["hours"], s=18, alpha=0.6, c=color, label=sh)
axes[1].set_xlabel("Line speed (standardized)")
axes[1].set_ylabel("Defects per hour")
axes[1].set_title("Rate rises with speed, higher at night")
axes[1].legend()
axes[2].scatter(shifts["hours"] + rng.uniform(-0.3, 0.3, n), shifts["defects"], s=15, alpha=0.6)
axes[2].set_xlabel("Shift length (hours)")
axes[2].set_ylabel("Defects per shift")
axes[2].set_title("Longer shifts have more defects")
fig.tight_layout()

# %% [markdown]
# Three things to notice before modeling: counts are right-skewed (left), the rate per
# hour rises with line speed and is higher at night (middle), and the raw count grows with
# shift length (right), which is why we need the exposure.
#
# ### The Poisson model with exposure
#
# `offset="log_hours"` adds `log(hours)` to the linear predictor with coefficient fixed at
# 1, which turns the model for the count into a model for the **rate per hour**.

# %%
poisson = doe.glm(
    shifts, "defects", "line + shift + supplier + speed", family="poisson", offset="log_hours"
)
print(poisson.summary())

# %% [markdown]
# Coefficients are on the log-rate scale. Exponentiating gives **rate ratios**: a ratio of
# 1.38 for `shift[night]` means 38 % more defects per hour at night, with everything else
# equal.

# %%
rate_ratios = np.exp(poisson.coefficients["estimate"]).rename("rate ratio")
rate_ratios.drop("Intercept").round(2).to_frame()

# %% [markdown]
# Night shifts, line L3, the southern supplier and a faster line each raise the defect
# rate by 15 % to 40 %. Line L2 is no different from L1.
#
# ## 2. Check for overdispersion
#
# The Poisson model assumes the variance equals the mean. Compare the Pearson chi-square
# with its degrees of freedom: a ratio near 1 is fine, well above 1 means the counts are
# more variable than the model allows, so its standard errors are too small and p-values
# too optimistic.

# %%
pearson = doe.glm_residuals(poisson, "pearson")
dispersion = float((pearson**2).sum() / poisson.df_resid)
print(f"dispersion (Pearson chi-square / df): {dispersion:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(poisson.fitted, doe.glm_residuals(poisson, "deviance"), s=15, alpha=0.6)
axes[0].axhline(0, color="k", lw=0.8)
axes[0].axhline(2, color="red", ls="--")
axes[0].axhline(-2, color="red", ls="--")
axes[0].set_xlabel("Fitted number of defects")
axes[0].set_ylabel("Deviance residual")
axes[0].set_title("Too many residuals beyond ±2")
axes[1].hist(pearson, bins=25, edgecolor="k")
axes[1].set_xlabel("Pearson residual")
axes[1].set_title(f"Spread is too wide (dispersion = {dispersion:.1f})")
fig.tight_layout()

# %% [markdown]
# A dispersion of about 2 says the variance is twice what Poisson predicts: shifts differ
# in unrecorded ways (operator, ambient conditions), which adds variability beyond pure
# chance. In the left plot, far more than the expected 5 % of residuals fall outside
# ±2.
#
# The simplest remedy keeps the same coefficients but **estimates the dispersion** and
# inflates the standard errors accordingly (a *quasi-Poisson* fit).

# %%
quasi = doe.glm(
    shifts, "defects", "line + shift + supplier + speed",
    family="poisson", offset="log_hours", estimate_dispersion=True,
)
compare = pd.DataFrame(
    {
        "coef": poisson.coefficients["estimate"],
        "se_poisson": poisson.coefficients["std_error"],
        "se_quasi": quasi.coefficients["std_error"],
    }
)
compare.round(3)

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.2))
names = [n for n in poisson.coefficients.index if n != "Intercept"]
y = np.arange(len(names))
for offset_y, model, label, color in [(-0.15, poisson, "Poisson", "C0"), (0.15, quasi, "quasi-Poisson", "C3")]:
    b = model.coefficients.loc[names, "estimate"]
    se = model.coefficients.loc[names, "std_error"]
    ax.errorbar(np.exp(b), y + offset_y,
                xerr=[np.exp(b) - np.exp(b - 1.96 * se), np.exp(b + 1.96 * se) - np.exp(b)],
                fmt="o", capsize=3, label=label, color=color)
ax.axvline(1, color="k", ls="--")
ax.set_yticks(y, names)
ax.set_xlabel("Rate ratio (95% CI)")
ax.set_title("Honest uncertainty: quasi-Poisson intervals are wider")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The coefficients are identical; only the intervals change. The Poisson intervals (blue)
# are too narrow; the quasi-Poisson ones (red) are about 40 % wider and are the ones to
# use. Here every effect still excludes 1 (except line L2), but with borderline effects
# the correction decides who stays in the model.
#
# ## 3. Is a factor worth keeping?
#
# Compare nested models with a deviance test. With estimated dispersion the test is an
# F test.

# %%
without_supplier = doe.glm(
    shifts, "defects", "line + shift + speed",
    family="poisson", offset="log_hours", estimate_dispersion=True,
)
doe.compare_glm(without_supplier, quasi)

# %% [markdown]
# Dropping the supplier worsens the fit significantly: it should stay. Conclusion for the
# plant: the southern supplier's material produces about 40 % more defects per hour.
#
# ### Model versus data
#
# A final check: group the shifts by line speed and compare the observed defect rate with
# the rate the model predicts.

# %%
shifts["fitted_rate"] = poisson.fitted / shifts["hours"]
shifts["speed_bin"] = pd.qcut(shifts["speed"], 6)
binned = shifts.groupby("speed_bin", observed=True).apply(
    lambda g: pd.Series({"speed": g["speed"].mean(),
                         "observed": g["defects"].sum() / g["hours"].sum(),
                         "fitted": (g["fitted_rate"] * g["hours"]).sum() / g["hours"].sum()}),
    include_groups=False,
)
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(binned["speed"], binned["observed"], "o-", label="observed")
ax.plot(binned["speed"], binned["fitted"], "s--", label="model")
ax.set_xlabel("Line speed (average in each bin)")
ax.set_ylabel("Defects per hour")
ax.set_title("The model follows the observed rate")
ax.legend()
fig.tight_layout()

# %% [markdown]
# Observed and fitted rates move together across the speed range: the log-linear shape is
# adequate.
#
# ## 4. Repair times: a gamma model
#
# Repair times are positive and right-skewed with spread growing with the mean. A **gamma
# GLM with a log link** models *ratios* of mean times, which is the natural scale for
# durations and costs.

# %%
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

gamma = doe.glm(repairs, "hours", "fault + technician_years", family="gamma", link="log")
print(gamma.summary())

# %%
time_ratios = np.exp(gamma.coefficients["estimate"]).rename("time ratio")
time_ratios.drop("Intercept").round(3).to_frame()

# %% [markdown]
# Mechanical faults take about 1.8 times as long as electrical ones, software faults about
# 0.7 times, and each additional year of technician experience multiplies the expected
# time by about 0.97 (roughly 3 % faster per year). The gamma model also estimates a
# dispersion (0.28), which controls how variable individual repairs are around their mean.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
grid = np.linspace(0, 15, 60)
colors = {"electrical": "C0", "mechanical": "C3", "software": "C2"}
for fault, color in colors.items():
    sub = repairs[repairs["fault"] == fault]
    axes[0].scatter(sub["technician_years"], sub["hours"], s=18, alpha=0.5, c=color)
curve_frame = pd.concat(
    [pd.DataFrame({"fault": f, "technician_years": grid}) for f in colors], ignore_index=True
)
curve_frame["expected"] = doe.predict_glm(gamma, curve_frame)
for fault, color in colors.items():
    c = curve_frame[curve_frame["fault"] == fault]
    axes[0].plot(c["technician_years"], c["expected"], color=color, lw=2.5, label=fault)
axes[0].set_xlabel("Technician experience (years)")
axes[0].set_ylabel("Repair time (hours)")
axes[0].set_title("Expected repair time by fault type")
axes[0].legend()
axes[1].scatter(gamma.fitted, repairs["hours"], s=15, alpha=0.6)
lim = [0, max(gamma.fitted.max(), repairs["hours"].max())]
axes[1].plot(lim, lim, "r--")
axes[1].set_xlabel("Fitted mean (hours)")
axes[1].set_ylabel("Observed (hours)")
axes[1].set_title("The scatter grows with the mean, as a gamma should")
fig.tight_layout()

# %% [markdown]
# **Left:** the curves are the model's expected repair time; the dots are individual repairs,
# widely scattered around them. **Right:** observed against fitted: the scatter fans out as
# the fitted mean grows, which is exactly the gamma assumption (constant coefficient of
# variation). A linear model with constant variance would have missed that.
#
# Predictions for specific situations:

# %%
cases = pd.DataFrame(
    {"fault": ["mechanical", "mechanical", "software"], "technician_years": [2.0, 12.0, 5.0]}
)
cases["expected_hours"] = doe.predict_glm(gamma, cases)
cases.round(2)

# %% [markdown]
# A mechanical fault takes about 2.0 hours with a junior technician and about 1.5 hours
# with a veteran, a saving of about a quarter. For the gamma family the canonical inverse link
# can fail when the data are better described by a multiplicative model (the error says
# so); the log link used here is the usual choice for times and costs.
#
# ## Pitfalls to avoid
#
# - **Fitting a linear model to counts or times.** You get negative predictions and a
#   wrong variance structure.
# - **Forgetting the exposure.** Without the offset, the effect of shift length is mixed up
#   with the effects of everything else.
# - **Trusting Poisson standard errors without checking dispersion.** The p-values will be
#   too small.
# - **Reading coefficients as additive.** They are log ratios: exponentiate them.
#
# ## Answer
#
# - Night shifts, line L3, the southern supplier and higher speed each raise the defect
#   rate by roughly 15 % to 40 %; the supplier effect is the largest controllable one.
# - The counts are twice as variable as Poisson, so intervals come from a quasi-Poisson fit.
# - Mechanical repairs take about 1.8 times as long as electrical ones, and each year of
#   technician experience shortens repairs by about 3 %.
#
# ## What to do next
#
# 1. Remove the `frailty` term in the simulation: does the dispersion fall to about 1?
# 2. Drop `offset="log_hours"` from the Poisson model and compare the coefficients.
# 3. Fit the repair times with `family="gamma"` and no `link` argument. What does the
#    default (inverse) link give?
