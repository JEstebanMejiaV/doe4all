# %% [markdown]
# # Case 6: An online A/B test, from sample size to decision
#
# | | |
# | --- | --- |
# | **Industry** | E-commerce, product analytics |
# | **Question** | Do two new checkout pages convert better than the current one, and for whom? |
# | **Methods** | Power by simulation, binomial GLM, multiple-comparison correction, interaction (heterogeneous effect) test, sequential-peeking demonstration |
# | **Library functions** | `simulate_power`, `glm`, `adjust_pvalues`, `compare_glm` |
#
# ## Question
#
# Do the new checkout pages convert better than the current page, and for whom?
#
# ## Why it matters
#
# An online shop tests two redesigned checkout pages (**B** and **C**) against the current
# one (**control**). Roughly 4 % of visitors buy today, and the team cares about a lift of
# **0.4 percentage points** (4.0 % to 4.4 %, a 10 % relative improvement). An A/B test is a
# randomized experiment, so causal conclusions are straightforward; the risks are
# statistical:
#
# 1. **Too little traffic**: a real improvement goes undetected (the test is underpowered).
# 2. **Multiple comparisons**: with two variants, the chance that *some* variant wins by
#    luck is higher than 5 %.
# 3. **Peeking**: checking the result every day and stopping when it looks significant
#    inflates false positives dramatically.
# 4. **Averages that hide segments**: a page can help desktop users and hurt mobile users,
#    and the average conceals both.
#
# This notebook handles each of them. The traffic data are simulated with a known truth.

# %%
%matplotlib inline
%config InlineBackend.figure_format = "png"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import doe4all as d

plt.rcParams.update(
    {"figure.figsize": (7, 4), "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3}
)
pd.set_option("display.precision", 4)
rng = np.random.default_rng(10)

# %% [markdown]
# ## Data
#
# The measurements in this case are simulated so the known answer can be checked.
#
# ## Experiment
#
# ## 1. How much traffic do we need? Power by simulation
#
# Power is the probability that the test detects the lift *if it is real*. Closed-form
# formulas exist for proportions, but simulating the whole study (draw the conversions,
# run exactly the test you will use, count how often it is significant) is more honest and
# adapts to any test. `d.simulate_power` takes a function that simulates one study and
# returns its p-value.

# %%
baseline, lift = 0.040, 0.004


def one_test(rng, n):
    control = rng.binomial(n, baseline)
    variant = rng.binomial(n, baseline + lift)
    table = [[control, n - control], [variant, n - variant]]
    return stats.chi2_contingency(table, correction=False)[1]  # p-value


sizes = [10_000, 20_000, 30_000, 40_000, 50_000, 60_000]
results = [d.simulate_power(lambda g, n=n: one_test(g, n), n_sim=400, seed=1) for n in sizes]
pd.DataFrame(
    {
        "visitors per arm": sizes,
        "power": [r.power for r in results],
        "CI low": [r.ci[0] for r in results],
        "CI high": [r.ci[1] for r in results],
    }
)

# %%
fig, ax = plt.subplots(figsize=(7, 4))
power = np.array([r.power for r in results])
lo = np.array([r.ci[0] for r in results])
hi = np.array([r.ci[1] for r in results])
ax.errorbar(sizes, power, yerr=[power - lo, hi - power], fmt="o-", capsize=4)
ax.axhline(0.8, color="red", ls="--", label="80% power")
ax.set_xlabel("Visitors per arm")
ax.set_ylabel("Power to detect +0.4 pp")
ax.set_title("Power by simulation (400 simulated tests per point)")
ax.legend()
fig.tight_layout()

# %% [markdown]
# Each point is the share of 400 simulated tests that detected the lift, with a 95 %
# interval for that estimate. The curve crosses 80 % at about **40,000 visitors per arm**;
# with 20,000 the test would miss the lift about half the time. Decide the sample size
# (and therefore the duration) **before** looking at any data.
#
# Because two variants are compared with the control, we will split the 5 % error budget
# with a Holm correction in the analysis.
#
# ## 2. Run the test
#
# Traffic arrives from mobile and desktop users with different baseline conversion. We
# keep the data by variant, device and week: 24 cells. The truth hidden from the analysis:
# page B helps a bit on both devices; page C does nothing on mobile and helps on desktop.

# %%
variants, devices = ("A_control", "B_page", "C_page"), ("mobile", "desktop")
cells = pd.DataFrame(
    [(v, dev, week) for v in variants for dev in devices for week in range(1, 5)],
    columns=["variant", "device", "week"],
)
cells["visitors"] = np.where(cells["device"] == "mobile", 6_500, 3_500)  # per week
true_rate = {
    ("A_control", "mobile"): 0.034, ("A_control", "desktop"): 0.050,
    ("B_page", "mobile"): 0.037, ("B_page", "desktop"): 0.055,
    ("C_page", "mobile"): 0.034, ("C_page", "desktop"): 0.058,
}
cells["conversions"] = [
    rng.binomial(int(n), true_rate[(v, dev)])
    for v, dev, n in zip(cells["variant"], cells["device"], cells["visitors"])
]
cells["rate"] = cells["conversions"] / cells["visitors"]
cells.head(8)

# %% [markdown]
# A first look: observed conversion rate per variant and device, with confidence
# intervals (normal approximation).

# %%
tot = cells.groupby(["device", "variant"])[["conversions", "visitors"]].sum()
tot["rate"] = tot["conversions"] / tot["visitors"]
tot["se"] = np.sqrt(tot["rate"] * (1 - tot["rate"]) / tot["visitors"])

fig, ax = plt.subplots(figsize=(8, 4))
width = 0.25
for k, v in enumerate(variants):
    sub = tot.xs(v, level="variant").loc[list(devices)]
    ax.bar(np.arange(2) + (k - 1) * width, sub["rate"] * 100, width, yerr=1.96 * sub["se"] * 100,
           capsize=3, label=v)
ax.set_xticks(range(2), devices)
ax.set_ylabel("Conversion rate (%)")
ax.set_title("Observed conversion by device and variant (95% CI)")
ax.legend()
fig.tight_layout()
tot.round(4)

# %% [markdown]
# Desktop users convert more than mobile users, and on desktop both new pages look better
# than the control. On mobile all three variants are close together. This is the picture the
# model will quantify.
#
# ## 3. Model the rate
#
# A **binomial GLM** (logistic regression) with `visitors` as weights compares the
# variants while adjusting for the device. The adjustment matters: if one variant happened
# to get more desktop traffic, it would look better for the wrong reason.
#
# One practical detail: the coefficients are differences from the *first level in
# alphabetical order*. A variant named `B` would sort before `control` and silently
# become the baseline, so the control is called `A_control` to make it the reference.

# %%
model = d.glm(cells, "rate", "variant + device", family="binomial", weights="visitors")
print(model.summary())

# %% [markdown]
# The coefficients are **log odds ratios**. Exponentiating gives odds ratios: a value of
# 1.10 means the odds of buying are 10 % higher than with the control.

# %%
est = model.coefficients
rows = []
for name in ("variant[B_page]", "variant[C_page]"):
    b, se = est.loc[name, "estimate"], est.loc[name, "std_error"]
    rows.append((name, np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), est.loc[name, "p_value"]))
odds = pd.DataFrame(rows, columns=["variant", "odds ratio", "low", "high", "raw p"]).set_index("variant")
odds["Holm p"] = d.adjust_pvalues(odds["raw p"].to_numpy(), method="holm")
odds

# %%
fig, ax = plt.subplots(figsize=(6.5, 2.8))
y = np.arange(len(odds))
ax.errorbar(odds["odds ratio"], y,
            xerr=[odds["odds ratio"] - odds["low"], odds["high"] - odds["odds ratio"]],
            fmt="o", capsize=5)
ax.axvline(1, color="red", ls="--")
ax.set_yticks(y, [i.replace("variant[", "").replace("]", "") for i in odds.index])
ax.set_xlabel("Odds ratio versus control (95% CI)")
ax.set_title("Both new pages beat the control on average")
fig.tight_layout()

# %% [markdown]
# Both intervals are entirely above 1 and the Holm-corrected p-values (the last column)
# stay below 0.05, so after correcting for two comparisons both pages beat the control on
# average. If it had only used the raw p-values, a borderline result for one variant would
# have been celebrated too early.
#
# ## 4. Does the effect depend on the device?
#
# Averages can mislead. Compare the additive model with one that lets each variant behave
# differently on each device, using a deviance (likelihood-ratio) test.

# %%
full = d.glm(cells, "rate", "variant * device", family="binomial", weights="visitors")
d.compare_glm(model, full)

# %% [markdown]
# The small p-value (about 0.01) says the variant effect **does depend on the device**.
# The observed rates make it obvious:

# %%
by_device = cells.groupby(["device", "variant"])[["conversions", "visitors"]].sum()
by_device["rate"] = by_device["conversions"] / by_device["visitors"]
by_device.round(4)

# %% [markdown]
# On mobile all three pages convert at about 3.5 to 3.7 %, so neither new page helps there. On
# desktop the control converts at about 4.7 %, B at 5.5 % and C at 6.0 %. Page C is the
# best on desktop, and it does nothing on mobile. Rolling out one page everywhere on the
# strength of the average would hide that; the right decision is device-specific.
#
# Also report the *size* of the effect, not just its significance: a variant can be
# significant and still be worth less than the cost of changing the page.
#
# ## 5. The danger of peeking
#
# Many teams check the dashboard every day and stop as soon as the p-value dips below
# 0.05. That is not a 5 % test any more. Here is the experiment: run 2,000 **A/A tests**
# (both groups identical, so any "win" is a false positive), look at the result every day
# for 14 days, and count how often some day shows p < 0.05.

# %%
def aa_false_positive_rates(n_sim=2000, days=14, per_day=3000, p=0.04, seed=3):
    g = np.random.default_rng(seed)
    a = g.binomial(per_day, p, size=(n_sim, days)).cumsum(axis=1)
    b = g.binomial(per_day, p, size=(n_sim, days)).cumsum(axis=1)
    n = per_day * np.arange(1, days + 1)
    pooled = (a + b) / (2 * n)
    z = (b / n - a / n) / np.sqrt(pooled * (1 - pooled) * 2 / n)
    pvals = 2 * stats.norm.sf(np.abs(z))
    return (pvals < 0.05).any(axis=1).mean(), (pvals[:, -1] < 0.05).mean()


peeking, final_only = aa_false_positive_rates()
print(f"false positive rate, looking once at the end : {final_only:.1%}")
print(f"false positive rate, stopping at first p<0.05 : {peeking:.1%}")

# %%
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.bar(["look once\nat the end", "peek daily,\nstop at p<0.05"], [final_only * 100, peeking * 100],
       color=["C2", "C3"])
ax.axhline(5, color="k", ls="--", label="nominal 5%")
ax.set_ylabel("False positive rate (%)")
ax.set_title("A/A tests: nothing is different")
ax.legend()
fig.tight_layout()

# %% [markdown]
# Looking once gives the nominal 5 %. Peeking daily and stopping at the first "win"
# produces false positives in roughly 20 to 25 % of tests: four to five times as many as
# you think you are accepting. The cure is to fix the sample size in advance (as in step
# 1), or to use a procedure designed for sequential monitoring.
#
# ## Pitfalls to avoid
#
# - **Stopping early because it "looks significant".** See the previous section.
# - **Ignoring multiple variants.** Correct the p-values (`d.adjust_pvalues`).
# - **Reporting only the average.** Segment effects can reverse the conclusion.
# - **Naming the control so it is not the reference level.** The coefficients would compare
#   against the wrong baseline.
# - **Only p-values.** Present the odds ratio or the difference in rates with an interval.
#
# ## Answer
#
# - About 40,000 visitors per arm are needed for 80 % power to detect +0.4 pp.
# - After correction for two comparisons, both pages beat the control on average
#   (odds ratios about 1.10 and 1.14).
# - The benefit comes from desktop: page C raises desktop conversion from about 4.7 % to
#   6.0 % and does nothing on mobile (the interaction test, p about 0.01). Recommend C for
#   desktop only.
#
# ## What to do next
#
# 1. Change `lift` to 0.002 and find the sample size that reaches 80 % power.
# 2. Increase `per_day` or reduce `days` in the peeking experiment. Does peeking still hurt?
# 3. Add a third device (`"tablet"`) to the data and see how the interaction test changes.
