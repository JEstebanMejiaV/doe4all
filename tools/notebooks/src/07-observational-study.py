# %% [markdown]
# # Case 7: Estimating an effect without randomizing
#
# | | |
# | --- | --- |
# | **Industry** | Healthcare operations, public policy, retail analytics |
# | **Question** | Did a nurse follow-up program reduce 30-day readmissions? Did a price cut raise sales? |
# | **Methods** | Propensity scores, covariate balance, overlap, IPW, stratification, matching, AIPW, bootstrap intervals, difference-in-differences |
# | **Library functions** | `propensity_scores`, `balance_table`, `ate_ipw`, `ate_stratified`, `ate_aipw`, `match_nearest`, `bootstrap_ci`, `diff_in_diff` |
#
# ## Question
#
# Did the follow-up programme reduce readmissions or raise sales?
#
# ## Why it matters
#
# Randomized experiments are the gold standard, but often they are impossible or
# unethical, and the data you have come from *observation*: patients who got a program
# versus patients who did not, stores that changed prices versus stores that did not.
# The danger is **confounding**: the units that got the treatment differ from the others
# in ways that also affect the outcome.
#
# Here, a hospital started a nurse follow-up program for discharged patients. Nurses
# enrolled the patients they worried about most, so the program patients are **sicker**
# than the rest. A naive comparison can even make the program look harmful.
#
# **The plan**
#
# 1. Compare naively, to see the bias.
# 2. Model who gets the program (the **propensity score**), then check *balance* and
#    *overlap*.
# 3. Estimate the effect several ways and compare.
# 4. Quantify the uncertainty with a bootstrap.
# 5. Use a second design, **difference-in-differences**, for a policy applied to some stores.
#
# The data are simulated with a **true effect of −5 percentage points**, hidden from the
# analysis, so we can see how close each method gets.

# %%
%matplotlib inline
%config InlineBackend.figure_format = "png"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import doe4all as d
from doe4all import plots

plt.rcParams.update(
    {"figure.figsize": (7, 4), "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3}
)
pd.set_option("display.precision", 3)
rng = np.random.default_rng(2023)

# %% [markdown]
# ## The data
#
# Each patient has four standardized covariates. Enrollment in the program depends on
# severity, comorbidities and prior admissions; readmission risk depends on the same
# things, and the program lowers the risk by 5 points.

# %%
n = 3000
patients = pd.DataFrame(
    {
        "age": rng.normal(0, 1, n),
        "comorbidities": rng.normal(0, 1, n),
        "prior_admissions": rng.normal(0, 1, n),
        "severity": rng.normal(0, 1, n),
    }
)
enroll_logit = (
    -0.3 + 0.9 * patients["severity"] + 0.6 * patients["comorbidities"]
    + 0.4 * patients["prior_admissions"]
)
program = (rng.random(n) < 1 / (1 + np.exp(-enroll_logit))).astype(int)

risk = 1 / (1 + np.exp(-(
    -1.3 + 0.7 * patients["severity"] + 0.5 * patients["comorbidities"]
    + 0.3 * patients["prior_admissions"] + 0.1 * patients["age"]
)))
readmitted = (rng.random(n) < np.clip(risk - 0.05 * program, 0.01, 0.99)).astype(float)

patients.assign(program=program, readmitted=readmitted).head()

# %% [markdown]
# ## Data
#
# The measurements in this case are simulated so the known answer can be checked.
#
# ## Experiment
#
# ## 1. The naive comparison

# %%
naive = readmitted[program == 1].mean() - readmitted[program == 0].mean()
print(f"enrolled in the program: {program.mean():.0%} of patients")
print(f"readmission rate, program : {readmitted[program == 1].mean():.1%}")
print(f"readmission rate, others  : {readmitted[program == 0].mean():.1%}")
print(f"naive difference          : {naive:+.3f}")

# %% [markdown]
# The program group has a *higher* readmission rate (by about 8 points). It looks harmful,
# yet the true effect is a reduction of 5 points. The program enrolled sicker patients:
# **confounding by indication**. Any honest analysis must compare similar patients.
#
# ## 2. The propensity score
#
# The **propensity score** is each patient's probability of being enrolled given their
# covariates. It condenses four covariates into one number: patients with the same score
# have, in expectation, the same covariate distribution whether or not they were enrolled,
# so comparing them is (nearly) like a randomized comparison. We estimate it with a
# logistic regression.

# %%
ps = d.propensity_scores(patients, program)

fig, ax = plt.subplots(figsize=(7.5, 4))
bins = np.linspace(0, 1, 31)
ax.hist(ps[program == 0], bins=bins, alpha=0.6, label="not enrolled", density=True)
ax.hist(ps[program == 1], bins=bins, alpha=0.6, label="enrolled", density=True)
ax.set_xlabel("Propensity score (probability of enrollment)")
ax.set_ylabel("Density")
ax.set_title("Overlap: can we find comparable patients?")
ax.legend()
fig.tight_layout()

# %% [markdown]
# **Overlap check.** Enrolled patients have higher scores, as expected, but the two
# histograms share almost the whole range. For every kind of enrolled patient there are
# similar non-enrolled patients to compare with. If the groups barely overlapped, no method
# could fix it, and you would have to restrict the question to the region where they do.
#
# ### Balance before and after adjustment
#
# The **standardized mean difference (SMD)** of a covariate measures how far apart the
# groups are, in standard-deviation units. A common rule: |SMD| < 0.1 is balanced.

# %%
before = d.balance_table(patients, program)
weights = np.where(program == 1, 1 / ps, 1 / (1 - ps))  # inverse-probability weights
after = d.balance_table(patients, program, weights)
pd.concat({"unadjusted": before["smd"], "weighted": after["smd"]}, axis=1)

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.6))
plots.balance_plot(before, after, ax=ax)
ax.set_title("Covariate balance (love plot)")
fig.tight_layout()

# %% [markdown]
# Before adjustment, severity (0.73), comorbidities (0.44) and prior admissions (0.29) are
# far outside the 0.1 line: the groups are not comparable. After weighting by the inverse
# probability of the group each patient is actually in, every covariate sits at about zero.
# The weighted comparison now compares like with like.
#
# ## 3. Estimate the effect, several ways
#
# No estimator is uniformly best, so compare several that rely on different assumptions.
#
# - **IPW** weights patients by the inverse of their propensity.
# - **Stratified** estimate: compare treated and controls within slices of similar
#   propensity and average.
# - **AIPW** (doubly robust) combines the propensity model with an outcome model, and is
#   consistent if *either* is right.
# - **Matching** pairs each enrolled patient with the most similar non-enrolled patient.

# %%
pairs = d.match_nearest(ps, program, caliper=0.02)
matched = readmitted[pairs["treated_idx"]].mean() - readmitted[pairs["control_idx"]].mean()
print(f"{len(pairs)} of {int(program.sum())} enrolled patients matched within a caliper of 0.02")

estimates = pd.Series(
    {
        "naive": naive,
        "IPW": d.ate_ipw(readmitted, program, ps),
        "stratified": d.ate_stratified(readmitted, program, ps, n_strata=10),
        "matched": matched,
        "AIPW": d.ate_aipw(readmitted, patients, program, ps),
    },
    name="estimated effect",
)
estimates.round(3).to_frame()

# %% [markdown]
# The naive estimate is +0.084 (wrong sign). All four adjusted estimators land between
# −0.047 and −0.054, next to the true −0.05. Agreement across methods that rely on
# different assumptions is reassuring.
#
# ## 4. Uncertainty
#
# A point estimate says little without an interval. The **bootstrap** resamples patients
# with replacement and recomputes the *whole* pipeline (including the propensity model) on
# each resample.

# %%
def make(estimator):
    def run(y, x, t):
        return estimator(y, x, t)
    return run


ci = {}
ci["IPW"] = d.bootstrap_ci(
    make(lambda y, x, t: d.ate_ipw(y, t, d.propensity_scores(x, t))),
    readmitted, patients, program, n_boot=100, seed=1,
)
ci["AIPW"] = d.bootstrap_ci(
    make(lambda y, x, t: d.ate_aipw(y, x, t)), readmitted, patients, program, n_boot=100, seed=1,
)

fig, ax = plt.subplots(figsize=(7.5, 3.6))
labels = list(estimates.index)
ax.scatter(estimates.values, range(len(estimates)), s=70, zorder=3, c="C0")
for name, (lo, hi) in ci.items():
    k = labels.index(name)
    ax.hlines(k, lo, hi, color="C0", lw=3)
ax.axvline(-0.05, color="green", ls=":", label="true effect")
ax.axvline(0, color="red", ls="--")
ax.set_yticks(range(len(estimates)), labels)
ax.set_xlabel("Change in readmission probability")
ax.set_title("Effect estimates (bars: 95% bootstrap intervals)")
ax.legend()
fig.tight_layout()
print({k: tuple(round(v, 3) for v in val) for k, val in ci.items()})

# %% [markdown]
# The naive estimate is on the wrong side of zero. The adjusted estimates cluster near the
# true −0.05, and the 95 % intervals (bars) exclude zero and contain the truth. The
# program reduces readmissions by roughly 2 to 8 percentage points.
#
# **What the method cannot do.** It adjusts only for covariates that were *measured*. If
# nurses enrolled patients based on something unrecorded (for example, how much help they
# have at home), every estimate above would be biased the same way. Always ask: what could
# drive both enrollment and outcome that is not in the data?
#
# ## 5. A second design: difference-in-differences
#
# The hospital's retail pharmacy cut the price of a wellness product in **20 of 40
# stores**. Sales rose in those stores, but sales were rising everywhere. Comparing "after"
# to "before" in the treated stores would credit the price cut for the general trend.
# **Difference-in-differences** compares the *change* in treated stores with the change in
# the others, which removes anything common to both groups (seasonality, the economy).

# %%
stores = pd.DataFrame(
    [(s, s < 20, post) for s in range(40) for post in (0, 1) for _ in range(8)],
    columns=["store", "treated", "post"],
)
store_level = rng.normal(100, 8, 40)
stores["sales"] = (
    store_level[stores["store"]]
    + 4.0 * stores["post"]  # everyone's sales rose by 4
    + 3.0 * stores["treated"]  # treated stores are bigger
    + 6.0 * stores["treated"] * stores["post"]  # the true effect of the price cut
    + rng.normal(0, 5, len(stores))
)
stores = stores.astype({"treated": int})

did = d.diff_in_diff(stores, "sales", "treated", "post")
means = stores.groupby(["treated", "post"])["sales"].mean().unstack()
means.index = ["control stores", "treated stores"]
means.columns = ["before", "after"]
print(f"DiD estimate of the price cut: {did:.2f}")
means.round(2)

# %%
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for g, label, color in [(0, "control stores", "C0"), (1, "treated stores", "C3")]:
    ax.plot([0, 1], means.loc[label], "o-", color=color, label=label, lw=2)
counterfactual = [means.loc["treated stores", "before"],
                  means.loc["treated stores", "before"] + (means.loc["control stores", "after"] - means.loc["control stores", "before"])]
ax.plot([0, 1], counterfactual, "o--", color="C3", alpha=0.5, label="treated stores without the price cut")
ax.annotate("", xy=(1.03, counterfactual[1]), xytext=(1.03, means.loc["treated stores", "after"]),
            arrowprops=dict(arrowstyle="<->"))
ax.text(1.05, (counterfactual[1] + means.loc["treated stores", "after"]) / 2, f"effect = {did:.1f}",
        va="center")
ax.set_xticks([0, 1], ["before", "after"])
ax.set_xlim(-0.2, 1.5)
ax.set_ylabel("Mean sales")
ax.set_title("Difference-in-differences")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()

# %% [markdown]
# The dashed line is the key: where would the treated stores have ended up *without* the
# price cut? It runs parallel to the control stores' line (same increase of about 4). The
# gap between the observed point and the dashed line is the effect of the cut, here
# about 5.4 (the true value is 6).
#
# ### Checking the key assumption: parallel trends
#
# The method assumes the two groups were on parallel paths **before** the change. We can
# test that with weekly pre-period data: the interaction between week and treatment should
# be about zero.

# %%
pre = pd.DataFrame(
    [(s, s < 20, w) for s in range(40) for w in range(8)], columns=["store", "treated", "week"]
)
pre["sales"] = (
    store_level[pre["store"]] + 3.0 * pre["treated"] + 0.5 * pre["week"] + rng.normal(0, 5, len(pre))
)
pre = pre.astype({"treated": int})

trend = d.fit(pre, "sales", "week + treated + week:treated")
trend.coefficients.loc[["week:treated"], ["estimate", "std_error", "p_value"]]

# %% [markdown]
# The `week:treated` coefficient is small and nowhere near significant (p about 0.54): the
# groups were not diverging before the price cut, which supports the assumption. (A test
# cannot prove parallel trends, only fail to contradict them; plot the pre-period too.)
#
# Finally, an interval for the effect. The store, not the weekly row, is the independent unit,
# so analyze each store's *change*:

# %%
changes = (
    stores.pivot_table(index=["store", "treated"], columns="post", values="sales")
    .assign(change=lambda t: t[1] - t[0])
    .reset_index()
)
did_fit = d.fit(changes, "change", "treated")  # change in treated minus change in the rest
ci_did = d.conf_int(did_fit).loc["treated"]
print(f"effect of the price cut: {did_fit.coefficients.loc['treated', 'estimate']:.2f} "
      f"(95% CI {ci_did['lower']:.2f} to {ci_did['upper']:.2f})")

# %% [markdown]
# The interval is comfortably above zero and contains the true effect of 6.
#
# ## Pitfalls to avoid
#
# - **Comparing groups without adjusting.** The naive estimate had the wrong sign.
# - **Adjusting for variables affected by the treatment.** Only use covariates measured
#   *before* treatment assignment.
# - **Ignoring overlap.** Extreme propensity scores (near 0 or 1) make weights explode; trim
#   or restrict the population.
# - **Treating the estimate as certain.** Report intervals and discuss unmeasured confounding.
# - **Treating rows as independent in a panel.** Use the unit (store) as the unit of
#   analysis.
#
# ## Answer
#
# - Naively the program looks harmful (+8 points), because enrolled patients were sicker.
# - After adjusting (IPW, stratification, matching and AIPW), the program reduces
#   readmissions by about 5 percentage points (95 % interval roughly −8 to −2).
# - The price cut raised sales by about 5.4 units per store-period (95 % interval roughly
#   3.7 to 7.2) according to difference-in-differences, with no pre-trend.
#
# ## What to do next
#
# 1. Make enrollment depend on a hidden variable too (add a term to `enroll_logit` that you
#    exclude from `patients`) and see how far the estimates drift from −0.05.
# 2. Remove `caliper=0.02` from `match_nearest`: how many pairs now have poor matches?
# 3. Make the treated stores' trend steeper (add `0.2 * week * treated`) and rerun the
#    parallel-trends check.
