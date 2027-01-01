# %% [markdown]
# # Case 7: Estimating an effect without randomizing
#
# | | |
# | --- | --- |
# | **Industry** | Healthcare operations, public policy, retail analytics |
# | **Question** | Who can be compared after voluntary tool adoption? Did follow-up change readmissions or a price cut change sales? |
# | **Methods** | Target trial, propensity scores, balance, overlap, ATE and ATT weighting, matching, cross-fitted AIPW, bootstrap, difference-in-differences and sensitivity to missing outcomes |
# | **Library functions** | `propensity_scores`, `balance_table`, `ate_ipw`, `ate_stratified`, `ate_aipw`, `match_nearest`, `bootstrap_ci`, `diff_in_diff` |
#
# ## Question
#
# Did follow-up reduce readmissions? In a separate study, did a price cut raise sales?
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
# The simulation subtracts five percentage points from each patient's baseline risk,
# subject to a 1 % floor. We can calculate the average change in risk directly.

# %%
%matplotlib inline
%config InlineBackend.figure_format = "png"

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import doe4all as doe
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
untreated_risk = np.clip(risk, 0.01, 0.99)
treated_risk = np.clip(risk - 0.05, 0.01, 0.99)
truth = (treated_risk - untreated_risk).mean()
readmitted = (rng.random(n) < np.where(program == 1, treated_risk, untreated_risk)).astype(float)

print(f"Simulated average risk change across all patients = {truth:+.4f}")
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
# yet the simulated average is a reduction of 4.9 points. The program enrolled sicker patients:
# **confounding by indication**. Any honest analysis must compare similar patients.
#
# ## 2. The propensity score
#
# The **propensity score** is each patient's probability of being enrolled given their
# covariates. It condenses four covariates into one number: patients with the same score
# have, in expectation, the same covariate distribution whether or not they were enrolled,
# provided the score model is correct. Interpreting an adjusted difference as causal
# also requires that we measured all common causes of enrollment and readmission.
# We estimate the score with a logistic regression.

# %%
ps = doe.propensity_scores(patients, program)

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
# histograms overlap in the middle. Controls are scarce at high scores. Check how
# many patients actually find a match before interpreting the matched estimate.
#
# ### Balance before and after adjustment
#
# The **standardized mean difference (SMD)** of a covariate measures how far apart the
# groups are, in standard-deviation units. We flag absolute SMDs above 0.1 for
# review. An undefined SMD due to separation also requires attention.

# %%
before = doe.balance_table(patients, program)
bounded = np.clip(ps, 0.01, 0.99)  # same limits as ate_ipw and ate_aipw
weights = np.where(program == 1, 1 / bounded, 1 / (1 - bounded))
after = doe.balance_table(patients, program, weights, fixed_denominator=True)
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
# Weighting has improved balance on these measured means.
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
# - **Matching** pairs each enrolled patient with the closest control by score,
#   provided their scores differ by at most 0.02. A control can be used repeatedly.

# %%
with warnings.catch_warnings(record=True) as notices:
    warnings.simplefilter("always")
    pairs = doe.match_nearest(ps, program, caliper=0.02)
for notice in notices:
    print(notice.message)
matched = readmitted[pairs["treated_idx"]].mean() - readmitted[pairs["control_idx"]].mean()
print(f"{len(pairs)} pairs use {pairs['control_idx'].nunique()} distinct controls")
assert (pairs["distance"] <= 0.02).all()

estimates = pd.Series(
    {
        "naive": naive,
        "IPW": doe.ate_ipw(readmitted, program, ps),
        "stratified": doe.ate_stratified(readmitted, program, ps, n_strata=10),
        "AIPW": doe.ate_aipw(readmitted, patients, program, ps),
    },
    name="estimated effect",
)
print(f"Separate ATT among {len(pairs)} retained enrollees = {matched:+.3f}")
estimates.round(3).to_frame()

# %% [markdown]
# The naive estimate is +0.084 (wrong sign). IPW and AIPW target the average over
# all patients. Stratification retains strata with both groups. Matching estimates
# the effect among the **1,360 matched enrollees**, excluding 16 of the original
# 1,376. Controls contribute once for each pair in which they appear. The estimates
# are close here, but the populations can differ in their response to treatment.
#
# ## 4. Uncertainty
#
# The point estimates above share one propensity fit. For the **IPW and AIPW
# intervals only**, resample patients with their covariates, enrollment and outcome
# together. IPW explicitly refits the propensity model in each draw. AIPW does so
# internally when we omit `ps`, and refits its two outcome models. Passing stored
# scores instead would hold the original propensity fit fixed. We use 100 draws
# for illustration and would increase that number for precise interval endpoints.

# %%
ci = {}
ci["IPW"] = doe.bootstrap_ci(
    lambda y, x, t: doe.ate_ipw(y, t, doe.propensity_scores(x, t)),
    readmitted, patients, program, n_boot=100, seed=1,
)
ci["AIPW"] = doe.bootstrap_ci(
    doe.ate_aipw, readmitted, patients, program, n_boot=100, seed=1,
)

fig, ax = plt.subplots(figsize=(7.5, 3.6))
labels = list(estimates.index)
ax.scatter(estimates.values, range(len(estimates)), s=70, zorder=3, c="C0")
for name, (lo, hi) in ci.items():
    k = labels.index(name)
    ax.hlines(k, lo, hi, color="C0", lw=3)
ax.axvline(truth, color="green", ls=":", label="true population average")
ax.axvline(0, color="red", ls="--")
ax.set_yticks(range(len(estimates)), labels)
ax.set_xlabel("Change in readmission probability")
ax.set_title("Effect estimates with 95% bootstrap intervals for IPW and AIPW")
ax.legend()
fig.tight_layout()
print({k: tuple(round(v, 3) for v in val) for k, val in ci.items()})

# %% [markdown]
# The naive estimate is on the wrong side of zero. The adjusted estimates cluster near the
# simulated population average of −0.049. The two 95 % intervals exclude zero and
# contain that value. The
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

did = doe.diff_in_diff(stores, "sales", "treated", "post")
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

trend = doe.fit(pre, "sales", "week + treated + week:treated")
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
did_fit = doe.fit(changes, "change", "treated")  # change in treated minus change in the rest
ci_did = doe.conf_int(did_fit).loc["treated"]
print(f"effect of the price cut: {did_fit.coefficients.loc['treated', 'estimate']:.2f} "
      f"(95% CI {ci_did['lower']:.2f} to {ci_did['upper']:.2f})")

# %% [markdown]
# The interval is comfortably above zero and contains the true effect of 6.
#
# ## 6. Voluntary tool adoption
#
# A team is considering making a tool available to everyone. Half of eligible
# users have high experience. Eight in ten experienced users adopt, compared
# with two in ten beginners. The gains are six and two units respectively.
# The population ATE is 0.5 × 6 + 0.5 × 2 = **4**. Bayes' rule gives a share
# of experienced users among adopters of 0.8, so the ATT is **5.2**.
#
# Eligibility, adoption and follow-up start on the same day. Conditioning on
# week-two output would use information produced after the decision.

# %%
from dataclasses import replace

protocol = doe.TargetTrial(
    eligibility="Active users eligible to adopt on launch day",
    baseline="2026-01-01", assignment="Voluntary adoption at launch",
    treatment="adopted", intervention="Adopt at launch", alternative="Wait four weeks",
    covariates=("experience",), post_treatment=("week_2",),
    follow_up="week 4", outcome="output", losses="Output unavailable at a visit",
    contrast="ATE",
)
users = doe.simulate_adoption(1000, seed=807)
study = doe.observational_report(users, protocol, seed=42, n_folds=5, threshold=3.5)
print(study.overlap.to_string(index=False))
print(study.diagnostics.to_string(index=False))
print(study.balance.to_string(index=False))
study.plot("IPW")
plt.show()

# %% [markdown]
# **Who contributes?** The same two scores occur in both groups. Many adopters
# can select the same control because ties go to the first control in input order.
# Even perfect mean balance can leave an effective control sample close to one.
# Check the reuse counts before interpreting any matching estimate.

# %%
adopters = doe.observational_report(users, replace(protocol, contrast="ATT"), seed=42)
cols = ["method", "population", "estimate", "lower", "upper"]
print(study.effects[cols].to_string(index=False))
print(adopters.effects[cols].to_string(index=False))
print(adopters.matching.to_string(index=False))
print(adopters.pairs.head().to_string(index=False))

# %% [markdown]
# Matching is reported separately. The ordinary bootstrap does not provide
# reliable fixed-neighbor intervals in general. With only two distinct scores
# even a very narrow caliper still yields ties. In the hospital data above the
# same choice of threshold excluded some enrollees.
#
# ### Lack of support and hidden motivation
#
# If every experienced user adopts and every beginner waits, the original
# comparison cannot be identified. Neither capping weights nor a fitted outcome
# curve can supply an observed counterfactual group. In a separate scenario,
# hidden motivation raises output by four and increases adoption probability
# by 0.15 above the stratum average. A user without motivation is 0.15 below it.
# Motivation is initially equally prevalent in both experience groups.
# Within each experience stratum its treated-minus-control prevalence gap
# is 0.46875. This predicts an upward bias of 4 × 0.46875 = 1.875.

# %%
unsupported = doe.observational_report(
    doe.simulate_adoption(scenario="no_support", seed=807), protocol
)
assert unsupported.effects.empty
print(unsupported.status, unsupported.notes)
hidden_study = doe.observational_report(
    doe.simulate_adoption(scenario="hidden", seed=807), protocol, threshold=5,
    hidden=[(.734375, .265625, 4), (.9, .1, 9)], trim=[.05, .25], weight_caps=[2, 5],
)
print(hidden_study.effects[cols].to_string(index=False))
print(hidden_study.sensitivity.to_string(index=False))

# %% [markdown]
# The first prevalence pair describes the equally standardized ATE population.
# The second is a stress test. Review the decision at five units and check
# whether even the sign can change. Capping a weight preserves the person.
# Removing a score tail changes the question.
#
# ### Missing outcomes and the decision
#
# We count unavailable measurements at each visit. The reference fills missing
# values from a baseline regression in each group. Next, suppose missing
# adopters produced six fewer units than predicted, or missing controls
# produced six more. These are assumptions about unseen output. No automatic
# interval is attached to single imputation.

# %%
loss_report = doe.observational_report(
    doe.simulate_adoption(scenario="missing", seed=807), protocol,
    visits={"week 2": "week_2"}, threshold=3.5,
    missing_deltas=[(-6, 0), (0, 6), (-25, 0)],
)
print(loss_report.losses.to_string(index=False))
print(loss_report.missing.to_string(index=False))
assert loss_report.missing.decision_changed.any()

# %% [markdown]
# ### Repeated sampling
#
# In 10,000 independent cohorts of 1,000 users per scenario, experience
# was drawn with probability one half. The simulation used seed 807 and
# two folds. With overlap, mean IPW estimates were 3.998 for ATE and
# 5.199 for ATT. Cross-fitted AIPW averaged 3.998. The respective 95%
# coverages were 94.71%, 94.90% and 94.67%. With motivation hidden,
# coverage was zero for all three. The no-support rule stopped every
# attempt in that scenario. The missing-data simulation uses complete
# cases under independent loss, separately from the stress tests above.
#
# The [validation table](../observational-validation.csv) records bias,
# coverage and effective sample size by arm. Regenerate it with
# `python -m tools.validate_observational --workers 4` from the repository.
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
# - IPW and AIPW estimate a reduction of about 5 percentage points across all
#   patients (95 % intervals roughly −8 to −2). The matched estimate is similar
#   for those enrollees with a nearby control.
# - The price cut raised sales by about 5.4 units per store-period (95 % interval roughly
#   3.7 to 7.2) according to difference-in-differences, with no pre-trend.
#
# ## What to do next
#
# 1. Make enrollment depend on a hidden variable too (add a term to `enroll_logit` that you
#    exclude from `patients`) and see how far the estimates drift from `truth`.
# 2. Remove `caliper=0.02` from `match_nearest`: how many pairs now have poor matches?
# 3. Make the treated stores' trend steeper (add `0.2 * week * treated`) and rerun the
#    parallel-trends check.
#
# A causal reading still requires consistency, no residual confounding under
# the adjustment and positivity. Observable balance alone cannot establish
# these conditions. See [Hernán and Robins](https://miguelhernan.org/whatifbook)
# for a deeper treatment.
