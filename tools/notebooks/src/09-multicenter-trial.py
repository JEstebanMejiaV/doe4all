# %% [markdown]
# # Case 9: A multicenter trial with a baseline measurement
#
# | | |
# | --- | --- |
# | **Industry** | Clinical research, pharmaceutical development |
# | **Question** | Do two drugs lower systolic blood pressure more than the control, once baseline and clinic are accounted for? |
# | **Methods** | Sample size, unadjusted ANOVA, ANCOVA, test of equal slopes, adjusted means, mixed model with clinic as random effect |
# | **Library functions** | `sample_size_anova`, `anova`, `ancova`, `homogeneity_of_slopes`, `adjusted_means`, `mixed_model` |
#
# ## Question
#
# Do the drugs lower blood pressure more than the control after accounting for baseline and clinic?
#
# ## Why it matters
#
# A blood pressure trial compares a **control** and two drugs. 120 patients are recruited
# in six clinics. Systolic pressure is measured at the start (the **baseline**) and after
# eight weeks, and the outcome is the *change*. Two features of the design need care:
#
# 1. **Regression to the mean.** Patients with a high baseline tend to fall more, even
#    without treatment, simply because extreme values partly reflect chance. If the arms
#    happen to differ in baseline, the raw change is biased. Using the baseline as a
#    **covariate** (ANCOVA) corrects for this *and* removes variation, so the comparison
#    is more precise.
# 2. **Clustering by clinic.** Patients in the same clinic share staff, equipment and local
#    population, so they resemble each other more than patients from different clinics. A
#    **mixed model** treats the clinic as a random effect so that standard errors are not
#    overstated.
#
# The data are simulated with a known truth: a drug effect of −6 and −9 mmHg relative to the
# control, a baseline slope of −0.35, clinic effects with standard deviation 2.5 and
# patient noise with standard deviation 8.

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
rng = np.random.default_rng(99)

# %% [markdown]
# ## Data
#
# The measurements in this case are simulated so the known answer can be checked.
#
# ## Experiment
#
# ## 1. Plan the size
#
# Say the three arms differ in mean change by about 4 mmHg (standard deviation of the arm
# means) against a patient-to-patient standard deviation of 8 after adjusting for the
# baseline. **Cohen's f** is the ratio.

# %%
f = 4.0 / 8.0
per_arm = doe.sample_size_anova(effect_size=f, k=3, alpha=0.05, power=0.80)
print(f"effect size f = {f:.2f}: {per_arm} patients per arm for 80% power")

# %% [markdown]
# Only 14 patients per arm are needed for this effect size, but trials plan for **dropouts**,
# for **subgroup analyses** and for smaller true effects. Forty per arm (120 in all) is a
# comfortable choice and leaves room for losses.
#
# ## 2. The data
#
# Arms are named so that the control sorts first alphabetically, which makes it the
# reference level in every model (coefficients are differences from the first level).

# %%
arms = ["control", "drug_a", "drug_b"]
n = 120
trial = pd.DataFrame(
    {
        "arm": np.repeat(arms, 40),
        "site": rng.choice([f"clinic_{i}" for i in range(1, 7)], n),
        "baseline": rng.normal(152, 12, n),
    }
)
site_effect = {s: rng.normal(0, 2.5) for s in trial["site"].unique()}
arm_effect = {"control": -3.0, "drug_a": -9.0, "drug_b": -12.0}
trial["change"] = (
    trial["arm"].map(arm_effect)
    - 0.35 * (trial["baseline"] - 152)  # regression to the mean
    + trial["site"].map(site_effect)
    + rng.normal(0, 8, n)
)
trial.head()

# %%
summary = trial.groupby("arm")[["baseline", "change"]].agg(["mean", "std"]).round(1)
summary

# %% [markdown]
# The arms have similar baselines on average (about 149 to 154), but not identical: drug B
# happens to start a bit higher. The mean changes are −4 (control), −8 (drug A) and −15
# (drug B).

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
colors = {"control": "C0", "drug_a": "C1", "drug_b": "C2"}
for arm, grp in trial.groupby("arm"):
    axes[0].scatter(grp["baseline"], grp["change"], c=colors[arm], label=arm, s=25, alpha=0.7)
axes[0].set_xlabel("Baseline systolic pressure (mmHg)")
axes[0].set_ylabel("Change after 8 weeks (mmHg)")
axes[0].set_title("Higher baseline, bigger drop")
axes[0].legend()
axes[1].boxplot([trial.loc[trial["arm"] == a, "change"] for a in arms], tick_labels=arms)
axes[1].set_ylabel("Change after 8 weeks (mmHg)")
axes[1].set_title("Change by arm, ignoring baseline")
fig.tight_layout()

# %% [markdown]
# **Left:** the downward slope is regression to the mean (and the loss of pressure of those
# with high baselines): a patient who starts 20 mmHg higher drops about 7 mmHg more.
# That relationship has nothing to do with the drugs, but it adds noise to the comparison.
# **Right:** if we ignore the baseline, drug B looks best, with a wide overlap between arms.
#
# ## 3. Unadjusted analysis (the baseline is ignored)

# %%
unadjusted = doe.anova(trial, "change", ["arm"])
print(doe.summary(unadjusted))

# %% [markdown]
# The arm effect is significant, but look at the residual mean square (about 96): this is
# the noise the arm effect has to be tested against, and it includes the variation caused by
# the baseline.
#
# ## 4. Adjust for the baseline (ANCOVA)
#
# ANCOVA adds the baseline as a covariate. The arm effect is then the difference between
# arms *at the same baseline*.

# %%
adjusted = doe.ancova(trial, "change", ["arm"], ["baseline"])
print(doe.summary(adjusted))

# %% [markdown]
# Compare the two tables:
#
# - The `baseline` row is highly significant: the covariate explains a real share of the
#   variation.
# - The **residual mean square falls** from about 96 to about 83. A smaller error means
#   the arm effect is tested with more precision: the same patients give stronger evidence.
#
# The two analyses give similar conclusions here because the baselines are balanced
# between arms; when they are not (by chance), ANCOVA also removes the bias.
#
# ### The key assumption: equal slopes
#
# ANCOVA assumes that the baseline relationship is the same in every arm. If a drug only
# works in the most hypertensive patients, the slopes differ and a single adjusted effect
# is misleading. Test it with the arm-by-baseline interaction:

# %%
doe.homogeneity_of_slopes(trial, "change", "arm", "baseline")

# %% [markdown]
# A large p-value (about 0.65) gives no evidence against equal slopes: the common-slope
# ANCOVA is appropriate. A small p-value would mean the drug effect depends on the baseline,
# and you would report effects at several baseline values instead of one number.
#
# The picture shows parallel lines, one per arm:

# %%
fit_common = doe.fit(trial, "change", "arm + baseline")
grid = np.linspace(trial["baseline"].min(), trial["baseline"].max(), 40)
curves = pd.concat([pd.DataFrame({"arm": a, "baseline": grid}) for a in arms], ignore_index=True)
curves["fitted"] = doe.predict(fit_common, curves)

fig, ax = plt.subplots(figsize=(7.5, 4.4))
for arm, grp in trial.groupby("arm"):
    ax.scatter(grp["baseline"], grp["change"], c=colors[arm], s=20, alpha=0.5)
    c = curves[curves["arm"] == arm]
    ax.plot(c["baseline"], c["fitted"], c=colors[arm], lw=2.5, label=arm)
ax.set_xlabel("Baseline systolic pressure (mmHg)")
ax.set_ylabel("Change after 8 weeks (mmHg)")
ax.set_title("ANCOVA: parallel lines, vertical gaps are the drug effects")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The vertical distance between the lines is the effect of each drug relative to the
# control, at any baseline. Parallel lines are the equal-slope assumption made visible.
#
# ### Adjusted means
#
# Adjusted means compare the arms at the same, average baseline (what the arms would have
# looked like if all patients had started equal).

# %%
adj = doe.adjusted_means(trial, "change", "arm", "baseline")
raw = trial.groupby("arm")["change"].agg(["mean", "sem"]).reset_index()
comparison = adj.merge(raw, on="arm").rename(
    columns={"adjusted_mean": "adjusted", "std_error": "se adj", "mean": "raw mean", "sem": "se raw"}
)
comparison.round(2)

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(3)
ax.errorbar(x - 0.1, comparison["raw mean"], yerr=1.96 * comparison["se raw"], fmt="o", capsize=5,
            label="raw mean (ignores baseline)")
ax.errorbar(x + 0.1, comparison["adjusted"], yerr=1.96 * comparison["se adj"], fmt="s", capsize=5,
            label="adjusted for baseline")
ax.set_xticks(x, comparison["arm"])
ax.set_ylabel("Mean change (mmHg), 95% CI")
ax.set_title("Raw versus adjusted mean change")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The adjusted means shift in the direction that compensates for the baseline
# differences: drug B started higher than the others, so part of its large drop was
# regression to the mean, and its adjusted mean is smaller (-14.1 instead of -14.8);
# drug A started lower, so its adjusted drop is larger (-8.7 instead of -7.9). The
# standard errors of the adjusted means are all about 1.45 because they use the common
# residual standard deviation instead of each arm's own. The adjusted comparison is the
# fairer one.
#
# ## 5. Account for the clinic
#
# Patients cluster in clinics. A **mixed model** with a random intercept for each clinic
# keeps the baseline adjustment and gives honest standard errors.

# %%
mixed = doe.mixed_model(trial, "change", "arm + baseline", random=["site"])
print(mixed.summary())

# %% [markdown]
# **Reading the output**
#
# - `arm[drug_a]` and `arm[drug_b]` are the mean change **relative to the control**, after
#   adjusting for baseline and clinic: about −4 and −10 mmHg here.
# - `baseline` is the slope (about −0.28 mmHg per mmHg).
# - **Variance components.** The clinic variance (about 6.6) is small compared with the
#   patient-level residual (about 78): roughly 8 % of the variation lies between clinics.
#   If it were close to zero the clinic could be dropped; if it were large, ignoring it would
#   have made the standard errors too small.
#
# ### Effects with intervals

# %%
effects = mixed.fixed_effects.loc[["arm[drug_a]", "arm[drug_b]"]]
low = effects["estimate"] - 1.96 * effects["std_error"]
high = effects["estimate"] + 1.96 * effects["std_error"]

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
y = np.arange(2)
axes[0].errorbar(effects["estimate"], y, xerr=[effects["estimate"] - low, high - effects["estimate"]],
                 fmt="o", capsize=6)
axes[0].axvline(0, color="red", ls="--")
axes[0].set_yticks(y, ["drug A", "drug B"])
axes[0].set_xlabel("Change versus control (mmHg), 95% CI")
axes[0].set_title("Drug effects from the mixed model")
trial["residual"] = trial["change"] - doe.predict(fit_common, trial)
site_means = trial.groupby("site")["residual"].agg(["mean", "sem"]).sort_index()
axes[1].errorbar(site_means["mean"], np.arange(6), xerr=1.96 * site_means["sem"], fmt="o", capsize=4)
axes[1].axvline(0, color="k", ls="--")
axes[1].set_yticks(np.arange(6), site_means.index)
axes[1].set_xlabel("Average residual (mmHg)")
axes[1].set_title("Clinic-to-clinic differences")
fig.tight_layout()
pd.DataFrame({"effect": effects["estimate"], "low": low, "high": high}).round(1)

# %% [markdown]
# **Left:** both drugs reduce blood pressure more than the control; drug B's effect (about
# −10 mmHg) is larger than drug A's (about −4), whose interval almost reaches zero. **Right:**
# clinics differ by a few mmHg around the model's prediction, which is the random clinic
# effect.
#
# The clinical question is *how many mmHg* the drug lowers pressure, not only whether the
# p-value is small, so the intervals belong in the report. If you also compare the two
# drugs with each other, correct the p-values for the number of comparisons
# (`doe.adjust_pvalues`).
#
# ## Pitfalls to avoid
#
# - **Analyzing the change score without adjusting for baseline.** It wastes precision, and
#   it is biased when baselines differ.
# - **Adjusting for a covariate measured after randomization.** Only use pre-treatment
#   variables.
# - **Not testing equal slopes.** If a drug works only for some patients, a single effect
#   hides it.
# - **Ignoring clustering.** Patients in the same clinic are not independent.
# - **Choosing the analysis after seeing the results.** Pre-specify the model.
#
# ## Answer
#
# - The analysis is a mixed model for the change in systolic pressure with baseline as
#   covariate and clinic as a random effect (slopes were equal across arms, p about 0.65).
# - Drug A lowers pressure by about 4 mmHg more than the control and drug B by about 10
#   mmHg, adjusted for baseline and clinic.
# - Clinic-to-clinic variation is small (about 8 % of total variance) but not zero.
#
# ## What to do next
#
# 1. Make drug B work only for high baselines by adding `- 0.2 * (baseline - 152)` to its
#    effect, then rerun `homogeneity_of_slopes`.
# 2. Increase the clinic standard deviation from 2.5 to 8 and compare the variance
#    components.
# 3. Compare the standard error of the drug effects in the mixed model with the plain
#    `ancova`: which is larger, and why?
