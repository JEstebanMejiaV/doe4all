# %% [markdown]
# # Case 5: Can we trust the gauge, and is the process capable?
#
# | | |
# | --- | --- |
# | **Industry** | Discrete manufacturing, quality engineering |
# | **Question** | Is a caliper good enough to measure a shaft? Given that, does the process meet its tolerance? |
# | **Methods** | Gauge R&R (crossed ANOVA), distinct categories, capability indices, individuals chart |
# | **Library functions** | `gauge_rr`, `capability`, `plots.interaction_plot` |
#
# ## Question
#
# Is the caliper good enough to measure a shaft, and does the process meet its tolerance?
#
# ## Why it matters
#
# A shaft diameter is specified as **10.00 ± 0.10 mm**. Operators measure parts with a
# digital caliper. Before anyone declares the process capable (or incapable) there are two
# questions, and they must be answered **in this order**:
#
# 1. **Is the measurement system good enough?** Every measurement is the true size plus
#    measurement error. If the error is large, the data say more about the gauge than
#    about the parts.
# 2. **Given a good gauge, is the process capable?** That is, does the natural spread
#    of the process fit comfortably inside the tolerance?
#
# Skipping the first question is a classic mistake: a noisy gauge inflates the apparent
# variation, so a capable process looks incapable, and engineers "fix" the process
# when the gauge was the problem.
#
# ### Key ideas
#
# - **Repeatability**: variation when the *same* operator measures the *same* part again
#   (the instrument's own noise).
# - **Reproducibility**: variation *between operators* measuring the same part.
# - **%StudyVar**: the share of the total spread caused by the gauge. Rule of thumb: under
#   10 % good, 10 to 30 % marginal, over 30 % unacceptable.
# - **ndc** (number of distinct categories): how many groups of parts the gauge can tell
#   apart. At least 5 is the usual requirement.
# - **Cp and Cpk**: capability against the tolerance. Cp ignores centering; Cpk includes
#   it. A common requirement is Cpk ≥ 1.33.

# %%
%matplotlib inline
%config InlineBackend.figure_format = "png"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import doe4all as doe
from doe4all import plots

plt.rcParams.update(
    {"figure.figsize": (7, 4), "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3}
)
pd.set_option("display.precision", 4)
rng = np.random.default_rng(31)

# %% [markdown]
# ## Data
#
# The measurements in this case are simulated so the known answer can be checked.
#
# ## Experiment
#
# ## 1. The gauge R&R study
#
# **Design of the study.** Choose 10 parts that span the real process variation (not 10
# nearly identical parts, or the part-to-part variation will look tiny), have 3 operators
# measure every part twice, in random order and without knowing which part is which. That
# gives 60 measurements.
#
# The data below are simulated: parts differ by about 0.045 mm, the operators have small
# personal biases, and the caliper repeats to about 0.004 mm.

# %%
parts, operators, repeats = 10, ["Juanito", "Peranito", "Sultanita"], 2
part_true = rng.normal(10.00, 0.045, parts)  # real part-to-part variation
operator_bias = dict(zip(operators, rng.normal(0, 0.003, 3)))

rows = [
    (p + 1, op, r + 1, part_true[p] + operator_bias[op] + rng.normal(0, 0.004))
    for p in range(parts)
    for op in operators
    for r in range(repeats)
]
study = pd.DataFrame(rows, columns=["part", "operator", "repeat", "diameter"])
study = study.sample(frac=1, random_state=1).reset_index(drop=True)  # random order
study.head(8)

# %% [markdown]
# Look at the raw data first. Each part has six measurements (3 operators × 2 repeats).
# If the gauge is good, the six dots of a part should be close together, and different
# parts should be far apart.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
colors = {"Juanito": "C0", "Peranito": "C1", "Sultanita": "C2"}
for op, grp in study.groupby("operator"):
    axes[0].scatter(grp["part"] + {"Juanito": -0.15, "Peranito": 0, "Sultanita": 0.15}[op], grp["diameter"],
                    c=colors[op], label=op, s=40, edgecolor="k", alpha=0.85)
axes[0].set_xticks(range(1, 11))
axes[0].set_xlabel("Part")
axes[0].set_ylabel("Diameter (mm)")
axes[0].set_title("Measurements by part and operator")
axes[0].legend()
plots.interaction_plot(study.assign(part=study["part"].map("{:02d}".format)), "diameter", "part", "operator", ax=axes[1])
axes[1].set_title("Operator averages per part")
fig.tight_layout()

# %% [markdown]
# **Left:** the vertical spread of each part (its six dots) is much smaller than the
# differences between parts, which is the sign of a good gauge. The dots of a given
# operator tend to sit slightly above or below the others, hinting at operator bias.
# **Right:** the operator lines are nearly parallel and close to each other; if they
# crossed wildly, operators would be measuring particular parts differently
# (an *interaction*).
#
# Now the formal analysis.

# %%
grr = doe.gauge_rr(study, "diameter", "part", "operator")
print(grr.summary())

# %% [markdown]
# **Reading the output**
#
# - **ANOVA table.** The `part` effect is huge (as it should be), the `operator` effect is
#   significant (operators differ), and the `part*operator` interaction is also
#   significant (p about 0.01). Because it is significant it is kept in the model; a
#   non-significant interaction would be pooled into the error.
# - **Variance components.** `Part-to-Part` should dominate (here 97 % of the variance).
#   Repeatability is small; reproducibility is slightly larger, so the main gauge problem
#   is the difference between operators, not the caliper's own noise.
# - **ndc = 8.** The gauge can distinguish about eight groups of parts. Good enough for
#   process monitoring.
#
# A chart makes the proportions obvious.

# %%
comp = grr.components.loc[["Total Gauge R&R", "Repeatability", "Reproducibility", "Part-to-Part"]]
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(comp))
ax.bar(x - 0.2, comp["pct_contribution"], width=0.4, label="% contribution (variance)")
ax.bar(x + 0.2, comp["pct_study_var"], width=0.4, label="% study variation (std. dev.)")
ax.axhline(10, color="green", ls="--", lw=1, label="10% (good)")
ax.axhline(30, color="red", ls="--", lw=1, label="30% (unacceptable)")
ax.set_xticks(x, comp.index)
ax.set_ylabel("%")
ax.set_title("Where does the variation come from?")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The two measures tell different stories for the gauge. **% contribution** (about 3 %)
# looks excellent because variances are squared. **% study variation** (about 17 %) is the
# one to compare with the 10 % / 30 % rules, because it is on the same scale as the
# tolerance. The gauge is in the **marginal zone**, and the larger share is
# reproducibility (14 %) rather than repeatability (9 %): the fix is not a better caliper
# but a common measuring procedure and a short training session.
#
# ## 2. Process capability
#
# With a gauge that is acceptable, measure 100 consecutive parts from production.

# %%
production = rng.normal(10.015, 0.021, 100)  # slightly off-center
lsl, usl = 9.90, 10.10
cap = doe.capability(production, lsl=lsl, usl=usl)
print(cap.summary())

# %% [markdown]
# - **Cp = 1.8** compares the tolerance width (0.20 mm) with the process spread: the
#   process is narrow enough.
# - **Cpk = 1.5** is lower because the mean (10.015 mm) is slightly off the middle of the
#   tolerance. Still above 1.33.
# - **Pp, Ppk** use the *overall* standard deviation (including any drift), **Cp, Cpk** the
#   *within-subgroup* one. If they differ a lot, the process is drifting between
#   subgroups.
# - **Expected PPM** (about 14 parts per million) is the predicted share outside the
#   specification, assuming normality.
#
# ### Picture it

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
ax = axes[0]
ax.hist(production, bins=18, density=True, alpha=0.6, edgecolor="k")
grid = np.linspace(9.88, 10.12, 300)
ax.plot(grid, stats.norm.pdf(grid, production.mean(), production.std(ddof=1)), "C1", lw=2)
ax.axvline(lsl, color="red", ls="--")
ax.axvline(usl, color="red", ls="--", label="specification limits")
ax.axvline(10.00, color="green", ls=":", label="target")
ax.set_xlabel("Diameter (mm)")
ax.set_title("Distribution against the tolerance")
ax.legend(fontsize=8)

ax = axes[1]
mr = np.abs(np.diff(production)).mean()
center = production.mean()
ucl, lcl = center + 2.66 * mr, center - 2.66 * mr  # individuals chart limits
ax.plot(production, "o-", ms=3, lw=0.8)
ax.axhline(center, color="green")
ax.axhline(ucl, color="red", ls="--", label="control limits")
ax.axhline(lcl, color="red", ls="--")
ax.axhline(usl, color="k", ls=":", label="specification")
ax.axhline(lsl, color="k", ls=":")
ax.set_xlabel("Part number (time order)")
ax.set_ylabel("Diameter (mm)")
ax.set_title("Individuals chart: is the process stable?")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()

# %% [markdown]
# **Left:** the bell fits well inside the red limits, but it leans a little to the right of
# the target. **Right:** a capability index is only meaningful if the process is *stable*.
# The individuals chart shows the points wandering randomly between the control limits,
# with no trend or shift, which supports using the indices. (Control limits come from the
# process itself; specification limits come from the customer: do not confuse them.)
#
# What would centering gain?

# %%
centered = production - production.mean() + 10.00
print("Cpk now     :", round(cap.cpk, 2))
print("Cpk centered:", round(doe.capability(centered, lsl, usl).cpk, 2))

# %% [markdown]
# Centering the process (moving the mean to 10.00) would raise Cpk to match Cp, about
# 1.8. That is a cheap improvement: adjust the machine offset rather than reduce
# variation.
#
# ## 3. Separating the process from the gauge
#
# The measured variation is the process variation *plus* the gauge variation. Subtracting
# the gauge variance from the study gives the variation of the process itself.

# %%
gauge_variance = grr.components.loc["Total Gauge R&R", "variance"]
observed_variance = production.var(ddof=1)
process_sigma = np.sqrt(max(observed_variance - gauge_variance, 0.0))
pp_measured = cap.pp
pp_true = (usl - lsl) / (6 * process_sigma)

print(f"observed sigma  : {np.sqrt(observed_variance):.4f} mm")
print(f"gauge sigma     : {np.sqrt(gauge_variance):.4f} mm")
print(f"process sigma   : {process_sigma:.4f} mm")
print(f"Pp as measured  : {pp_measured:.2f}")
print(f"Pp of the process alone: {pp_true:.2f}")

# %% [markdown]
# With a good gauge the correction is small (the process alone looks slightly better than
# measured). If the gauge had consumed 40 % of the spread, the "capability" you computed
# would have been wrong for a reason that has nothing to do with the process.
#
# ## Pitfalls to avoid
#
# - **Studying capability before the gauge.** Fix the measurement first.
# - **Choosing parts at random from a narrow process.** The study needs parts that span the
#   whole process range, or %StudyVar is overestimated.
# - **Letting operators see the part number.** They remember previous results.
# - **Computing Cpk on an unstable process.** Check the individuals chart first.
# - **Mixing up control limits and specification limits.**
#
# ## Answer
#
# - The caliper is in the marginal zone (17 % of study variation, ndc 8). Most of the
#   gauge variation is between operators: standardize the procedure.
# - The process is capable (Cp 1.8, Cpk 1.5, about 14 PPM expected) and stable.
# - Centering the process to 10.00 mm would raise Cpk to about 1.8.
#
# ## What to do next
#
# 1. Increase the repeatability noise from 0.004 to 0.015. How do %StudyVar and ndc change?
# 2. Set `operator_bias` to zero: does the `operator` ANOVA effect disappear?
# 3. Use `doe.capability(production, lsl, usl, subgroup_size=5)` and compare Cp with the
#    individual-values version.
