# %% [markdown]
# # Case 6: An online A/B test, from sample size to decision
#
# | | |
# | --- | --- |
# | **Industry** | E-commerce, product analytics |
# | **Question** | Do two new checkout pages convert better than the current one, and for whom? |
# | **Methods** | Power by simulation, binomial GLM, multiple-comparison correction, interaction (heterogeneous effect) test, fixed-horizon A/B analysis, precision adjustment, scheduled monitoring and Bayesian decision-making |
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

import doe4all as doe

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
# ## 1. A two-page example of power by simulation
#
# Start with one control and **one** variant. We simulate conversion rates of 4.0 %
# and 4.4 % and use a two-sided chi-square test at 5 %, pooling all devices.
# `doe.simulate_power` takes a function that simulates one study and returns its p-value.
# This example illustrates the method. The actual three-page experiment below has
# a different decision rule and needs a separate calculation.

# %%
baseline, lift = 0.040, 0.004


def one_test(rng, n):
    control = rng.binomial(n, baseline)
    variant = rng.binomial(n, baseline + lift)
    table = [[control, n - control], [variant, n - variant]]
    return stats.chi2_contingency(table, correction=False)[1]  # p-value


sizes = [10_000, 20_000, 30_000, 40_000, 50_000, 60_000]
results = [doe.simulate_power(lambda g, n=n: one_test(g, n), n_sim=400, seed=1) for n in sizes]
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
ax.set_title("Two pages, one chi-square test (400 simulations per point)")
ax.legend()
fig.tight_layout()

# %% [markdown]
# Each point is the share of 400 simulated tests that detected the lift, with a 95 %
# interval for that estimate. With 40,000 visitors per arm, the **two-page** estimate
# is about 81.5 % (95 % Wilson interval 77.4 % to 85.0 %).
#
# ## 2. Check the decision rule for three pages
#
# Suppose the available traffic is **40,000 visitors per page** over four weeks.
# Randomize each visitor once. Keep separate counts by variant, device and week
# (24 cells). Fit a binomial model adjusting for device and apply Holm at 5 % to
# the two two-sided comparisons against A. Use the same analysis in the simulations
# and the experiment. The interaction check is exploratory.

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
terms = ["variant[B_page]", "variant[C_page]"]


def generate_counts(g, rates):
    data = cells[["variant", "device", "week", "visitors"]].copy()
    data["conversions"] = [
        g.binomial(int(n), rates[(v, dev)])
        for v, dev, n in zip(data["variant"], data["device"], data["visitors"])
    ]
    data["rate"] = data["conversions"] / data["visitors"]
    return data


def analyze(data):
    fit = doe.glm(data, "rate", "variant + device", family="binomial", weights="visitors")
    if not fit.converged:
        raise ValueError("The device-adjusted model did not converge")
    raw = fit.coefficients.loc[terms, "p_value"].to_numpy()
    return fit, doe.adjust_pvalues(raw, method="holm")


null = {(v, dev): true_rate[("A_control", dev)] for v in variants for dev in devices}
lift_b = {key: rate + (lift if key[0] == "B_page" else 0) for key, rate in null.items()}
n_sim = 2_000
rows = []
for scenario, rates in [("All equal", null), ("B +0.4 pp only", lift_b), ("Case rates", true_rate)]:
    g = np.random.default_rng(42)
    rejected = np.array([analyze(generate_counts(g, rates))[1] <= 0.05 for _ in range(n_sim)])
    outcomes = {"Any false positive": rejected.any(axis=1)} if scenario == "All equal" else {
        "B vs A": rejected[:, 0], "C vs A": rejected[:, 1]
    }
    for comparison, flags in outcomes.items():
        count = int(flags.sum())
        ci = stats.binomtest(count, n_sim).proportion_ci(method="wilson")
        rows.append([scenario, comparison, count, n_sim, count / n_sim, ci.low, ci.high])
pd.DataFrame(rows, columns=["scenario", "rejection", "count", "studies", "rate", "low", "high"])

# %% [markdown]
# The first row estimates the chance of at least one false positive when all three
# pages are identical. The other rows give per-comparison rejection rates. With only
# B improved by 0.4 points, the chance of detecting B is about 72 %. At the case
# rates the mean lifts are 0.37 and 0.28 points, and detection rates are about 67 %
# for B and 49 % for C. The Wilson intervals describe simulation error.
#
# The traffic budget falls short of 80 % power for either case comparison. If that
# target is required, repeat this three-page calculation with larger allocations
# before launching. Here we keep the budget fixed and analyze one simulated trial.

# %%
cells = generate_counts(rng, true_rate)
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
model, adjusted = analyze(cells)
print(model.summary())

# %% [markdown]
# The coefficients are **log odds ratios**. Exponentiating gives odds ratios: a value of
# 1.10 means the odds of buying are 10 % higher than with the control.

# %%
est = model.coefficients
rows = []
for name in terms:
    b, se = est.loc[name, "estimate"], est.loc[name, "std_error"]
    rows.append((name, np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), est.loc[name, "p_value"]))
odds = pd.DataFrame(rows, columns=["variant", "odds ratio", "low", "high", "raw p"]).set_index("variant")
odds["Holm p"] = adjusted
odds

# %%
fig, ax = plt.subplots(figsize=(6.5, 2.8))
y = np.arange(len(odds))
ax.errorbar(odds["odds ratio"], y,
            xerr=[odds["odds ratio"] - odds["low"], odds["high"] - odds["odds ratio"]],
            fmt="o", capsize=5)
ax.axvline(1, color="red", ls="--")
ax.set_yticks(y, [i.replace("variant[", "").replace("]", "") for i in odds.index])
ax.set_xlabel("Odds ratio versus control (individual 95% CI)")
ax.set_title("Device-adjusted estimates from the additive model")
fig.tight_layout()

# %% [markdown]
# Both individual intervals lie above 1. For the joint decision use the Holm-adjusted
# p-values in the last column. Both are below 0.05 in this simulated trial. The model
# assumes a common odds ratio across devices for each comparison.
#
# ## 4. Does the effect depend on the device?
#
# Averages can mislead. Compare the additive model with one that lets each variant behave
# differently on each device, using a deviance (likelihood-ratio) test.

# %%
full = doe.glm(cells, "rate", "variant * device", family="binomial", weights="visitors")
if not full.converged:
    raise ValueError("The interaction model did not converge")
doe.compare_glm(model, full)

# %% [markdown]
# The global test (p about 0.01) suggests that at least one odds ratio varies by
# device. Look at the observed rates to see which comparisons merit follow-up.

# %%
by_device = cells.groupby(["device", "variant"])[["conversions", "visitors"]].sum()
by_device["rate"] = by_device["conversions"] / by_device["visitors"]
by_device.round(4)

# %% [markdown]
# On mobile all three observed rates are about 3.5 to 3.7 %. On desktop the control
# converts at 4.75 %, B at 5.5 % and C at 6.0 %. The global test cannot establish
# C's superiority over B on desktop or equivalence on mobile. A rollout by device
# needs planned within-device comparisons, multiplicity control and a practical
# margin for any equivalence claim.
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
# - **Ignoring multiple variants.** Correct the p-values (`doe.adjust_pvalues`).
# - **Reporting only the average.** Segment effects can reverse the conclusion.
# - **Naming the control so it is not the reference level.** The coefficients would compare
#   against the wrong baseline.
# - **Only p-values.** Present the odds ratio or the difference in rates with an interval.
#
# ## Answer
#
# - At 40,000 visitors per page, the two-page illustration reached about 80 % power.
#   The three-page analysis detected fewer than 80 % of the simulated improvements.
# - Both comparisons with A passed Holm in this trial (additive-model odds ratios
#   about 1.10 and 1.14). The interaction makes a common effect questionable.
# - C had the highest observed desktop rate. Confirm the segment contrasts in a
#   planned follow-up before recommending any device-specific rollout.
#
# ## What to do next
#
# 1. Change `lift` to 0.002 and find the sample size that reaches 80 % power.
# 2. Increase `per_day` or reduce `days` in the peeking experiment. Does peeking still hurt?
# 3. Add a third device (`"tablet"`) to the data and see how the interaction test changes.
#
# ## 6. Use the fixed-horizon A/B interface
#
# The same product question can now be represented as a separate protocol. Planning,
# assignment, audit and analysis are independent steps, and no traffic-distribution
# service is required. The primary metric keeps the sizing MDE (+0.4 percentage points)
# separate from the +0.2 point benefit required by the product decision.
# %%
ab_metric = doe.MetricSpec(
    "purchase",
    kind="conversion",
    response="outcome",
    direction="higher",
    window_days=7,
    minimum_benefit=0.002,
)
ab_plan = doe.plan_ab_test(
    ["A_control", "B_page", "C_page"],
    control="A_control",
    baseline_rate=0.04,
    minimum_detectable_effect=0.004,
    power=0.80,
    alpha=0.05,
    metrics=[ab_metric],
    eligible_traffic_per_day=40_000,
    observation_window_days=7,
)
assigned = doe.assign_variants(1_200, plan=ab_plan, seed=2024)
rates = {"A_control": 0.040, "B_page": 0.044, "C_page": 0.040}
assigned["outcome"] = [rng.random() < rates[variant] for variant in assigned["variant"]]
aa_frame = assigned[["variant"]].copy()
aa_frame["outcome"] = rng.random(len(aa_frame)) < 0.04
print(ab_plan.sample_size_per_variant, ab_plan.duration_days)
print(doe.aa_test(aa_frame))
ab_audit = doe.audit_ab_test(assigned, ab_plan)
ab_result = doe.analyze_ab_test(assigned, ab_plan, audit=ab_audit)
print(ab_audit.status)
print(ab_result.contrasts[["treatment", "estimate", "lower", "upper", "p_adjusted"]])
print(ab_result.decision, ab_result.recommendation)
# %% [markdown]
# This interface makes the closeout checks explicit. The SRM audit compares observed
# assignment counts with the planned allocation. The analysis uses original assignment,
# reports absolute conversion differences and score intervals, and adjusts the two
# control contrasts with Holm. To claim that B beats C, add that contrast to
# `prespecified_contrasts` before the test. Segment cuts remain exploratory unless they
# are included in the plan. A real launch should also record exposure, outcome windows,
# pending users and crossovers as separate columns.

# %% [markdown]
# ## 7. Precision adjustment with pre-treatment history
#
# A valid pre-treatment measurement can reduce noise without changing the original
# assignment comparison. The adjustment is optional: it must not be used to rescue a
# post-treatment variable, and it should report the observed variance change rather than
# promise an improvement. These three small cases use the same assignment and outcome
# structure as the reference tests: history is informative, irrelevant, or missing for
# one unit in each arm.

# %%
def precision_case(kind):
    history = np.tile(np.array([-3.0, -1.0, 1.0, 3.0]), 3)
    residual = np.tile(np.array([0.0, 1.0, -1.0, 0.0]), 3)
    if kind == "informative":
        control_outcome = 0.75 * history + residual
        treatment_outcome = control_outcome + 2.0
    elif kind == "irrelevant":
        outcome = np.tile(np.array([0.0, 1.0, 1.0, 0.0]), 3)
        control_outcome = outcome
        treatment_outcome = outcome + 2.0
    elif kind == "missing":
        control_outcome = 0.75 * history + residual
        treatment_outcome = control_outcome + 2.0
    else:
        raise ValueError(f"unknown precision case: {kind}")

    frame = pd.DataFrame(
        {
            "unit_id": [f"control-{i}" for i in range(12)]
            + [f"new-{i}" for i in range(12)],
            "variant": ["control"] * 12 + ["new"] * 12,
            "history": np.concatenate([history, history]),
            "outcome": np.concatenate([control_outcome, treatment_outcome]),
        }
    )
    if kind == "missing":
        frame.loc[[0, 12], "history"] = np.nan
    return frame


precision_results = {}
precision_rows = []
for case_name in ["informative", "irrelevant", "missing"]:
    result = doe.precision_adjust(
        precision_case(case_name),
        response="outcome",
        treatment="variant",
        history="history",
        unit="unit_id",
        missing="exclude",
    )
    precision_results[case_name] = result
    effect = result.effects.iloc[0]
    precision_rows.append(
        {
            "case": case_name,
            "correlation": result.correlation,
            "raw effect": effect["raw_effect"],
            "adjusted effect": effect["adjusted_effect"],
            "raw interval covers 2": effect["raw_lower"] <= 2 <= effect["raw_upper"],
            "adjusted interval covers 2": effect["adjusted_lower"] <= 2 <= effect["adjusted_upper"],
            "raw variance": effect["raw_variance"],
            "adjusted variance": effect["adjusted_variance"],
            "variance ratio": effect["observed_variance_ratio"],
            "missing history units": int(result.missing_counts["missing_history_units"].sum()),
            "variance reduction observed": bool(effect["variance_reduction_observed"]),
            "status": result.status,
        }
    )
precision_summary = pd.DataFrame(precision_rows).set_index("case")
precision_summary.round(4)

# %% [markdown]
# The raw and adjusted effects remain the same two-unit assignment contrast. Informative
# history reduces the observed variance in this constructed example; irrelevant history
# does not, and the result says so. Missing history is counted by variant and excluded
# from the adjusted estimate instead of being imputed. The interval-coverage columns
# check the known effect of two units.

# %%
post_treatment = precision_case("informative").assign(
    assigned_at=pd.Timestamp("2024-01-01"),
    history_at=pd.Timestamp("2024-01-02"),
)
try:
    doe.precision_adjust(
        post_treatment,
        response="outcome",
        treatment="variant",
        history="history",
        unit="unit_id",
        history_time_columns={"history": "history_at"},
        assignment_time_column="assigned_at",
        metric_name="outcome",
    )
except doe.PostTreatmentCovariateError as error:
    print("Rejected post-treatment history:", error)

# %% [markdown]
# ## 8. Planned monitoring at scheduled looks
#
# A sequential test may inspect results only at its declared information fractions. The
# plan below has looks at 50%, 75% and 100% of a maximum of 1,000 assignment units. Its
# cumulative alpha spending and O'Brien--Fleming-type boundaries are fixed before data
# review. The final look remains a closeout, not a license to add unscheduled queries.

# %%
monitoring_protocol = doe.SequentialProtocol(
    variants=("control", "new"),
    control="control",
    allocation={"control": 0.5, "new": 0.5},
    assignment_unit="unit_id",
    analysis_unit="unit_id",
    option="monitoring",
    review_schedule=(0.50, 0.75, 1.00),
    primary_metric=doe.MetricSpec(
        "conversion", kind="conversion", response="converted", minimum_benefit=0.002
    ),
)
monitoring_plan = doe.plan_monitoring(
    monitoring_protocol,
    maximum_sample_size=1_000,
)
monitoring_plan_table = pd.DataFrame(
    {
        "information fraction": monitoring_plan.review_schedule,
        "target units": monitoring_plan.sample_sizes,
        "cumulative alpha": monitoring_plan.alpha_spending,
        "boundary": monitoring_plan.boundaries,
    }
)
monitoring_plan_table.round(6)

# %%
boundary_audit = doe.check_monitoring_boundaries(monitoring_plan)
print(
    "Independent boundary check:",
    boundary_audit.matches,
    "maximum absolute difference:",
    boundary_audit.max_absolute_difference,
)
try:
    monitoring_plan.validate_look(0.60)
except ValueError as error:
    print("Rejected unscheduled confirmatory look:", error)

# %%
# A zero-rate cumulative table makes the state transitions easy to inspect: no look
# crosses a benefit or harm boundary, so the planned final look completes the test.
monitoring_data = pd.DataFrame(
    {
        "unit_id": [f"monitor-{i:04d}" for i in range(1_001)],
        "variant": np.tile(["control", "new"], 501)[:1_001],
        "converted": np.zeros(1_001, dtype=int),
    }
)
first_look = doe.update_monitoring(
    monitoring_plan, monitoring_data, information_fraction=0.50
)
saved_state = doe.MonitoringState.from_json(first_look.state.to_json())
second_look = doe.update_monitoring(
    monitoring_plan,
    monitoring_data,
    information_fraction=0.75,
    state=saved_state,
)
final_look = doe.update_monitoring(
    monitoring_plan,
    monitoring_data,
    information_fraction=1.00,
    state=second_look.state,
)
monitoring_looks = pd.DataFrame(
    [
        {
            "look": result.information_fraction,
            "sample size": result.sample_size,
            "estimate": result.estimate,
            "boundary": result.boundary,
            "boundary crossed": result.boundary_crossed,
            "decision": result.decision,
            "stopping time": result.stopping_time,
        }
        for result in [first_look, second_look, final_look]
    ]
)
monitoring_looks.round(6)

# %% [markdown]
# The saved state preserves the schedule, alpha spending, boundary history and accepted
# looks when resumed. In production, the outcomes would be cumulative assignment-unit
# records rather than this all-zero demonstration. The result still records the
# stopping-compatible interval at every accepted look.

# %%
aa_reference = doe.simulate_aa_monitoring()
aa_reference_table = pd.DataFrame(
    {
        "rule": ["one final query", "naive first-significant peek"],
        "false-positive rate": [
            aa_reference.fixed_closeout_rate,
            aa_reference.naive_peeking_rate,
        ],
        "simulation SE": [
            aa_reference.fixed_closeout_standard_error,
            aa_reference.naive_peeking_standard_error,
        ],
        "95% simulation interval": [
            aa_reference.fixed_closeout_interval,
            aa_reference.naive_peeking_interval,
        ],
    }
)
assert 0.02 <= aa_reference.fixed_closeout_rate <= 0.08
assert 0.15 <= aa_reference.naive_peeking_rate <= 0.30
aa_reference_table.round(6)

# %% [markdown]
# The stored A/A reference remains 4.7% for one final query and 22.4% for the invalid
# first-significant stopping rule. The intervals and standard errors describe Monte
# Carlo uncertainty, not uncertainty from a single experiment. The large gap is why
# scheduled boundaries are required for a confirmatory monitoring claim.

# %% [markdown]
# ## 9. Bayesian conversion decisions
#
# A beta-binomial analysis states a different quantity from a p-value: the posterior
# probability that the new page beats the control by at least the practical threshold.
# Priors, observed assignment-unit successes and trials, credible intervals, expected
# losses and the decision rule are explicit. Changing the prior changes the sensitivity
# table only; it does not rewrite the observed counts.

# %%
def conversion_case(control_successes, control_trials, new_successes, new_trials):
    rows = []
    for variant, successes, trials in [
        ("control", control_successes, control_trials),
        ("new", new_successes, new_trials),
    ]:
        rows.extend(
            {
                "unit_id": f"{variant}-{i}",
                "variant": variant,
                "converted": int(i < successes),
            }
            for i in range(trials)
        )
    return pd.DataFrame(rows)


bayesian_protocol = doe.SequentialProtocol(
    variants=("control", "new"),
    control="control",
    allocation={"control": 0.5, "new": 0.5},
    assignment_unit="unit_id",
    analysis_unit="unit_id",
    option="bayesian",
    primary_metric=doe.MetricSpec(
        "conversion", kind="conversion", response="converted", minimum_benefit=0.05
    ),
)
bayesian_cases = {
    "null": (8, 20, 8, 20),
    "small effect": (8, 20, 9, 20),
    "extreme rates": (0, 20, 20, 20),
}
bayesian_results = {}
bayesian_rows = []
for case_name, counts in bayesian_cases.items():
    result = doe.bayesian_decision(
        conversion_case(*counts),
        response="converted",
        variant="variant",
        control="control",
        priors={"control": (1.0, 1.0), "new": (1.0, 1.0)},
        threshold=0.05,
        losses={"false_positive": 2.0, "false_negative": 3.0},
        unit="unit_id",
        protocol=bayesian_protocol,
        prior_sensitivity=[{"control": (2.0, 2.0), "new": (2.0, 2.0)}],
    )
    bayesian_results[case_name] = result
    contrast_interval = result.contrast_credible_intervals[("new", "control")]
    bayesian_rows.append(
        {
            "case": case_name,
            "control successes/trials": f"{result.observed_successes['control']}/{result.observed_trials['control']}",
            "new successes/trials": f"{result.observed_successes['new']}/{result.observed_trials['new']}",
            "P(new-control > 0.05)": result.posterior_probability["new"],
            "contrast 95% interval": contrast_interval,
            "expected loss: control": result.expected_losses["control"],
            "expected loss: new": result.expected_losses["new"],
            "decision": result.decision,
            "sensitivity rows": len(result.sensitivity),
        }
    )
bayesian_summary = pd.DataFrame(bayesian_rows).set_index("case")
bayesian_summary.round(6)

# %%
null_sensitivity = bayesian_results["null"].sensitivity[
    ["scenario", "threshold", "decision", "posterior_probability_new", "expected_loss_new"]
]
null_sensitivity

# %% [markdown]
# The null and small-effect cases retain finite posterior probabilities, intervals and
# losses even when the practical benefit is not clear. The extreme-rate case also stays
# finite and selects the new page under the declared losses. Both priors appear in the
# sensitivity table while the assignment-unit counts remain 8/20 versus 8/20 for the
# null case. This is a decision analysis, not an uncalibrated Bayesian stopping rule.
