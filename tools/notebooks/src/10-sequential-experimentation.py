# %% [markdown]
# # Case 10: Experimenting in stages
#
# | | |
# | --- | --- |
# | **Industry** | Semiconductor manufacturing, any process with many settings and expensive runs |
# | **Question** | Which of seven tool settings drive the etch rate, and where is the best operating point? |
# | **Methods** | Resolution III screening, fold-over, stepwise model search, response surface from an existing design, optimal augmentation, append-only stage history and randomized confirmation |
# | **Library functions** | `fractional_factorial`, `alias_structure`, `foldover`, `select_model`, `add_axial_points`, `augment_d_optimal`, `design_criteria`, `fds_curve`, `fit`, `predict_interval`, `open_stage_history`, `record_stage_run`, `analyze_stage`, `confirm_candidate` |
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
mirror = both.loc[both["block"] == 2]
both["etch"] = np.r_[stage1["etch"], etch(mirror, day=8.0)]
np.testing.assert_array_equal(both.loc[both["block"] == 1, "etch"], stage1["etch"])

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
ax.set_title("The temperature contrast shrinks after the fold-over")
ax.legend()
fig.tight_layout()

# %% [markdown]
# Only the eight mirror runs received new measurements. Power and pressure still
# have large effects. The temperature contrast dropped from about 49 to 5.6 nm/min.
# Attributing the original signal to temperature alone would have overstated it.
#
# Let a **forward search** propose a model from the main effects and interactions. It
# respects hierarchy (an interaction is only added after its parents). With just
# 16 runs, use the search for exploration. Its selection p-values cannot confirm
# the terms selected on these same data.

# %%
chosen = doe.select_model(
    both, "etch", factors + ["day"], max_order=2, direction="forward", criterion="pvalue"
)
print(chosen.summary())

# %% [markdown]
# The fold-over separates main effects from two-factor interactions. Some pairs
# of interactions remain aliased. We will investigate power and pressure further
# and hold the other settings at their midpoints during the new runs.
#
# ## Stage 3: add the runs a response surface needs
#
# All 16 recorded runs project onto four power-pressure corners, but their other
# settings differ. Keep every response and adjust for the other five main effects.
# Two indicators let each day have its own intercept, with day 3 as the reference.
# Assume the slopes are stable across days and the other settings act additively.
#
# Compare two ways to spend the same budget of seven additional wafers within
# the same coded square [−1, 1]². Option A adds four face centers and three
# independent center runs. Option B searches a grid for seven D-optimal additions.

# %%
axes_of_interest = ["power", "pressure"]
controls = factors[2:] + ["day1", "day2"]
formula = rsm_formula(axes_of_interest) + " + " + " + ".join(controls)
history = both[factors].assign(day1=(both.block == 1).astype(int), day2=(both.block == 2).astype(int))
fixed = dict.fromkeys(controls, 0.0)
corners = history[axes_of_interest].drop_duplicates()
extra = doe.add_axial_points(corners, face=True, center=3).iloc[len(corners):].assign(**fixed)
ccd = pd.concat([history, extra], ignore_index=True)
grid = doe.full_factorial({k: np.linspace(-1, 1, 9) for k in axes_of_interest}).assign(**fixed)
optimal = doe.augment_d_optimal(history, grid, formula, n_add=7)
region = doe.full_factorial({k: np.linspace(-1, 1, 101) for k in axes_of_interest}).assign(**fixed)

rows = []
designs = {"A. Face-centered": ccd, "B. D-optimal search": optimal}
for name, design in designs.items():
    assert len(design) == 23
    np.testing.assert_array_equal(design.iloc[:len(history)], history)
    crit = doe.design_criteria(design, formula, region=region)
    rows.append({"design": name, "runs": len(design), "D-efficiency": crit["d_efficiency"],
                 "mean SPV": crit["i_value"], "max SPV": crit["g_max"],
                 "pure error df": len(design) - len(design.drop_duplicates())})
pd.DataFrame(rows).set_index("design")

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (name, design) in zip(axes[:2], designs.items()):
    counts = design.iloc[len(history):].groupby(axes_of_interest).size().reset_index(name="n")
    ax.scatter(counts["power"], counts["pressure"], s=110 * counts["n"], edgecolor="k",
               alpha=0.7, label="7 new runs (area = count)")
    ax.scatter(corners["power"], corners["pressure"], s=230, facecolors="none",
               edgecolors="red", label="16 prior runs")
    ax.set_xlabel("power (coded)")
    ax.set_ylabel("pressure (coded)")
    ax.set_title(name)
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
curves = {name: doe.fds_curve(design, formula, region=region) for name, design in designs.items()}
plots.fds_plot(curves, ax=axes[2])
axes[2].set_title("Prediction variance across the region")
fig.tight_layout()

# %% [markdown]
# Red circles show the projections of the previous runs. The area of each filled
# dot represents the number of new wafers at that setting. The fraction-of-design-
# space curves compare scaled prediction variance (SPV) over the same 10,201 grid
# points, with the controls fixed at the settings planned for day 3. Lower is better.
#
# B has higher D-efficiency and a lower worst-case SPV. A has a lower mean SPV
# and provides two pure-error degrees of freedom from three independent center
# wafers. Choose A here to estimate pure error. If the priority were controlling
# the largest prediction variance, B would be a better choice.
#
# Randomize only the seven new wafers. Keep the first 16 responses in their
# original order, then fit the model used for the comparison.

# %%
new_runs = doe.randomize(ccd.iloc[len(history):], seed=5).drop(columns="run")
new_runs["etch"] = etch(new_runs)
all_runs = pd.concat([history.assign(etch=both["etch"]), new_runs], ignore_index=True)
np.testing.assert_array_equal(all_runs["etch"].iloc[:16], both["etch"])
assert len(all_runs) == 8 + 8 + 7
fit = doe.fit(all_runs, "etch", formula)
print(fit.summary())

# %%
lack = doe.lack_of_fit(fit)
assert lack.loc["Pure error", "df"] == 2
lack

# %% [markdown]
# The lack-of-fit test gives p about 0.73, with just two pure-error degrees of
# freedom. That is a weak check on the model. Day effects and curvature are hard
# to distinguish because the extra levels were run only on day 3.
#
# The temperature coefficient stayed at 2.82, but its standard error fell from
# 8.16 to 1.01 after modeling the interaction and curvature. Temperature and
# spacing now have individual p-values below 0.05 even though neither appears
# in the simulator. This is a useful warning about screening many terms and
# reading exploratory p-values as confirmation.
#
# ## Decide the next stage
#
# Search the same square with the same fixed settings. The fitted model can
# predict rates across this grid, including settings never observed together.
# The interval below describes a single future wafer at the selected point under
# the fitted model. It excludes the uncertainty from searching for that point.

# %%
predicted = doe.predict(fit, region)
best = region.iloc[[predicted.argmax()]].reset_index(drop=True)
print(best[axes_of_interest].to_string(index=False))
print(doe.predict_interval(fit, best, kind="prediction").round(2).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(7, 5))
plots.contour_plot(fit, "power", "pressure", fixed=fixed, ax=ax)
ax.scatter(corners["power"], corners["pressure"], facecolors="none", edgecolor="white",
           s=100, label="Prior runs (other settings varied)", zorder=3)
ax.scatter(new_runs["power"], new_runs["pressure"], c="white", edgecolor="k",
           s=35, label="Day 3 runs", zorder=3)
ax.scatter(best["power"], best["pressure"], marker="*", s=260, c="red", edgecolor="k",
           zorder=4, label="Best grid prediction")
ax.set_xlim(-1.08, 1.08)
ax.set_ylim(-1.08, 1.08)
ax.set_title("Predicted etch rate (nm/min) at the day 3 settings")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()

# %% [markdown]
# The largest prediction, about 453 nm/min, is at the edge of the grid.
# The corner with high power and low pressure occurred in the screening stages,
# but the other factors varied there. We have yet to measure it at their midpoints.
# Run independent confirmation wafers at that combination alongside a reference
# setting on the same day. This also helps distinguish curvature from tool drift.
#
# ## The 0.11 staged record: pause before confirmation
#
# The response-surface extension keeps a compact, append-only `StageHistory`. This
# record is separate from the exploratory fit and preserves the four retained corner
# responses, four axial measurements, three center replicates, and six reserved
# confirmation runs.

#
# This 17-run plan has three useful states. Executed and corrected responses support
# the surface model. Proposed confirmation runs describe the next budget without
# contributing outcomes. A continuation proposal explains which uncertainty each
# action reduces. The same object can be serialized for an audit or handed to the next
# shift without rebuilding the run list from a fitted model.

# %%
from doe4all.sequential import (
    analyze_stage,
    confirm_candidate,
    correct_stage_value,
    open_stage_history,
    propose_next_stage,
    record_stage_run,
)

stage_history = open_stage_history()

# Four retained corners, four axial points, and three center replicates are executed.
# The small deterministic perturbations represent measurement noise while keeping this
# case reproducible when the notebook is rebuilt.
executed_settings = [
    ("corner-1", -1.0, -1.0, 446.0),
    ("corner-2", -1.0, 1.0, 378.0),
    ("corner-3", 1.0, -1.0, 514.0),
    ("corner-4", 1.0, 1.0, 430.0),
    ("axial-1", -1.0, 0.0, 420.0),
    ("axial-2", 1.0, 0.0, 487.0),
    ("axial-3", 0.0, -1.0, 466.0),
    ("axial-4", 0.0, 1.0, 397.0),
    ("center-1", 0.0, 0.0, 425.0),
    ("center-2", 0.0, 0.0, 427.0),
    ("center-3", 0.0, 0.0, 424.0),
]
for run_id, power, pressure, response in executed_settings:
    stage_history = record_stage_run(
        stage_history,
        {
            "run_id": run_id,
            "stage": "response-surface exploration",
            "date": "2026-01-15",
            "block": "batch-1",
            "conditions": {"power": power, "pressure": pressure},
            "response": {"etch": response},
            "status": "executed",
            "cost": 1.0,
        },
    )

# Reserve three candidate and three reference confirmations. Their response is absent
# until the randomized confirmation runs are actually executed.
for run_id, power, pressure, arm in [
    ("confirm-candidate-1", 1.0, -1.0, "candidate"),
    ("confirm-candidate-2", 1.0, -1.0, "candidate"),
    ("confirm-candidate-3", 1.0, -1.0, "candidate"),
    ("confirm-reference-1", 0.0, 0.0, "reference"),
    ("confirm-reference-2", 0.0, 0.0, "reference"),
    ("confirm-reference-3", 0.0, 0.0, "reference"),
]:
    stage_history = record_stage_run(
        stage_history,
        {
            "run_id": run_id,
            "stage": "confirmation",
            "date": "2026-01-16",
            "block": "batch-2",
            "conditions": {"power": power, "pressure": pressure, "arm": arm},
            "response": None,
            "status": "proposed",
            "cost": 1.0,
        },
    )

assert len(stage_history.current_runs) == 17
assert len(stage_history.to_frame().query("status == 'executed'")) == 11
assert len(stage_history.to_frame().query("status == 'proposed'")) == 6
retained_corners = stage_history.to_frame().loc[
    stage_history.to_frame()["run_id"].str.startswith("corner-")
]
assert len(retained_corners) == 4
run_family_counts = pd.Series(
    {
        "retained corners": 4,
        "axial points": 4,
        "center replicates": 3,
        "reserved confirmations": 6,
    },
    name="runs",
)
run_family_counts

# A corrected instrument value is a new revision, not an overwrite. The current
# history still has 17 stable run IDs and the prior value remains auditable.
stage_history = correct_stage_value(
    stage_history,
    "corner-1",
    "response",
    {"etch": 445.5},
    reason="Re-read retained wafer after instrument calibration",
    corrected_at="2026-01-17",
)
assert len(stage_history.current_runs) == 17
assert len(stage_history.to_frame(all_revisions=True)) == 18
stage_history.to_frame(all_revisions=True).tail(3)[
    ["run_id", "revision", "status", "previous_value", "correction_reason"]
]

# The pause is explicit. The proposal names what each possible continuation would
# reduce, with proposed work ranked before replication of completed runs.
paused = propose_next_stage(stage_history, model="quadratic response surface")
assert paused.paused
pause_review = pd.DataFrame([item.to_dict() for item in paused.candidates])
print("pause decision:", paused.next_action)
pause_review[["source_status", "action", "uncertainty_reduced", "run_ids"]]

# Continue only after the owner accepts the proposed confirmation budget.
continue_decision = {
    "decision": "continue",
    "reason": "Confirm the boundary candidate against a same-day reference",
    "uncertainty": "candidate response, reference response, and process drift",
}
continue_decision

# %% [markdown]
# ## Fit the retained stage and mark extrapolation
#
# Only completed observations enter this fit. The admissible coded square is the
# region supported by the response-surface stage. We evaluate prediction variance on
# one shared grid, so every displayed comparison uses the same 10,201 settings rather
# than changing the grid to make one design look better. `analyze_stage` integrates
# the quadratic fit, steepest path, lack-of-fit check, desirability point and its
# interval. If its stationary point leaves the square, it reports that fact instead
# of clipping the point and pretending it was measured.

# %%
admissible = {"power": (-1.0, 1.0), "pressure": (-1.0, 1.0)}
variance_grid = region[["power", "pressure"]].drop_duplicates().reset_index(drop=True)
assert len(variance_grid) == 101 * 101
surface = analyze_stage(
    stage_history,
    response="etch",
    factors=("power", "pressure"),
    stage="response-surface exploration",
    admissible_region=admissible,
    steepest_steps=4,
)
print("classification:", surface.classification)
print("stationary point:", surface.stationary_point[["power", "pressure"]].round(3).to_dict())
print("extrapolation:", surface.extrapolation)
print("recommendations:", surface.recommendations)
assert surface.lack_of_fit is not None
assert surface.steepest_path is not None
assert surface.desirability_intervals.shape[0] == 1
prediction_grid = variance_grid.copy()
prediction_grid["predicted_etch"] = doe.predict(surface.fit, prediction_grid)
prediction_grid.head()

# %%
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(
    surface.data["power"], surface.data["pressure"],
    c=surface.data["etch"], cmap="viridis", s=70, edgecolor="k", label="executed stage runs",
)
ax.scatter(
    [surface.stationary_point["power"]], [surface.stationary_point["pressure"]],
    marker="*", s=250, c="red", edgecolor="k", label="unconstrained stationary point",
)
ax.axvline(-1, color="grey", lw=0.8)
ax.axvline(1, color="grey", lw=0.8)
ax.axhline(-1, color="grey", lw=0.8)
ax.axhline(1, color="grey", lw=0.8)
ax.set(xlabel="power (coded)", ylabel="pressure (coded)", title="Stage surface and admissible region")
ax.legend(loc="best")
fig.tight_layout()

# %% [markdown]
# The unconstrained stationary point is outside the admissible square, so it is an
# extrapolation rather than a confirmed optimum. The next action is to collect
# measurements toward it or reduce the optimization region. The four corners remain
# in the history; no response is replaced by a model prediction.

# %%
# The candidate is deliberately one step beyond the supported square to show how a
# confirmation result carries the extrapolation warning instead of overwriting history.
candidate_runs = pd.DataFrame(
    {
        "run_id": ["confirm-candidate-1", "confirm-candidate-2", "confirm-candidate-3"],
        "power": [1.15, 1.15, 1.15],
        "pressure": [-1.0, -1.0, -1.0],
        "etch": [519.0, 520.0, 518.0],
    }
)
reference_runs = pd.DataFrame(
    {
        "run_id": ["confirm-reference-1", "confirm-reference-2", "confirm-reference-3"],
        "power": [0.0, 0.0, 0.0],
        "pressure": [0.0, 0.0, 0.0],
        "etch": [426.0, 425.0, 427.0],
    }
)
confirmation = confirm_candidate(
    stage_history,
    candidate_runs,
    reference_runs,
    response="etch",
    factors=("power", "pressure"),
    surface=surface,
    admissible_region=admissible,
    engineering_tolerance=3.0,
)
print("confirmation status:", confirmation.status)
print("review categories:", confirmation.review_categories)
print("observed contrast:", round(confirmation.observed_difference, 2))
confirmation.comparison_table
assert confirmation.status == "review"
assert "extrapolation" in confirmation.review_categories
assert confirmation.history is stage_history
assert len(confirmation.original_responses) == 18
assert len(stage_history.current_runs) == 17

# %% [markdown]
# Confirmation compares only the new randomized candidate and reference runs with
# the model prediction. Here the candidate is outside the supported region, so the
# report requires review. A disagreement is categorized as drift, measurement, or
# extrapolation; the original stage responses and the correction revision remain
# unchanged. Confirmation is therefore a separate decision, not a silent extension
# of the exploratory fit.

# %% [markdown]
# ## Pitfalls to avoid
#
# - Attributing a screening signal to one setting before checking aliases.
# - Regenerating measurements or losing their links to the original settings.
# - Comparing prediction variance on different grids or with different budgets.
# - Treating an exploratory search as confirmation of an optimum.
#
# ## Answer
#
# - The first eight runs confounded temperature with power × pressure.
#   Eight mirror runs separated those signals.
# - Power, pressure and their interaction merit investigation. The search also
#   retained gas flow and time, so we account for their variation in the fit.
# - The original response-surface comparison retains 16 responses and evaluates a
#   seven-run augmentation. The auditable 0.11 `StageHistory` records 17 stable runs:
#   four retained corners, four axial points, three centers, and six reserved
#   confirmations. Only the randomized confirmation result can support adoption.
#
# ## What to do next
#
# 1. Replace `criterion="pvalue"` by `"bic"` in `select_model` and count the terms chosen.
# 2. Make temperature a real factor (add `+ 20 * coded["temp"]` to the rate) and see how the stage 1
#    and stage 2 comparison changes.
# 3. Use `doe.steepest_path(fit_first_order, steps=5)` on a first-order fit to propose the
#    next experimental region.
