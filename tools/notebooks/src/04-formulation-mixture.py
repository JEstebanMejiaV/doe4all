# %% [markdown]
# # Case 4: Formulating a cream with a mixture design
#
# | | |
# | --- | --- |
# | **Industry** | Cosmetics, food and pharmaceutical formulation |
# | **Question** | Which blend of oil, emulsifier and water gives a target viscosity and the best stability? |
# | **Methods** | Mixture design with component limits (pseudo-components), Scheffé models, multi-response search |
# | **Library functions** | `simplex_lattice`, `simplex_centroid`, `from_pseudo`, `mixture_fit`, `predict_mixture`, `mixture_optimum` |
#
# ## Question
#
# Which blend of oil, emulsifier and water gives the target viscosity and best stability?
#
# ## Why it matters
#
# A cosmetic cream has three ingredients, and their proportions must add up to 100 %. That
# single fact breaks the usual experimental logic: you cannot change the oil content
# without changing something else, so the factors are **not independent**. A standard
# factorial design would ask for combinations (for example, all three at their "high"
# level) that do not exist.
#
# **Mixture experiments** are built for this. The experimental region is a *simplex* (a
# triangle for three components), designs place points on it, and the model has no
# intercept: the **Scheffé models**.
#
# The product has two requirements that pull in different directions:
#
# - **Viscosity** close to 4000 cP (too thin runs, too thick does not spread).
# - **Stability**, a 0 to 10 panel score after accelerated aging, as high as possible.
#
# And there are practical limits: a cream must contain at least 20 % oil, 2 % emulsifier
# and 65 % water. Those minimums shrink the feasible region to a small triangle.
#
# The data are simulated from a known smooth process, so you can check what the analysis
# recovers.

# %%
%matplotlib inline
%config InlineBackend.figure_format = "png"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import doe4all as doe

plt.rcParams.update(
    {"figure.figsize": (7, 4), "figure.dpi": 100, "axes.grid": False}
)
pd.set_option("display.precision", 3)
rng = np.random.default_rng(5)

components = ["oil", "emulsifier", "water"]
lower = {"oil": 0.20, "emulsifier": 0.02, "water": 0.65}  # minimum share of each
print("share left to distribute:", round(1 - sum(lower.values()), 2))

# %% [markdown]
# Only 13 % of the formula is free to move; the rest is fixed by the minimums. If you
# worked directly with oil, emulsifier and water as percentages, a design would be
# squeezed into a tiny corner. **Pseudo-components** re-scale the feasible triangle to a
# full standard simplex, so the usual designs apply, and `from_pseudo` converts the
# points back to real proportions.
#
# ## Data
#
# The measurements in this case are simulated so the known answer can be checked.
#
# ## Experiment
#
# ## Design: 11 blends
#
# We use a {3, 2} simplex-lattice (3 vertices and 3 edge midpoints) to support a
# quadratic model, the center blend repeated twice to measure noise, and three interior
# check blends.

# %%
pseudo = pd.concat(
    [
        doe.simplex_lattice(3, 2),
        doe.simplex_centroid(3).tail(1),
        doe.simplex_centroid(3).tail(1),
        pd.DataFrame(
            [[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]],
            columns=["x1", "x2", "x3"],
        ),
    ],
    ignore_index=True,
)
pseudo.columns = components
blends = doe.from_pseudo(pseudo, lower)  # real proportions
print("every blend adds to 1:", blends.sum(axis=1).round(6).unique())
blends.round(3)

# %% [markdown]
# Before running anything, look at the design. Ternary plots put each component at a
# vertex of a triangle; a point close to a vertex is rich in that ingredient. The
# helper below draws the *pseudo-component* triangle (the feasible region), with the real
# composition of each corner labelled.

# %%
def tern_xy(p):
    """Triangle coordinates: oil bottom-left, emulsifier bottom-right, water top."""
    return p["emulsifier"] + 0.5 * p["water"], (np.sqrt(3) / 2) * p["water"]


def draw_triangle(ax):
    corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2], [0, 0]])
    ax.plot(corners[:, 0], corners[:, 1], "k-", lw=1.2)
    vertex = doe.from_pseudo(pd.DataFrame(np.eye(3), columns=components), lower)
    labels = [
        f"oil\n{vertex.loc[0, 'oil']:.0%} oil\n{vertex.loc[0, 'emulsifier']:.0%} emul.\n{vertex.loc[0, 'water']:.0%} water",
        f"emulsifier\n{vertex.loc[1, 'oil']:.0%} oil\n{vertex.loc[1, 'emulsifier']:.0%} emul.\n{vertex.loc[1, 'water']:.0%} water",
        f"water\n{vertex.loc[2, 'oil']:.0%} oil\n{vertex.loc[2, 'emulsifier']:.0%} emul.\n{vertex.loc[2, 'water']:.0%} water",
    ]
    ax.text(-0.02, -0.04, labels[0], ha="center", va="top", fontsize=8)
    ax.text(1.02, -0.04, labels[1], ha="center", va="top", fontsize=8)
    ax.text(0.5, np.sqrt(3) / 2 + 0.03, labels[2], ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.3, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")


fig, ax = plt.subplots(figsize=(5.5, 5))
x, y = tern_xy(pseudo)
ax.scatter(x, y, s=70, c="C0", edgecolor="k", zorder=3)
draw_triangle(ax)
ax.set_title("Mixture design: 11 blends in the feasible triangle")
fig.tight_layout()

# %% [markdown]
# The six points on the border are the vertices and edge midpoints; the repeated center
# and the three interior blends fill in the middle. Every point is a legal formula.
#
# ## Running the blends
#
# The function `lab` plays the laboratory with a known behavior. In practice you would
# prepare each blend, measure its viscosity and score its stability.

# %%
def lab(df):
    """Viscosity (cP) and stability score for blends given as real proportions."""
    o, e, w = (df[c].to_numpy() for c in components)
    viscosity = 3000 * o + 30000 * e + 700 * w + 20000 * o * e + 2000 * o * w - 5000 * e * w
    stability = 5.0 * o + 6.5 * e + 9.0 * w + 4.0 * o * e - 6.0 * e * w
    n = len(df)
    return viscosity + rng.normal(0, 60, n), stability + rng.normal(0, 0.15, n)


blends["viscosity"], blends["stability"] = lab(blends)
blends.round(2)

# %% [markdown]
# ## One Scheffé model per response
#
# The quadratic Scheffé model is
# `y = Σ βᵢ xᵢ + Σ βᵢⱼ xᵢ xⱼ`: the first sum is the response of each pure ingredient (no
# intercept), and the product terms are **blending effects**. A positive `oil:emulsifier`
# coefficient means those two ingredients thicken the cream *more together* than their
# separate contributions predict.

# %%
visc = doe.mixture_fit(blends, "viscosity", components, model="quadratic")
stab = doe.mixture_fit(blends, "stability", components, model="quadratic")
print(visc.summary())

# %% [markdown]
# **Reading the output**
#
# - The model explains 99.9 % of the viscosity variation (`R-squared`), and the overall
#   `F` test is overwhelming.
# - Do not judge the coefficients one by one. In a mixture the columns are strongly
#   related (they add to 1), so individual coefficients have large standard errors even
#   when the model as a whole is excellent. Look at the overall F test and the
#   predictions.
#
# Is the extra complexity of the blending terms worth it? Compare with the simple
# additive (linear) model.

# %%
visc_linear = doe.mixture_fit(blends, "viscosity", components, model="linear")
print("adjusted R², linear   :", round(visc_linear.adj_r_squared, 4))
print("adjusted R², quadratic:", round(visc.adj_r_squared, 4))

# %% [markdown]
# The quadratic model is slightly better, and it captures the curvature that matters
# near the optimum. Next, check how well each model predicts the blends it was built on.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, name, fit in zip(axes, ["viscosity", "stability"], [visc, stab]):
    ax.scatter(fit.fitted, blends[name], s=45, edgecolor="k")
    lims = [min(fit.fitted.min(), blends[name].min()), max(fit.fitted.max(), blends[name].max())]
    ax.plot(lims, lims, "r--")
    ax.set_xlabel(f"fitted {name}")
    ax.set_ylabel(f"observed {name}")
    ax.set_title(f"{name}: R² = {fit.r_squared:.3f}")
    ax.grid(alpha=0.3)
fig.tight_layout()

# %% [markdown]
# Points hug the diagonal for both responses. Now the useful part: maps of both properties
# over the whole feasible region.
#
# ## Maps of the feasible region

# %%
grid_pseudo = doe.simplex_lattice(3, 40)  # 861 candidate blends covering the triangle
grid_pseudo.columns = components
grid = doe.from_pseudo(grid_pseudo, lower)
grid["viscosity"] = doe.predict_mixture(visc, grid)
grid["stability"] = doe.predict_mixture(stab, grid)
gx, gy = tern_xy(grid_pseudo)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
for ax, name, cmap in zip(axes, ["viscosity", "stability"], ["viridis", "plasma"]):
    cs = ax.tricontourf(gx, gy, grid[name], levels=14, cmap=cmap)
    fig.colorbar(cs, ax=ax, shrink=0.7, label=name)
    ax.scatter(*tern_xy(pseudo), c="white", edgecolor="k", s=40, zorder=3)
    draw_triangle(ax)
axes[0].tricontour(gx, gy, grid["viscosity"], levels=[3500, 4500], colors="red", linewidths=2)
axes[0].set_title("Viscosity (cP); red lines = target window 3500-4500")
axes[1].set_title("Stability score")
fig.tight_layout()

# %% [markdown]
# **Left:** viscosity rises toward the emulsifier corner (bottom right) and falls toward
# water. The two red lines bound the target window; the cream is acceptable in the band
# between them. **Right:** stability behaves differently: it is highest along the left
# edge (little emulsifier, more water) and lowest along the bottom edge, where oil and
# emulsifier mix. This is the trade-off: the emulsifier that thickens the cream also
# costs stability.
#
# ## Finding the best blend
#
# Keep the blends predicted to be inside the viscosity window, and among those pick the
# most stable.

# %%
ok = grid[grid["viscosity"].between(3500, 4500)]
best = ok.sort_values("stability", ascending=False).head(5)
print(f"{len(ok)} feasible blends out of {len(grid)}")
best.round(3)

# %%
top = best.iloc[0]
fig, ax = plt.subplots(figsize=(6, 5.4))
inside = grid["viscosity"].between(3500, 4500)
ax.scatter(gx[~inside], gy[~inside], s=6, c="0.85", label="outside window")
sc = ax.scatter(gx[inside], gy[inside], s=10, c=grid.loc[inside, "stability"], cmap="plasma",
                label="viscosity in window")
fig.colorbar(sc, ax=ax, shrink=0.7, label="stability")
top_p = pd.DataFrame([doe.to_pseudo(pd.DataFrame([top[components]]), lower).iloc[0]])
ax.scatter(*tern_xy(top_p), marker="*", s=350, c="red", edgecolor="k", zorder=4, label="best blend")
draw_triangle(ax)
ax.legend(loc="upper right", fontsize=8)
ax.set_title("Blends meeting the viscosity target, coloured by stability")
fig.tight_layout()

# %% [markdown]
# The colored band is the set of acceptable viscosities, and the stability inside it
# increases toward the water corner. The star is the best compromise: about 20 % oil, 7 %
# emulsifier and 73 % water, with a predicted viscosity near 3500 cP (the bottom of the
# window) and the highest stability that the window allows.
#
# If only one response mattered, the optimizer finds it directly, honoring the bounds:

# %%
upper = {"oil": 0.33, "emulsifier": 0.10, "water": 0.78}
doe.mixture_optimum(stab, maximize=True, lower=lower, upper=upper).round(3)

# %% [markdown]
# That blend (minimum emulsifier and the most water the bounds allow) maximizes stability
# but its viscosity is only about 2,200 cP, far below the window: this is why the window
# on viscosity matters.
#
# ## Confirm
#
# Prepare the recommended blend, ideally in triplicate, and measure it. The model
# predicts viscosity and stability for it; if the measured values fall within the
# model's error (about ±60 cP for viscosity here), adopt the formula.
#
# ## Pitfalls to avoid
#
# - **Using an ordinary factorial for a mixture.** Combinations with all components high
#   do not exist, and the model would be misspecified.
# - **Reading single coefficients.** Their standard errors are inflated by the structure
#   of the problem; interpret the fitted surface.
# - **Extrapolating outside the triangle.** Only blends within the minimums and maximums
#   tested have been observed.
# - **Optimizing one property at a time.** The most stable blend is useless if the cream
#   is not spreadable.
#
# ## Answer
#
# - The feasible region is a small triangle (13 % of the formula can vary).
# - Viscosity is driven by emulsifier and oil; stability favors water, so the two
#   conflict.
# - The best compromise meets the viscosity window with the highest predicted stability
#   (about 20 % oil, 7 % emulsifier, 73 % water); confirm with replicates before scale-up.
#
# ## What to do next
#
# 1. Narrow the viscosity window to 3800-4200 with `between(3800, 4200)`. How many
#    blends remain, and how much stability do you lose?
# 2. Add a third response (cost per kg) and rank the feasible blends by cost.
# 3. Use `model="linear"` for stability and compare the maps.
