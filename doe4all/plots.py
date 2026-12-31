"""Optional matplotlib plots. Install with ``pip install doe4all[plots]``."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError(
            "matplotlib is required for plots; install it with 'pip install doe4all[plots]'"
        ) from e
    return plt


def _axes(ax):
    plt = _plt()
    return ax if ax is not None else plt.subplots()[1]


def _effect_series(effects) -> pd.Series:
    if isinstance(effects, pd.DataFrame):
        effects = effects.iloc[:, 0]
    return pd.Series(effects, dtype=float)


def normal_plot(effects, ax=None):
    """Normal probability plot of effects."""
    ax = _axes(ax)
    e = _effect_series(effects).sort_values()
    m = len(e)
    q = stats.norm.ppf((np.arange(1, m + 1) - 0.5) / m)
    ax.scatter(e.to_numpy(), q)
    for name, x, y in zip(e.index, e.to_numpy(), q):
        ax.annotate(str(name), (x, y), fontsize=8)
    ax.set_xlabel("Effect")
    ax.set_ylabel("Normal quantile")
    ax.set_title("Normal plot of effects")
    return ax


def half_normal_plot(effects, ax=None):
    """Half-normal plot of absolute effects."""
    ax = _axes(ax)
    e = _effect_series(effects).abs().sort_values()
    m = len(e)
    q = stats.norm.ppf(0.5 + 0.5 * (np.arange(1, m + 1) - 0.5) / m)
    ax.scatter(e.to_numpy(), q)
    for name, x, y in zip(e.index, e.to_numpy(), q):
        ax.annotate(str(name), (x, y), fontsize=8)
    ax.set_xlabel("|Effect|")
    ax.set_ylabel("Half-normal quantile")
    ax.set_title("Half-normal plot of effects")
    return ax


def main_effects_plot(data: pd.DataFrame, response: str, factors):
    """Mean response at each level of each factor. Returns the Figure."""
    plt = _plt()
    factors = list(factors)
    fig, axes = plt.subplots(1, len(factors), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], factors):
        means = data.groupby(f, observed=True)[response].mean()
        ax.plot([str(i) for i in means.index], means.to_numpy(), marker="o")
        ax.set_xlabel(f)
    axes[0][0].set_ylabel(response)
    fig.suptitle("Main effects")
    return fig


def interaction_plot(data: pd.DataFrame, response: str, x: str, trace: str, ax=None):
    """Interaction plot: mean response by ``x`` with one line per ``trace`` level."""
    ax = _axes(ax)
    means = data.groupby([trace, x], observed=True)[response].mean().unstack(trace)
    for col in means.columns:
        ax.plot(
            [str(i) for i in means.index],
            means[col].to_numpy(),
            marker="o",
            label=str(col),
        )
    ax.set_xlabel(x)
    ax.set_ylabel(response)
    ax.legend(title=trace)
    return ax


def residual_plots(fit_result):
    """Residuals versus fitted values and normal probability plot. Returns the Figure."""
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2)
    a1.scatter(fit_result.fitted, fit_result.residuals)
    a1.axhline(0, color="gray")
    a1.set_xlabel("Fitted")
    a1.set_ylabel("Residual")
    stats.probplot(fit_result.residuals, plot=a2)
    return fig


def contour_plot(
    fit_result,
    x: str,
    y: str,
    fixed=None,
    n: int = 40,
    ax=None,
    *,
    units=None,
    region=None,
):
    """Contour plot over two factors, retaining units, fixed values and region."""
    from doe4all.analysis import predict

    ax = _axes(ax)
    d = fit_result.data
    fixed = {} if fixed is None else dict(fixed)
    units = {} if units is None else dict(units)
    region = {} if region is None else dict(region)

    def bounds(name: str) -> tuple[float, float]:
        values = region.get(name)
        if values is None:
            return float(d[name].min()), float(d[name].max())
        if len(values) != 2 or not float(values[0]) < float(values[1]):
            raise ValueError(f"region for {name!r} must be a low/high pair")
        return float(values[0]), float(values[1])

    xlo, xhi = bounds(x)
    ylo, yhi = bounds(y)
    xs = np.linspace(xlo, xhi, n)
    ys = np.linspace(ylo, yhi, n)
    gx, gy = np.meshgrid(xs, ys)
    grid = pd.DataFrame({x: gx.ravel(), y: gy.ravel()})
    for col in d.columns:
        if col in (x, y, fit_result.response) or not pd.api.types.is_numeric_dtype(
            d[col]
        ):
            continue
        grid[col] = fixed.get(col, 0.0)
    z = predict(fit_result, grid).reshape(gx.shape)
    cs = ax.contourf(gx, gy, z, levels=15)
    ax.figure.colorbar(
        cs,
        ax=ax,
        label=f"{fit_result.response}{_unit_text(units, fit_result.response)}",
    )
    ax.set_xlabel(f"{x}{_unit_text(units, x)}")
    ax.set_ylabel(f"{y}{_unit_text(units, y)}")
    context = [f"region: {x}=[{xlo:g}, {xhi:g}], {y}=[{ylo:g}, {yhi:g}]"]
    if fixed:
        context.append("fixed: " + ", ".join(f"{k}={v}" for k, v in fixed.items()))
    ax.set_title("Response surface\n" + " · ".join(context), fontsize=9)
    return ax


def _unit_text(units, name: str) -> str:
    unit = ({} if units is None else units).get(name)
    return f" ({unit})" if unit else ""


def response_surface_plot(
    fit_result,
    x: str,
    y: str,
    fixed=None,
    n: int = 40,
    ax=None,
    *,
    units=None,
    region=None,
):
    """Draw a three-dimensional response surface with visible context."""
    plt = _plt()
    from doe4all.analysis import predict

    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
    d = fit_result.data
    fixed = {} if fixed is None else dict(fixed)
    units = {} if units is None else dict(units)
    region = {} if region is None else dict(region)

    def bounds(name: str) -> tuple[float, float]:
        values = region.get(name)
        if values is None:
            return float(d[name].min()), float(d[name].max())
        if len(values) != 2 or not float(values[0]) < float(values[1]):
            raise ValueError(f"region for {name!r} must be a low/high pair")
        return float(values[0]), float(values[1])

    xs = np.linspace(*bounds(x), n)
    ys = np.linspace(*bounds(y), n)
    gx, gy = np.meshgrid(xs, ys)
    grid = pd.DataFrame({x: gx.ravel(), y: gy.ravel()})
    for col in d.columns:
        if col in (x, y, fit_result.response) or not pd.api.types.is_numeric_dtype(
            d[col]
        ):
            continue
        grid[col] = fixed.get(col, 0.0)
    z = predict(fit_result, grid).reshape(gx.shape)
    ax.plot_surface(
        gx, gy, z, cmap="viridis", linewidth=0, antialiased=True, alpha=0.85
    )
    ax.set_xlabel(f"{x}{_unit_text(units, x)}")
    ax.set_ylabel(f"{y}{_unit_text(units, y)}")
    ax.set_zlabel(f"{fit_result.response}{_unit_text(units, fit_result.response)}")
    fixed_text = ""
    if fixed:
        fixed_text = " · fixed: " + ", ".join(f"{k}={v}" for k, v in fixed.items())
    ax.set_title(f"Response surface{fixed_text}")
    return ax


def confounding_map(alias_structure, ax=None):
    """Plot a map of effects that share the same contrast.

    ``alias_structure`` may be the dictionary returned by
    :func:`doe4all.alias_structure`, or a DataFrame with ``term`` and
    ``alias``/``aliases`` columns.
    """
    ax = _axes(ax)
    edges = []
    if isinstance(alias_structure, pd.DataFrame):
        if "term" not in alias_structure:
            raise KeyError("term")
        alias_col = "aliases" if "aliases" in alias_structure else "alias"
        if alias_col not in alias_structure:
            raise KeyError("aliases")
        for _, row in alias_structure.iterrows():
            values = row[alias_col]
            if isinstance(values, str):
                values = [values]
            edges.extend((str(row["term"]), str(value)) for value in values)
    elif hasattr(alias_structure, "items"):
        for term, values in alias_structure.items():
            if isinstance(values, str):
                values = [values]
            edges.extend((str(term), str(value)) for value in values)
    else:
        raise TypeError("alias_structure must be a mapping or DataFrame")
    nodes = list(dict.fromkeys([item for edge in edges for item in edge]))
    if not nodes:
        ax.set_title("Confounding map (no aliases)")
        ax.axis("off")
        return ax
    positions = {node: (i % 2, -i // 2) for i, node in enumerate(nodes)}
    for left, right in edges:
        x1, y1 = positions[left]
        x2, y2 = positions[right]
        ax.plot([x1, x2], [y1, y2], color="0.65", zorder=1)
    ax.scatter(
        [positions[node][0] for node in nodes],
        [positions[node][1] for node in nodes],
        s=900,
        zorder=2,
    )
    for node, (xpos, ypos) in positions.items():
        ax.text(xpos, ypos, node, ha="center", va="center", fontsize=8, zorder=3)
    ax.set_title("Confounding and alias map")
    ax.axis("off")
    return ax


def influence_plot(diagnostics, ax=None, *, threshold=None):
    """Plot leverage against standardized residual size and mark influence."""
    ax = _axes(ax)
    table = _diagnostic_table(diagnostics)
    required = {"leverage", "standardized_residual", "cooks_distance"}
    missing = required - set(table.columns)
    if missing:
        raise KeyError(sorted(missing)[0])
    x = table["leverage"].to_numpy(float)
    y = table["standardized_residual"].abs().to_numpy(float)
    if threshold is None:
        threshold = 4.0 / max(len(table), 1)
    colors = np.where(
        table["cooks_distance"].to_numpy(float) > threshold, "tab:red", "tab:blue"
    )
    ax.scatter(x, y, c=colors)
    ax.axhline(3.0, color="gray", linestyle="--", label="|standardized residual| = 3")
    # The reference uses the number of fitted coefficients, not the number of
    # columns in a diagnostic table that may also contain run metadata.
    p = getattr(diagnostics, "coefficients", pd.DataFrame()).shape[0]
    if not p:
        p = max(1, table.shape[1])
    ax.axvline(
        2.0 * p / max(len(table), 1),
        color="gray",
        linestyle=":",
        label="leverage reference",
    )
    ax.set_xlabel("Leverage")
    ax.set_ylabel("|Standardized residual|")
    ax.set_title("Influence diagnostics")
    return ax


def balance_plot(before: pd.DataFrame, after: pd.DataFrame, ax=None):
    """Plot absolute SMD and flag separated covariates in the tick labels."""
    ax = _axes(ax)
    pos = np.arange(len(before))
    labels = [str(name) for name in before.index]
    for stage, table in (("before", before), ("after", after)):
        scores = table["smd"].reindex(before.index).abs().to_numpy(dtype=float)
        valid = np.isfinite(scores)
        ax.scatter(scores[valid], pos[valid], label=stage)
        for i in pos[~valid]:
            separated = before.index[i] in table.attrs.get("separated", [])
            status = "separated" if separated else "undefined"
            labels[i] += f" ({status} {stage})"
    ax.set_yticks(pos)
    ax.set_yticklabels(labels)
    ax.axvline(0.1, color="gray", linestyle="--")
    ax.set_xlabel("|SMD|")
    ax.legend()
    return ax


def pareto_plot(effects, margin=None, ax=None):
    """Pareto chart of absolute effects, largest first.
    ``margin`` draws a reference line, for example the margin of error from
    :func:`doe4all.lenth`.
    """
    ax = _axes(ax)
    e = _effect_series(effects).abs().sort_values(ascending=False)
    ax.bar([str(i) for i in e.index], e.to_numpy())
    if margin is not None and np.isfinite(float(margin)):
        ax.axhline(float(margin), color="red", linestyle="--", label="margin")
        ax.legend()
    ax.set_ylabel("|Effect|")
    ax.set_title("Pareto chart of effects")
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_horizontalalignment("right")
    return ax


def fds_plot(curves, ax=None):
    """Fraction of design space plot.
    ``curves`` is the output of :func:`doe4all.fds_curve` or a mapping from a
    label to such a DataFrame, to compare several designs.
    """
    ax = _axes(ax)
    items = {"design": curves} if isinstance(curves, pd.DataFrame) else curves
    for label, cv in items.items():
        ax.plot(cv["fraction"], cv["spv"], label=str(label))
    ax.set_xlabel("Fraction of design space")
    ax.set_ylabel("Scaled prediction variance")
    ax.legend()
    return ax


def _diagnostic_table(diagnostics):
    """Normalize a diagnostic DataFrame, FitAuditReport, or FitResult."""
    if isinstance(diagnostics, pd.DataFrame):
        return diagnostics.copy()
    if hasattr(diagnostics, "diagnostics"):
        return diagnostics.diagnostics.copy()
    if hasattr(diagnostics, "residuals") and hasattr(diagnostics, "fitted"):
        from doe4all.analysis import diagnostics as base_diagnostics

        table = base_diagnostics(diagnostics)
        table.insert(0, "fitted", np.asarray(diagnostics.fitted, dtype=float))
        for name in ("run", "order", "block", "replicate", "unit", "batch", "lot"):
            if name in diagnostics.data.columns and name not in table.columns:
                table[name] = diagnostics.data[name].to_numpy()
        return table
    raise TypeError("diagnostics must be a DataFrame, FitAuditReport or FitResult")


def run_order_plot(diagnostics, order=None, ax=None, *, block=None):
    """Plot residuals in an explicitly supplied execution order.
    If ``order`` is omitted, a column named ``order`` in the diagnostic table
    is used.  The input row order is never silently substituted.
    """
    ax = _axes(ax)
    table = _diagnostic_table(diagnostics)
    if order is None:
        if "order" not in table:
            raise ValueError("an explicit order column or sequence is required")
        order = table["order"]
    elif isinstance(order, str):
        if order not in table:
            raise KeyError(order)
        order = table[order]
    order_values = np.asarray(list(order))
    if len(order_values) != len(table):
        raise ValueError("order must have the same length as diagnostics")
    if "residual" not in table:
        raise KeyError("residual")
    frame = pd.DataFrame(
        {"order": order_values, "residual": table["residual"].to_numpy(float)}
    )
    if isinstance(block, str) and block in table:
        frame["block"] = table[block].to_numpy()
    elif block is None and "block" in table:
        frame["block"] = table["block"].to_numpy()
    else:
        frame["block"] = pd.NA
    frame = frame.sort_values("order")
    if frame["block"].isna().all():
        ax.plot(frame["order"], frame["residual"], marker="o")
    else:
        for value, group in frame.groupby("block", dropna=False, sort=False):
            ax.plot(group["order"], group["residual"], marker="o", label=str(value))
        ax.legend(title="block")
    ax.axhline(0, color="gray")
    ax.set_xlabel("Execution order")
    ax.set_ylabel("Residual")
    ax.set_title("Residuals by execution order")
    return ax


def residual_diagnostics_plot(diagnostics, ax=None, *, order=None, block=None):
    """Complete residual view: fitted, normal, order, block, lag and influence."""
    plt = _plt()
    table = _diagnostic_table(diagnostics)
    fig, axes = plt.subplots(2, 3, squeeze=False)
    a = axes.ravel()
    if not {"fitted", "residual"} <= set(table.columns):
        raise KeyError("fitted")
    a[0].scatter(table["fitted"], table["residual"])
    a[0].axhline(0, color="gray")
    a[0].set_xlabel("Fitted")
    a[0].set_ylabel("Residual")
    a[0].set_title("Residuals versus fitted")
    stats.probplot(table["residual"].to_numpy(float), plot=a[1])
    a[1].set_title("Normal plot")
    try:
        run_order_plot(table, order=order, ax=a[2], block=block)
    except ValueError:
        a[2].text(
            0.5, 0.5, "Provide explicit execution order", ha="center", va="center"
        )
        a[2].set_axis_off()
    if isinstance(block, str) and block in table:
        table.groupby(block, observed=True)["residual"].mean().plot(kind="bar", ax=a[3])
        a[3].set_title("Residual mean by block")
    elif "block" in table:
        table.groupby("block", observed=True)["residual"].mean().plot(
            kind="bar", ax=a[3]
        )
        a[3].set_title("Residual mean by block")
    else:
        a[3].text(0.5, 0.5, "No block supplied", ha="center", va="center")
        a[3].set_axis_off()
    ordered = table.sort_values("order") if "order" in table else table
    a[4].scatter(ordered["residual"].iloc[:-1], ordered["residual"].iloc[1:])
    a[4].set_xlabel("Residual at previous run")
    a[4].set_ylabel("Residual at next run")
    a[4].set_title("Lag plot")
    if "cooks_distance" in table:
        labels = table["run"] if "run" in table else table.index
        a[5].stem(list(labels), table["cooks_distance"].to_numpy(float), basefmt=" ")
        a[5].set_xlabel("Run")
        a[5].set_ylabel("Cook's distance")
        a[5].set_title("Influence by run")
    else:
        a[5].set_axis_off()
    fig.tight_layout()
    return fig


# Public aliases used in reports and by older notebooks.
residual_diagnostic_plot = residual_diagnostics_plot
complete_residual_plots = residual_diagnostics_plot
confounding_plot = confounding_map
surface_plot = response_surface_plot
normal_probability_plot = normal_plot
semi_normal_plot = half_normal_plot
response_surface = response_surface_plot
confounding_terms_plot = confounding_map


def _power_line(comparison, column, label, ax):
    ax = _axes(ax)
    data = comparison.plans.sort_values(column)
    ax.plot(data[column], data.analytical_power, "o-", label="Planned power")
    if column == "total_cost":
        ax.axvline(
            comparison.assumptions["budget"], ls=":", color="firebrick", label="Budget"
        )
    ax.axhline(
        comparison.assumptions["target_power"], ls="--", color="teal", label="Target"
    )
    ax.set(xlabel=label, ylabel="Power", ylim=(0, 1.02))
    ax.legend()
    return ax


def power_curve(comparison, ax=None):
    """Plot analytical power against total runs."""
    return _power_line(comparison, "runs", "Runs", ax)


def power_cost_plot(comparison, ax=None):
    """Plot analytical power with spending and power limits."""
    return _power_line(comparison, "total_cost", "Total cost", ax)


def minimum_detectable_effect_plot(comparison, ax=None):
    """Invert the planned t test at each size, including blocked designs."""
    from scipy.optimize import brentq

    from doe4all.power import _t_power

    ax = _axes(ax)
    a = comparison.assumptions
    if a["target_power"] <= a["alpha"]:
        raise ValueError("target_power must exceed alpha")
    data = comparison.plans.sort_values("runs")
    values = []
    for row in data.itertuples():

        def gap(x):
            return _t_power(x, row.residual_df, a["alpha"]) - a["target_power"]

        upper = 4.0
        while gap(upper) < 0:
            upper *= 2
        values.append(row.standard_error * brentq(gap, 0, upper))
    ax.plot(data.runs, values, "o-")
    ax.set(xlabel="Runs", ylabel="Minimum detectable difference")
    return ax


def power_heatmap(grid, x="effect", y="sigma", ax=None):
    """Show one rejection rate per cell. Select fixed levels before plotting."""
    if grid.duplicated([x, y]).any():
        raise ValueError("filter to a single scenario per cell")
    ax = _axes(ax)
    table = grid.pivot(index=y, columns=x, values="rejection_rate")
    image = ax.imshow(table.to_numpy(), vmin=0, vmax=1, aspect="auto", origin="lower")
    ax.set_xticks(np.arange(len(table.columns)), labels=table.columns)
    ax.set_yticks(np.arange(len(table)), labels=table.index)
    ax.set(xlabel=x, ylabel=y)
    ax.figure.colorbar(image, ax=ax, label="Rejection rate")
    return ax


def cost_breakdown_plot(comparison, ax=None):
    """Stack nonzero cost components for each candidate."""
    data = comparison.plans.set_index("runs")
    cols = [
        c for c in data if c.endswith("_cost") and c != "total_cost" and data[c].any()
    ]
    if not cols:
        cols = ["total_cost"]
    return data[cols].plot.bar(stacked=True, ax=_axes(ax), ylabel="Cost", rot=0)


def break_even_plot(comparison, ax=None):
    """Net rollout benefit by cumulative sales volume for each plan."""
    value = comparison.assumptions["benefit"]
    if not value:
        raise ValueError("provide UnitBenefit to compare break-even volumes")
    ax = _axes(ax)
    units = value["volume"] * value["horizon"]
    if value["margin_per_unit"]:
        units = max(units, 1.1 * comparison.plans.break_even_units.max())
    x = np.array([0, units])
    for row in comparison.plans.itertuples():
        ax.plot(
            x * 1.0,
            value["margin_per_unit"] * x - row.total_cost,
            label=f"{row.runs} runs",
        )
    ax.axhline(0, color="grey", ls="--")
    ax.set(xlabel="Units sold", ylabel="Net benefit")
    ax.legend()
    return ax


def measurement_tradeoff_plot(options, ax=None):
    """Label gauge alternatives by cost and power."""
    ax = _axes(ax)
    for r in options.itertuples():
        ax.scatter(r.total_cost, r.analytical_power, label=r.option)
    ax.set(xlabel="Cost", ylabel="Power")
    ax.legend()
    return ax


def pareto_frontier(comparison, ax=None):
    """Highlight cost and precision alternatives that are not dominated."""
    ax = _axes(ax)
    data = comparison.plans.sort_values(["total_cost", "standard_error"])
    best = data[
        data.standard_error.lt(data.standard_error.cummin().shift(fill_value=np.inf))
    ]
    ax.scatter(data.total_cost, data.standard_error, color="grey")
    ax.plot(best.total_cost, best.standard_error, "o-", label="Efficient plans")
    ax.set(xlabel="Total cost", ylabel="Standard error")
    ax.legend()
    return ax
