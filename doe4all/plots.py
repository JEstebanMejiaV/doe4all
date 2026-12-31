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
        means = data.groupby(f)[response].mean()
        ax.plot([str(i) for i in means.index], means.to_numpy(), marker="o")
        ax.set_xlabel(f)
    axes[0][0].set_ylabel(response)
    fig.suptitle("Main effects")
    return fig


def interaction_plot(data: pd.DataFrame, response: str, x: str, trace: str, ax=None):
    """Interaction plot: mean response by ``x`` with one line per ``trace`` level."""
    ax = _axes(ax)
    means = data.groupby([trace, x])[response].mean().unstack(trace)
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


def contour_plot(fit_result, x: str, y: str, fixed=None, n: int = 40, ax=None):
    """Contour plot of the fitted surface over factors ``x`` and ``y``."""
    from doe4all.analysis import predict

    ax = _axes(ax)
    d = fit_result.data
    xs = np.linspace(d[x].min(), d[x].max(), n)
    ys = np.linspace(d[y].min(), d[y].max(), n)
    gx, gy = np.meshgrid(xs, ys)
    grid = pd.DataFrame({x: gx.ravel(), y: gy.ravel()})
    for col in d.columns:
        if col in (x, y, fit_result.response) or not pd.api.types.is_numeric_dtype(
            d[col]
        ):
            continue
        grid[col] = (fixed or {}).get(col, 0.0)
    z = predict(fit_result, grid).reshape(gx.shape)
    cs = ax.contourf(gx, gy, z, levels=15)
    ax.figure.colorbar(cs, ax=ax)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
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
    ax.axvline(
        2.0 * table.shape[1] / max(len(table), 1),
        color="gray",
        linestyle=":",
        label="leverage reference",
    )
    ax.set_xlabel("Leverage")
    ax.set_ylabel("|Standardized residual|")
    ax.set_title("Influence diagnostics")
    return ax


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


# Public aliases used in reports.
residual_diagnostic_plot = residual_diagnostics_plot
complete_residual_plots = residual_diagnostics_plot
