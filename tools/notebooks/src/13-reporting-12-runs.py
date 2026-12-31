# %% [markdown]
# # Case 13: Share one twelve-run analysis in four formats
#
# | | |
# | --- | --- |
# | **Field** | Process engineering and reproducible reporting |
# | **Question** | Which temperature and pressure give the strongest molded part? |
# | **Methods** | Two-factor replicated experiment, audit, ANOVA, effects, intervals and report export |
# | **Library functions** | `case_study`, `build_report`, `ExperimentReport.figure`, `export_report` |
#
# ## Question
#
# A molding team has twelve independent parts. Each part receives one of four
# temperature-by-pressure combinations, with three parts in each combination. The
# response is strength in MPa. The team needs a conclusion that can be checked by an
# engineer, shared with a manager and reopened later without recomputing the analysis.
#
# This case demonstrates the report layer rather than a new statistical method. The
# report consumes the same table, audit, model, ANOVA, comparisons and interpretation
# objects that a Python user can inspect directly. Markdown is useful in a pull request,
# HTML is useful for exploration, PDF is useful for a fixed review packet and Excel is
# useful when someone needs to filter the source rows or warnings.
#
# ## Data and provenance
#
# The process case is simulated. Its cell means are fixed, its measurement noise uses
# seed 1 and its run order is recorded in the table. The intended pattern is an
# interaction: raising temperature helps at low pressure and hurts at high pressure.
# The data are not evidence about a real molding process. They are a reproducible case
# for checking the complete workflow, including the values that appear in every export.
#
# The case record also includes a column dictionary, units, provenance, license and an
# expected result. Keeping that information beside the table prevents a report from
# losing the meaning of a number when it is sent outside the notebook.
# %%
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import pandas as pd

import doe4all as doe
from doe4all import plots

case = doe.case_study("process")
data = case.data
print(case.metadata)
print(data.head())
print(case.data_dictionary())
# %% [markdown]
# ## Build once, export later
#
# `build_report` runs the calculation once. We pass the physical units and the
# operating region explicitly so the plots and report retain the context of the
# experiment. The `part` column identifies independent experimental units. The `run`
# column is the recorded execution order; it is metadata, not a replacement for a
# declared randomization protocol.
#
# The model includes the two main effects and their interaction. The analysis uses the
# same object for the tables in Markdown and Excel, the narrative in HTML and the
# intervals used in the report. Exporting a second format does not fit a second model.
# %%
report = doe.build_report(
    data,
    response=case.response,
    factors=case.factors,
    title="Molding strength: twelve-run report",
    question="Which temperature and pressure give the strongest part?",
    formula="temperature * pressure",
    measurement_unit="MPa",
    units=case.units,
    region={"temperature": (140, 190), "pressure": (5, 25)},
    unit="part",
    run="run",
    order="run",
    practical_difference=5,
)
print(report.model_table)
print(report.analysis.effects[["sum_sq", "df", "p_value"]].round(3))
print(report.intervals.round(3))
# %% [markdown]
# ## Keep mean and new-part uncertainty separate
#
# The interval table contains two different questions. `mean_lower` and
# `mean_upper` describe uncertainty about the average strength at the candidate
# settings. `new_observation_lower` and `new_observation_upper` describe the range for
# one additional part. The second interval is wider because it includes part-to-part
# variation as well as uncertainty in the fitted mean.
#
# This distinction matters for the next decision. A manager may ask whether the average
# process has improved, while production may ask whether the next individual part is
# likely to meet a specification. One interval cannot answer both questions.
# %%
intervals = report.intervals
print(
    intervals[
        [
            "temperature",
            "pressure",
            "mean_lower",
            "mean_upper",
            "new_observation_lower",
            "new_observation_upper",
        ]
    ].round(3)
)
# %% [markdown]
# ## Explore and preserve figure context
#
# Pareto, normal and half-normal views summarize effects. The public plotting functions
# are `pareto_plot`, `normal_plot`, `half_normal_plot`, `main_effects_plot`,
# `interaction_plot`, `residual_diagnostics_plot`, `influence_plot`, `confounding_map`
# and `response_surface_plot`. Main-effect and interaction views show how the observed
# cell means behave. Residual and influence views help find data problems. The contour
# and three-dimensional surface views accept units, fixed settings and a region. Those
# values appear in the axes or title, so a static PDF does not become an unexplained image
# after it is separated from the interactive HTML.
#
# The following cells show three representative figures. The report's HTML also adds a
# dependency-free factor explorer with sliders for the first two numeric factors. It
# reports the selected settings and the predicted response while keeping fixed values
# and the studied region visible.
# %%
comparison = report.analysis.comparisons
labels = comparison["factor"].astype(str)
effects = pd.Series(comparison["estimate"].to_numpy(float), index=labels)
diagnostics = report.diagnostics_table()
fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
plots.pareto_plot(effects, ax=axes[0])
axes[0].set_title("Report Pareto: simple effects (MPa)")
plots.influence_plot(diagnostics, ax=axes[1])
axes[1].set_title("Report influence diagnostics")
fig.suptitle("Twelve-run report: effects and data-quality review", fontsize=14)
# %%
report.figure(
    "contour",
    units=case.units,
    fixed={"pressure": 15},
    region={"temperature": (140, 190), "pressure": (5, 25)},
)
# %%
report.figure(
    "surface",
    units=case.units,
    fixed={"pressure": 15},
    region={"temperature": (140, 190), "pressure": (5, 25)},
)
# %% [markdown]
# ## Generate the four deliverables
#
# The exporters are independent of the calculation. Markdown and HTML are written
# without asking the statistical code to run again. PDF uses the same figure factory
# with static images. Excel writes separate sheets for the source data, design,
# quality, model, ANOVA, effects, comparisons, assumptions, intervals and warnings.
#
# The temporary directory keeps this notebook clean. In a project, replace it with a
# release folder or an artifact directory. The file sizes below confirm that all four
# formats were created from this report object. Excel is optional: when its writer is not
# installed, the notebook records that fact and still demonstrates the other three
# exporters without changing the analysis.
# %%
with tempfile.TemporaryDirectory() as directory:
    output = Path(directory)
    paths = {
        "markdown": output / "molding-report.md",
        "html": output / "molding-report.html",
        "pdf": output / "molding-report.pdf",
        "excel": output / "molding-report.xlsx",
    }
    report.to_markdown(paths["markdown"])
    report.to_html(paths["html"])
    report.to_pdf(paths["pdf"])
    try:
        report.to_excel(paths["excel"])
    except ImportError:
        paths.pop("excel")
        print("Excel export skipped: install openpyxl or xlsxwriter to enable it")
    print({name: path.stat().st_size for name, path in paths.items()})
# %% [markdown]
# ## What to review
#
# The effects table and all four files use the same estimates and intervals. The
# warnings sheet preserves data-quality findings instead of hiding them in prose. In
# this example, the interaction is the important result: the marginal temperature
# effect is small because the direction changes with pressure. A one-factor summary
# would be misleading.
#
# Before changing the process, the next trial should compare the chosen combination
# with the current process in new randomized parts. The existing twelve rows estimate
# the interaction, but confirmation is a separate question. If the new parts disagree
# with the prediction interval, investigate measurement, process drift, unit identity
# and the studied region before treating the discrepancy as a new effect.
#
# ## Answer
#
# This example is intentionally small enough to inspect by hand. A reviewer can open the
# data sheet, match each row to the design, compare the ANOVA and effects sheets, and then
# read the warnings before accepting the interpretation. The HTML controls are convenient
# for asking follow-up questions about factor settings, while the Markdown file remains
# easy to diff in version control. PDF is a snapshot for a meeting, not a substitute for
# the source table. Excel is a working format, so keep the original report and do not
# overwrite observations without recording why a value changed. These distinctions help
# keep exploration, review and confirmation separate even when they begin from the same
# twelve measurements.
#
# A report does not establish causality by itself. The design and randomization protocol
# determine which conclusions the experiment supports. If the process was not randomized
# or if a part was measured repeatedly, the quality section must say so. Treat warnings
# as part of the result, not as formatting noise. A reproducible export should make it
# possible for another person to recover the input table, calculation choices and next
# action without relying on a private notebook state.
