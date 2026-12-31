# Reports and data library

`doe4all` separates statistical calculation from presentation. Build one
`ExperimentReport` and choose the output format afterward. The report reuses the same
audit, ANOVA, comparisons, intervals and decision in every exporter.

```python
import doe4all as doe

case = doe.case_study("process")
report = doe.build_report(
    case.data,
    response=case.response,
    factors=case.factors,
    title="Molding process: 12 runs",
    measurement_unit="MPa",
    units=case.units,
    unit="part",
    run="run",
    order="run",
)

report.to_markdown("report.md")
report.to_html("report.html")       # self-contained HTML with tables and figures
report.to_pdf("report.pdf")         # static figures
try:
    report.to_excel("report.xlsx")  # data, results and warnings sheets
except ImportError:
    print("Install openpyxl or xlsxwriter for Excel export")
```

Markdown and HTML do not require an additional export package. PDF needs matplotlib,
and Excel needs a pandas writer such as `openpyxl` or `xlsxwriter`. If those packages
are not installed, `build_report` and `report.to_markdown()` still work; the error is
limited to the exporter that needs the missing dependency.

## Report contents

The report keeps the design, data quality, model, ANOVA when estimable, effects,
interactions, comparisons, assumptions, interpretation and next trial together. It
also includes one table for confidence intervals of the mean and another for a new
observation. The second interval is wider because it includes the variation of an
individual unit.

The available figures are `pareto`, `normal`, `half_normal`, `main_effects`,
`interaction`, `residuals`, `influence`, `contour`, `surface` and `confounding`.
`contour` and `surface` accept `units`, `fixed` and `region`; those values are written
into the figure so a static export does not lose the context of the view.

```python
report.figure(
    "contour",
    units={"temperature": "°C", "pressure": "bar", "strength": "MPa"},
    fixed={"pressure": 15},
    region={"temperature": (140, 190), "pressure": (5, 25)},
)
```

The HTML report also includes a dependency-free explorer for the first two numeric
factors. Sliders update the predicted response while the units, fixed values and
studied region remain visible.

## Reproducible cases

The `doe4all.data` library includes `process`, `field` and `digital_product` as
simulated cases with their seeds preserved, plus `iris_real` as a small authorized
real-data subset. Every case has a table, dictionary, provenance, license, units and
expected result:

```python
from doe4all.data import case_metadata, case_dictionary, list_cases, load_case

print(list_cases())
data = load_case("process")
print(case_metadata("process"))
print(case_dictionary("process"))
```
