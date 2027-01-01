# Staggered-adoption difference-in-differences

`doe4all.causal` provides the first fixed-panel delivery for advanced causal
inference. It is intended for permanent interventions that different units adopt at
different periods. The API reports group-time effects and keeps periods without a
valid comparison group unestimated.

## Validate the panel

The panel must have one row per unit and period. Treatment must be permanent. You can
supply a time-varying treatment column or an `adoption` column with the first adoption
period.

```python
import doe4all as doe
import pandas as pd

rows = []
for store, first_adoption in [(1, 2), (2, None), (3, 3)]:
    for month in range(4):
        rows.append(
            {
                "store": store,
                "month": month,
                "first_adoption": first_adoption,
                "treated": first_adoption is not None and month >= first_adoption,
                "region": f"region-{store}",
                "sales": 100 + store + month,
            }
        )
data = pd.DataFrame(rows)

panel_audit = doe.validate_panel(
    data,
    unit="store",
    time="month",
    outcome="sales",
    treatment="treated",
    adoption="first_adoption",
)
print(panel_audit.summary())
print(panel_audit.missing_periods)
```

The audit reports duplicate rows, missing periods, treatment reversals and possible
anticipation windows. A missing period is not silently filled. A reversible treatment
is outside this first delivery.

## Estimate cohort and event-time effects

```python
result = doe.staggered_did(
    data,
    unit="store",
    time="month",
    outcome="sales",
    treatment="treated",
    cluster="region",
    comparison="not_yet_treated",
    anticipation_periods=1,
    min_clusters=5,
)

print(result.att_gt)
print(result.event_study)
print(result.cohort_effects)
print(result.warnings)
```

For each adoption cohort and period, the result shows the ATT, confidence interval,
treated and control unit counts, cluster counts, comparison composition and a reason
when the effect is unavailable. `comparison="never_treated"` restricts controls to
units that never adopt. `comparison="not_yet_treated"` allows never-treated and units
that have not adopted at that period. Standard errors are clustered at the declared
assignment level. The result warns when there are few clusters.

Effects are aggregated by time since adoption with cohort weights. A nonsignificant
pre-period result does not prove parallel trends; it only reports what this diagnostic
could detect.

```python
import matplotlib.pyplot as plt

doe.plot_event_study(result)
plt.show()
```

## Placebo periods and comparison sensitivity

```python
placebos = doe.placebo_test(
    data,
    placebo_periods=[0, 1],
    unit="store",
    time="month",
    outcome="sales",
    treatment="treated",
)
print(placebos)

never_treated = doe.staggered_did(
    data,
    unit="store",
    time="month",
    outcome="sales",
    treatment="treated",
    comparison="never_treated",
)
```

Placebo dates and alternative comparison groups are sensitivity analyses. They do not
turn a weak design into a randomized experiment. Record which population and control
rule each estimate uses.

## First-delivery limits

This module does not yet enable DAGs, instrumental variables, regression discontinuity,
synthetic control, Double Machine Learning or heterogeneous-effect claims automatically.
Those methods need separate validation of identification assumptions, support, leakage,
placebo behavior and uncertainty. Use an identification brief to document the
intervention, target population, estimand, timing, comparison group and evidence that
would make the conclusion doubtful before enabling an extension.
