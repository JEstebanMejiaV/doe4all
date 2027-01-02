# Professional workflow

## Audience

This guide is for an experiment owner, statistician, engineer or reviewer who needs a
traceable path from a study question to a decision. It assumes that the team can define
what receives an assignment, what is measured, and which contrast matters before data
collection.

## Inputs

Prepare:

- a study question, target population and physical factor region;
- factor levels, a response, measurement units and a useful effect threshold;
- a budget, a reproducible seed and an analysis plan;
- the experimental unit, assignment unit and analysis unit;
- an execution record containing the planned settings, the actual execution order, unit
  identifiers and measurements; and
- a confirmation protocol that uses new independent units.

The API represents the study brief with `StudySpec` and `FactorSpec`. The data table is
still the source of measured values. A study card does not prove that an assignment was
randomized or that a run was completed.

## Outputs

The workflow produces a versioned study card, comparable design candidates, an exported
run sheet, an analysis result, an audit with data-quality findings, a report, a structured
decision and a separate confirmation result. Each conclusion retains its estimate,
interval, source table and next action where the API provides one.

## Assumptions and unit definitions

Use these terms consistently:

- The **experimental unit** is the smallest unit that could independently receive a
  treatment or factor setting. In the example, it is one `part`.
- The **assignment unit** is the unit at which a factor was assigned. It is supplied to
  `randomized_by`, for example `{"temperature": "part"}`. A whole plot, tray, batch or
  cluster can be an assignment unit even when it contains several observations.
- The **analysis unit** is the independent unit represented by the model's error term. A
  single strength measurement per part makes `part` the analysis unit here. Repeated
  readings from one part do not become independent rows; use the appropriate repeated,
  blocked or mixed-model structure instead.

The workflow assumes that factor settings, identifiers and responses are recorded at the
right units. The API checks structure and reports evidence. See
[Limitations and assumptions](limitations.md#units-and-randomization) for the full
statement.

## Limitations

`doe4all` does not infer randomization from row order, so keep the execution order in an
explicit column and the assignment unit separately. The full statements on units,
uncertainty, data-quality blockers and the exploratory boundary for sequential and Bayesian
methods are on
[Limitations and assumptions](limitations.md).

## 1. Write the study brief

`StudySpec` is the pre-data record. Put confirmatory terms in `preplanned` and label
alternatives as `exploratory`. Save the card before choosing a run sheet so that later
analysis cannot silently change the question, units, limits or useful effect.

```python
from pathlib import Path

import numpy as np
import pandas as pd
import doe4all as doe

study = doe.StudySpec(
    question="Which temperature and pressure produce the strongest part?",
    population="Parts made on the production line during the study window",
    region="140-190 C and 5-25 bar",
    factors={
        "temperature": doe.FactorSpec(
            "temperature", levels=(150, 180), limits=(140, 190)
        ),
        "pressure": doe.FactorSpec("pressure", levels=(10, 20), limits=(5, 25)),
    },
    experimental_unit="part",
    measurement_unit="MPa",
    response="strength",
    direction="higher",
    effect=5,
    budget=12,
    seed=7,
    analysis_plan="temperature * pressure; audit part and declared run before interpretation",
    preplanned=("temperature-pressure interaction",),
    exploratory=("alternative model terms",),
)

assert study.factor_names == ("temperature", "pressure")
assert study.save_json("professional-study.json").is_file()
```

The brief names a higher-is-better estimand and a five-MPa practical threshold. It does
not claim that every observed difference is causal: that depends on the assignment
protocol and the unit structure recorded during execution.

## 2. Compare designs under the same brief

Use `propose_designs` to compare candidates in the declared region and budget. Inspect
residual degrees of freedom, pure-error degrees of freedom, aliases and limitations
before selecting a run sheet. `within_budget` is a feasibility result, not a power
claim.

```python
comparison = doe.propose_designs(study, objective="interaction")
metrics = comparison.to_frame()
assert {"alternative", "within_budget", "residual_df", "pure_error_df"} <= set(
    metrics.columns
)
assert metrics["within_budget"].any()
print(metrics[["alternative", "runs", "within_budget", "residual_df", "pure_error_df"]])
comparison.save_csv("professional-design-comparison.csv")

selected = next(
    item for item in comparison.alternatives if item.name == "full factorial"
)
planned = selected.design.copy()
assert set(("run", "replicate", "temperature", "pressure")) <= set(planned.columns)
doe.save_design_csv(planned, "professional-run-sheet.csv")
```

The selected full factorial has all four factor combinations and replicated parts. The
`run` column is the planned execution sequence. The `replicate` label identifies a
planned repeat within a cell; it is not evidence of independent assignment by itself.
For a hard-to-change factor, use a split-plot or blocked design and carry its whole-plot
identifier into the analysis rather than treating sub-plot rows as independent.

## 3. Record execution without changing the unit structure

The following block simulates measurements so that the example can run without network
access. In a real study, replace only the response-generation block with the recorded
measurements and retain the original run sheet, assignment log and unit identifiers.
The final shuffle is deliberate: row order is not used as execution order.

```python
# `part` identifies independently manufactured parts. `run` remains the explicit
# execution order even after the table is stored in another row order.
executed = planned.copy()
executed["part"] = np.arange(1, len(executed) + 1)
cell_means = {
    (150, 10): 50.0,
    (180, 10): 58.0,
    (150, 20): 62.0,
    (180, 20): 54.0,
}
rng = np.random.default_rng(11)
executed["strength"] = [
    cell_means[(temperature, pressure)] + rng.normal(0, 0.5)
    for temperature, pressure in zip(executed["temperature"], executed["pressure"])
]
executed = executed.sample(frac=1.0, random_state=29).reset_index(drop=True)

assert executed["part"].is_unique
assert executed["run"].nunique() == len(executed)
assert np.isfinite(executed["strength"]).all()
```

Here the experimental, assignment and analysis units all happen to be `part`, but they
are still different concepts. If one part has several readings, keep the part ID on each
row and choose an analysis that uses the part-level error term. If settings are assigned
to trays or batches, map each factor to that assignment identifier in `randomized_by`.

## 4. Recognize, audit, analyze and interpret

`diagnose_experiment` is the convenience entry point that connects design recognition,
`audit_experiment`, `analyze_experiment` and `interpret_analysis`. Pass the assignment
mapping and the planned design explicitly. The mapping identifies the unit at which the
factor was assigned; it does not prove that the assignment procedure was random.

```python
diagnosis = doe.diagnose_experiment(
    executed,
    study=study,
    response="strength",
    factors=["temperature", "pressure"],
    planned_design=planned,
    unit="part",
    run="run",
    randomized_by={"temperature": "part", "pressure": "part"},
    practical_difference=5,
    candidate={"temperature": 150, "pressure": 20},
    measurement_unit="MPa",
)

analysis = diagnosis.analysis
audit = diagnosis.audit
decision = diagnosis.interpretation
assert analysis is not None
assert not audit.blockers
assert set(audit.plan_comparison["status"]) == {"observed"}
assert {"estimate", "lower", "upper"} <= set(analysis.comparisons.columns)
assert any(claim.source.startswith("comparisons") for claim in decision.claims)
print("decision:", decision.decision)
print("next action:", decision.next_action)
print(analysis.comparisons[["factor", "estimate", "lower", "upper"]])
```

Read conditional effects when an interaction is present. A marginal temperature average
can hide opposite temperature changes at the two pressures. The comparison table keeps
an estimate and simultaneous interval for each conditional contrast. `audit.estimability`
records observed and missing cells, while `audit.issues` records unit, plan, missingness
and range findings with affected terms and recommended corrections.

A missing unit is a blocker, not a reason to count rows as independent replicates:

```python
blocked_audit = doe.audit_experiment(
    executed.drop(columns="part"),
    response="strength",
    factors=["temperature", "pressure"],
    run="run",
)
assert "missing_experimental_unit" in blocked_audit.issue_codes
assert not blocked_audit.usable_for_interpretation
print(blocked_audit.summary())
```

The audit keeps `blocked_audit.excluded_rows` and issue evidence available for review. It
never repairs a missing identifier, infers randomization from the shuffled rows, or
turns a data-quality blocker into a successful-looking estimate.

## 5. Audit process order and sensitivity

A structural audit checks units and estimability. A fit audit checks residuals, influence,
blocks and a declared execution order. Pass `order="run"`; omitting it means that the
current DataFrame row order is intentionally not interpreted as process order.

```python
fit = doe.fit(executed, "strength", "temperature * pressure")
fit_audit = doe.audit_fit(fit, run="run", order="run")

sensitivity = doe.sensitivity_analysis(fit, excluded=[0])
assert "influential" in fit_audit.diagnostics
assert {"full_estimate", "sensitivity_estimate", "change"} <= set(sensitivity.columns)
print(fit_audit.summary())
print(sensitivity.head())
```

Keep the original fit as the reference. Investigate an influential or large-residual
observation, document the reason for any exclusion, and use the sensitivity table to
show how the estimate changes. The presence of a warning changes the decision path; it
does not authorize silent deletion.

## 6. Build one report from the reviewed results

Build the report from the objects already reviewed. Supplying `analysis`, `audit`,
`fit_result` and `interpretation` prevents the Markdown, HTML, PDF and Excel renderers
from silently using different calculations. Markdown works without optional exporters.

```python
report = doe.build_report(
    executed,
    response="strength",
    factors=["temperature", "pressure"],
    study=study,
    analysis=analysis,
    audit=audit,
    fit_result=fit,
    interpretation=decision,
    title="Molding process: professional workflow",
    measurement_unit="MPa",
    units={"temperature": "C", "pressure": "bar", "strength": "MPa"},
    region={"temperature": (140, 190), "pressure": (5, 25)},
    candidate={"temperature": 150, "pressure": 20},
    practical_difference=5,
    randomized_by={"temperature": "part", "pressure": "part"},
    unit="part",
    run="run",
    order="run",
)
report.to_markdown("professional-report.md")
assert Path("professional-report.md").is_file()
assert report.analysis is analysis
assert report.audit is audit
assert report.interpretation is decision
assert "warnings" in report.tables
```

The report contains design, data quality, model, effects, intervals, assumptions,
interpretation and next-trial material. Keep the mean confidence interval separate from
the prediction interval for a new unit. The latter includes unit-to-unit variation and
is the relevant uncertainty when the decision concerns another part.

## 7. Make the decision explicit

Use the structured decision rather than copying a sentence from a rendered report. A
`confirm` result means that the declared practical rule and available diagnostics support
sending the candidate to a new-unit check. It does not mean that the candidate has
already been adopted. `review_data`, `inconclusive`, `expand` and `exploratory` require
their stated next actions before a confirmatory claim is made.

```python
assert decision.decision in {
    "confirm",
    "expand",
    "review_data",
    "inconclusive",
    "exploratory",
}
assert decision.next_action
print(decision.summary())
```

If terms were selected with the same data, call `interpret_analysis` with
`model_selected=True` or `selection_on_same_data=True` so the result remains explicitly
exploratory. Do not convert a data-quality warning, an unsupported estimand or a
post-hoc model choice into a stable decision.

## 8. Confirm on independent units

Use new parts and a predeclared contrast. The candidate is the 150 C, 20 bar setting, so
this confirmation keeps pressure fixed at 20 bar and compares temperature on six new
parts. Passing only `temperature` to the confirmation analysis is intentional: it states
the conditional estimand being confirmed instead of pretending that the incomplete
confirmation table can estimate the original two-factor interaction.

```python
confirmation = pd.DataFrame(
    {
        # Storage order is predeclared for a stable directional contrast label.
        # `run`, not row position, records the actual execution order.
        "run": [3, 1, 5, 2, 6, 4],
        "part": [101, 102, 103, 104, 105, 106],
        "temperature": [150, 150, 150, 180, 180, 180],
        "pressure": [20, 20, 20, 20, 20, 20],
        "strength": [63.0, 62.0, 64.0, 55.0, 54.0, 56.0],
    }
)

confirmation_diagnosis = doe.diagnose_experiment(
    confirmation,
    study=study,
    response="strength",
    factors=["temperature"],
    unit="part",
    run="run",
    randomized_by={"temperature": "part"},
    practical_difference=5,
    candidate={"temperature": 150, "pressure": 20},
    measurement_unit="MPa",
)
assert confirmation_diagnosis.analysis is not None
assert not confirmation_diagnosis.audit.blockers
assert confirmation_diagnosis.decision == "confirm"

held_out = doe.cross_validate_by_unit(
    confirmation, "strength", "temperature", "part"
)
assert set(held_out["unit"]) == set(confirmation["part"])
print(confirmation_diagnosis.interpretation.summary())
print("independent-unit RMSE:", np.sqrt(held_out["squared_error"].mean()))
```

This is a separate estimate on new units, not a second look at the original rows. The
leave-one-unit-out result is an additional predictive check, not proof of randomization
or causality. Record the confirmation protocol, its factor support, losses, uncertainty
and decision alongside the original report. If confirmation fails, keep the exploratory
finding and investigate process, measurement and unit assumptions before changing the
study conclusion.

## Next step

Archive the study JSON, selected run sheet, assignment record, measured data, audit
findings, report and confirmation result together. A reviewer should be able to trace
every decision from the question and unit definitions through the planned design, actual
execution, estimate, interval, blocker list and independent check. For lower-level
contracts, use the [planning API](api/planning.md), [inference API](api/inference.md),
[audit implementation API](api/analysis.md) and [report API](api/report.md). For model,
causal and optimization assumptions beyond this workflow, continue to the Advanced
methods route.
