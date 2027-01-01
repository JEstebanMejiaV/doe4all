# Fixed-horizon A/B tests

`doe4all.ab` provides a local, service-free workflow with separate planning,
assignment, observation, auditing and analysis steps. The original assignment stays in
the `variant` column; exposure and outcomes are recorded separately.

## Plan

Declare the control, variants, allocation, assignment unit, metric, baseline, minimum
detectable effect, power, alpha and contrast family before looking at results.

```python
import doe4all as doe

metric = doe.MetricSpec(
    "purchase",
    kind="conversion",
    response="outcome",
    direction="higher",
    window_days=7,
    aggregation="unit",
    minimum_benefit=0.002,
)
plan = doe.plan_ab_test(
    ["control", "B", "C"],
    control="control",
    allocation={"control": 0.5, "B": 0.25, "C": 0.25},
    baseline_rate=0.04,
    minimum_detectable_effect=0.004,
    power=0.80,
    alpha=0.05,
    metrics=[metric],
    eligible_traffic_per_day=10_000,
    observation_window_days=7,
)
print(plan.to_frame())
print(plan.sensitivity)
```

The plan reports target observations per variant, total assignments, an assignment
window when eligible traffic is known, the outcome window and a sensitivity table for
baseline and effect assumptions. The MDE used for sizing is separate from the minimum
benefit required for adoption.

## Assign and observe

Assignments can be generated locally or imported from another system. The generated
table contains assignment, exposure and outcome fields without requiring a traffic
distribution service.

```python
assignment = doe.assign_variants(100_000, plan=plan, seed=42)
external = doe.import_assignment(
    assignment[["unit_id", "variant"]],
    unit_column="unit_id",
    variant_column="variant",
)
exposures = external[["unit_id", "variant"]].rename(columns={"variant": "exposure_variant"})
exposures["exposed_at"] = "2027-01-01"
assignment = doe.record_exposure(external, exposures)
outcomes = external[["unit_id"]].copy()
outcomes["outcome"] = outcomes["unit_id"].astype(int).mod(25).eq(0)
outcomes["outcome_at"] = "2027-01-05"
assignment = doe.record_outcomes(assignment, outcomes)
```

Keep assignment by unit and experiment when rows are reordered or new outcome rows arrive.
A crossover is evidence about exposure, not a reason to silently replace the original
intention-to-treat assignment.

## Audit

```python
audit = doe.audit_ab_test(assignment, plan, run_aa=True)
print(audit.status)
print(audit.srm)
print(audit.losses)
print(audit.warnings)
```

The audit checks duplicate and conflicting assignments, sample-ratio mismatch (SRM),
variant crossovers, differential outcome loss, pending outcomes and impossible or late
dates. With `run_aa=True`, it also records the A/A result in `audit.aa`. A serious
quality issue produces `review_data` rather than an adoption decision.
Run an A/A check before the primary test when the protocol calls for it:

```python
print(doe.aa_test(assignment, variant_column="variant", outcome_column="outcome"))
```

With aggregated data, checks that require individual identifiers are reported as
unavailable instead of being inferred from row order.

## Estimate and decide

```python
result = doe.analyze_ab_test(assignment, plan, audit=audit)
print(result.contrasts)
print(result.decision)
print(result.recommendation)
```

Conversion contrasts use a score-based Wilson/Newcombe interval. Mean contrasts use
Welch's test and interval. Prespecified multiple contrasts receive Holm-adjusted
p-values and simultaneous intervals. Relative effects are reported when their control
base is nonzero; with a zero base the absolute effect remains available and the
relative effect is explicitly undefined. Unplanned segment analyses can be marked
exploratory by using a separate `MetricSpec` or a separate analysis table.

The result distinguishes `adopt`, `reject`, `inconclusive` and `review_data`:

- **Adopt** requires the primary benefit to clear its practical margin and the guardrails
to remain within their harm margins.
- **Reject** requires evidence against the agreed benefit or evidence of guardrail harm.
- **Inconclusive** means the fixed horizon left relevant uncertainty.
- **Review data** means assignment, exposure, loss or timing quality must be explained.

For three or more variants, include a B-versus-C claim in `prespecified_contrasts`; a
control-only family cannot support that unplanned comparison. Rename the control only
before planning. The analysis always uses the declared original assignment.
