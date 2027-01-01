# Sequential and Bayesian experimentation API

The sequential module keeps the fixed-horizon A/B workflow as the default and exposes
precision adjustment, scheduled monitoring, Bayesian decisions, staged response-surface
helpers and shareable reports as explicit options. The main declarations are:

- [`SequentialProtocol`](../sequential.md#choose-one-analysis-option), which records the
  assignment unit, metric definitions, option and decision rules.
- `MonitoringPlan` and `MonitoringState`, which record scheduled information fractions,
  alpha spending, boundaries and accepted looks.
- `BayesianResult`, which records assignment-unit counts, beta posteriors, threshold
  probabilities, credible intervals, expected losses and sensitivity rows.
- `SequentialReport`, which renders protocol, data quality, estimates, decisions,
  limitations and next action as Markdown or HTML.

## Protocol, validation and metric aggregation

::: doe4all.sequential
    options:
      members:
        - ExploratoryStatus
        - SequentialProtocol
        - PostTreatmentCovariateError
        - RatioMetricSpec
        - RatioMetric
        - RatioAggregation
        - RatioMetricResult
        - RatioAnalysis
        - PanelIssue
        - AssignmentPanelValidation
        - PanelValidation
        - aggregate_ratio_metric
        - aggregate_ratio_metric_data
        - analyze_ratio_metric
        - ratio_metric_analysis
        - analyze_ratio
        - validate_assignment_panel
        - validate_assignment_unit_panel
        - validate_panel

## Precision adjustment

::: doe4all.sequential.PrecisionResult
::: doe4all.sequential.precision_adjust
::: doe4all.sequential.cuped_adjust
::: doe4all.sequential.analyze_precision

## Planned monitoring

::: doe4all.sequential
    options:
      members:
        - validate_review_schedule
        - lan_de_mets_alpha_spending
        - lan_de_mets_spending
        - obrien_fleming_boundaries
        - MonitoringPlan
        - plan_monitoring
        - MonitoringLook
        - MonitoringState
        - MonitoringStateRecord
        - MonitoringResult
        - update_monitoring
        - AAMonitoringResult
        - AAMonitoringSimulation
        - AASimulationResult
        - simulate_aa_monitoring
        - simulate_aa_false_positive_rates
        - aa_monitoring_simulation
        - aa_false_positive_rates
        - compare_fixed_closeout_to_naive_peeking
        - compare_fixed_closeout_naive_peeking
        - fixed_closeout_vs_naive_peeking
        - independent_boundary_reference
        - reference_monitoring_boundaries
        - independent_obrien_fleming_boundaries
        - MonitoringBoundaryReference
        - check_monitoring_boundaries
        - compare_monitoring_boundaries
        - verify_monitoring_boundaries

## Bayesian decisions and confirmatory scope

::: doe4all.sequential.BayesianResult
::: doe4all.sequential.bayesian_decision
::: doe4all.sequential.combine_sequential_outputs
::: doe4all.sequential.evaluate_sequential_decision
::: doe4all.sequential.decide_sequential

A Bayesian stopping rule is confirmatory only when its calibration metadata supports the
rule. Without calibration, `BayesianResult.exploratory` is true and
`BayesianResult.error_controlled` is false. Multiple variants, segments and interim
reviews require a jointly calibrated procedure.

## Staged response-surface workflow

::: doe4all.sequential
    options:
      members:
        - StageRun
        - StageRunRecord
        - StageCorrection
        - StageCorrectionRecord
        - StageContinuation
        - StageProposal
        - StageHistory
        - SurfaceResult
        - ConfirmationResult
        - confirm_candidate
        - analyze_stage
        - analyze_response_surface
        - surface_analysis
        - open_stage_history
        - record_stage_run
        - propose_next_stage
        - correct_stage_run
        - correct_stage_value
        - append_stage_correction

## Reports

::: doe4all.sequential.SequentialReport
::: doe4all.sequential.build_sequential_report
::: doe4all.sequential.create_sequential_report
