# Limitations and assumptions

## Audience, scope and next steps

This page is for anyone who reads a `doe4all` result and needs to know what it does and
does not support: an experiment owner, analyst, statistician, reviewer or maintainer. It
is the one place that states each limitation in full. Other guides keep at most one
summary sentence and link to the matching section below.

The inputs to this page are the study brief, unit definitions, data, model and release
status that you plan to report. Its output is a checklist of conditions that a result
must meet before you describe it as a conclusion. The page covers the current release
line, including its sequential and Bayesian methods. It does not replace the method
guides, the API contracts or a review by a qualified statistician.

Next steps: return to the [Personal guide](personal.md), the
[Professional workflow](professional.md) or the [Advanced methods](advanced.md), or
check the [release state](engineering/release-state.md) before relying on a method.

## Release status and supported scope

The current release line is `0.11.1`. The project is alpha software, so public APIs
may change before `1.0.0`, with compatibility changes recorded in the change log. The
current release supports designed-experiment models, generalized linear models, mixed
models, response-surface models, documented design criteria, power and sample-size
calculations, observational adjustment tools, fixed-horizon A/B tests and the
sequential and Bayesian workflow described below. Check the API reference and the
[release state](engineering/release-state.md) before treating a method as a long-lived
interface.

The professional workflow uses the current planning, design, inference, audit,
interpretation and report APIs. A candidate design or setting is not adopted
automatically, and an independent confirmation does not make an unsupported causal or
sequential claim valid.

The [release state](engineering/release-state.md) page holds the release policy and the
support table. That page, not this one, is the source of truth for versions and security
support.

## Units and randomization

- `doe4all` does not infer randomization, independence or an experimental unit from row
  order, a row number or a unique run number. Keep the actual execution order in an
  explicit column such as `run`, and provide the assignment unit separately. A plan or a
  study card does not prove that an assignment was randomized or that a run was completed.
- The **experimental unit** is the smallest unit that could independently receive a
  treatment or factor setting. The **assignment unit** is the unit at which a factor was
  assigned, and it is supplied to `randomized_by`. A whole plot, tray, batch or cluster
  can be an assignment unit even when it contains several observations. The **analysis
  unit** is the independent unit represented by the model's error term.
- Repeated readings are not independent replicates just because they occupy separate
  rows. Repeated readings from one part do not become independent rows. Use the
  appropriate repeated, blocked or mixed-model structure, and carry the unit identifier
  on every row.
- A mapping to `randomized_by` documents the intended assignment unit. It does not prove
  that the assignment procedure was random.
- A missing experimental unit is a data-quality blocker. Do not count rows as independent
  replicates to work around it, and do not repair a missing identifier.
- The workflow assumes that factor settings, identifiers and responses are recorded at
  the right units, that the numerical response is finite, and that the declared
  randomization and model are defensible. The API checks structure and reports evidence;
  it does not reconstruct a missing protocol.
- A row order is meaningful only where a function documents it. In the Personal
  `compare_before_after` function, position `i` in `before` must belong to the same
  subject as position `i` in `after`. Everywhere else, omitting `order` means that the
  current row order is not interpreted as process order.

## Estimands and supported region

- Name the estimand before interpreting an estimate: for example a mean response
  difference, a conditional factor contrast, an average treatment effect (ATE), an
  average treatment effect among the treated (ATT), or a prediction for one new unit.
  The caller must state the response, the units and the factor or covariate support.
- Estimates and predictions apply to the recorded units, the declared population and the
  supported factor or covariate region. A row identifier, execution order or fitted value
  does not expand that support. Do not extrapolate silently, and correct or narrow any
  unknown categorical level or unsupported evaluation region.
- The sign of a contrast must be explicit. In `analyze_experiment`, a simple-effect
  `estimate` is `level1 - level2`, in the response's recorded units.
- A factorial interaction changes the meaning of a main effect. Read the conditional
  contrasts when the effect of one factor depends on another, instead of reporting a
  marginal average that can hide opposite changes.
- A practical threshold answers whether a change matters. It does not replace an interval
  or a randomization argument.
- A missing cell, an unsupported candidate setting or a factor that varies inside its
  declared assignment unit is a reason to review the data. It is not a reason to fill or
  drop observations silently.

## Uncertainty and model assumptions

- Confidence intervals expose sampling uncertainty. They do not remove process,
  measurement, missing-data, randomization or model uncertainty.
- A mean interval describes uncertainty for the fitted mean at a supported setting. A
  prediction interval also includes the variation of a new unit. Neither includes
  unrecorded process changes, measurement bias, missing-data uncertainty or a failed
  causal assumption.
- A model formula represents the recorded design. It is not a causal guarantee. A
  full-rank matrix can still describe a biased or confounded assignment, and a small
  residual does not establish that a factor was randomized or that the model will
  extrapolate outside the observed region.
- Quantify uncertainty at the independent unit. For clustered data, resample or validate
  whole clusters, not individual rows. A bootstrap interval should refit nuisance models
  when their estimation is part of the uncertainty target.
- Leave-one-unit-out validation is a predictive check. It is not proof of randomization
  or causality.
- Multiple comparisons, model selection on the same data, adaptive stopping and repeated
  looks at a response require an adjusted analysis plan. If terms were selected with the
  same data, mark the interpretation as model-selected so that the result remains
  exploratory. A fixed-horizon result does not become a valid sequential result by
  reading it early or late.
- A confirmation on new units is a separate estimate, not a second look at the original
  rows. Record its protocol, factor support, losses, uncertainty and decision alongside
  the original report. If confirmation fails, keep the original finding exploratory and
  investigate process, measurement and unit assumptions.

## Missing data and data-quality blockers

- Rank deficiency, missing cells, zero residual degrees of freedom, failed convergence,
  non-finite values and absent overlap are data or design blockers. Read the warning or
  result status and correct the input. Do not turn a `NaN` into a zero and do not drop a
  row silently.
- The audit preserves missing or non-finite rows in `excluded_rows`, names the affected
  estimands in each issue, and blocks interpretation when a required unit, cell or model
  term is unavailable. It never repairs a missing identifier, infers randomization from
  shuffled rows, or turns a data-quality blocker into a successful-looking estimate.
- A warning is not proof that a measurement is bad. Do not delete an influential
  observation without a documented reason and a sensitivity comparison, and keep the
  original fit as the reference.
- Some functions analyze complete cases where their documentation says so. Count the rows
  that the analysis excluded and retained yourself, because not every result records the
  number. Any exclusion needs an explicit missing-data rule.
- The Personal functions reject missing values and non-finite values. They do not impute
  or repair a result list.
- Missing outcomes and losses need a stated model, and sensitivity analyses should cover
  plausible departures from it.

## Observational and causal claims

- A causal interpretation of an adjusted difference requires a well-defined treatment,
  sufficient overlap and adjustment for all common causes of treatment and outcome.
  Observed balance alone cannot verify these assumptions.
- State at least these conditions: **consistency**, so that the recorded treatment
  corresponds to a well-defined intervention and outcome version; **exchangeability**,
  so that after the declared baseline covariates the potential outcomes are independent
  of treatment; **positivity**, so that every target subgroup has a meaningful chance of
  each treatment; **no interference** and correct timing, so that one unit's treatment
  does not change another's outcome in a way the model ignores and covariates are
  measured before treatment; and a stated model for **missing outcomes**.
- An overlap check cannot establish population positivity, but a visible support failure
  blocks an unsupported estimate. The observational report distinguishes ATE from ATT,
  reports overlap and balance, and stops when the requested target lacks support.
- Matching, weighting and AIPW do not turn voluntary treatment into randomization. A
  hidden confounder can produce a precise but wrong estimate. Matching describes the
  matched treated units, and bounding propensity scores keeps every row but may
  introduce bias.
- For a randomized experiment, causal interpretation requires a defined intervention,
  valid assignment at the declared assignment unit, consistency of the treatment version,
  no interference that invalidates the unit-level contrast, and an analysis that
  respects the design. Blocking, clustering and attrition change the variance and
  sometimes the target population.
- A difference-in-differences analysis needs a defensible comparison group, treatment
  timing, no anticipation for the specified window and a parallel-trends argument. A
  nonsignificant pre-period result does not prove parallel trends. It reports only what
  that diagnostic could detect. Placebo dates and alternative comparison groups are
  sensitivity analyses, and they do not turn a weak design into a randomized experiment.
- The staggered-adoption module is a first fixed-panel delivery for permanent
  interventions. A reversible treatment is outside it. A period without a valid
  comparison group stays unestimated, and the result warns when there are few clusters.
  See [staggered-adoption difference-in-differences](advanced.md#staggered-adoption-difference-in-differences).
- `doe4all` does not automatically enable DAG-based identification, instrumental
  variables, regression discontinuity, synthetic control, Double Machine Learning or
  automatic heterogeneous-effect claims. These methods need separate validation of
  identification assumptions, support, leakage, placebo behavior and uncertainty. Do not
  describe an exploratory implementation of one of them as a supported estimator. Use an
  identification brief to document the intervention, target population, estimand, timing,
  comparison group and the evidence that would make the conclusion doubtful.
- The package does not certify causal identification.

## Power, simulation and optimization

- Power and simulation results are conditional on the supplied effect, noise, allocation,
  loss, model and number of simulations. Monte Carlo bounds describe simulation error,
  not uncertainty about the real effect. Increase the simulation count only after
  choosing a credible scenario. More simulations cannot fix a wrong unit or estimand.
- A failed fit or comparison counts as a non-rejection, so the reported rate uses all
  attempts, and failure counts stay visible in the result. Investigate any warning before
  using the estimate to plan a study. A bootstrap interval reports failed resamples and
  requires at least two successful finite estimates.
- A design whose model matrix is rank deficient, aliased or saturated cannot support a
  power calculation. Change the design or the model first.
- Adaptive power simulation is conditional on the same analysis callback and alpha as at
  closeout. Stopping uses a correction for all scheduled looks, and validation failures
  count against operational power.
- Predictive assurance depends on planning distributions that the caller estimated from
  external information. The Wilson limits describe Monte Carlo error, and the power
  percentiles summarize uncertainty in those inputs.
- Budget, measurement, investment and sensitivity tools solve the objective that was
  supplied under stated effect, noise, allocation and cost assumptions. They do not
  optimize the manufacturing process. Driver rankings are descriptive and depend on the
  chosen ranges. Inspect failed cells before using grid averages.
- Optimization chooses among the supplied candidates for the supplied model and
  criterion. It does not prove a global process optimum, discover a causal optimum,
  validate a process limit or an unsafe setting, or replace an independent confirmation.
  Reject a candidate that violates physical limits, costs, safety or the assignment unit
  even if its criterion is better.
- A design with no residual degrees of freedom cannot estimate noise or provide the
  planned uncertainty. Add replication or simplify the model. A response-surface setting
  needs confirmation on new units, especially near a boundary or after model selection.
- Mixture and desirability optimizers are conditional on their fitted model and bounds.
- Do not claim a performance improvement without a representative measurement, and report
  the actual limits and seed.

## Sequential, Bayesian and adaptive methods

- The [sequential and Bayesian workflow](sequential.md) is part of the released line. It
  keeps the fixed-horizon analysis as the default and marks unscheduled or uncalibrated
  looks as exploratory. Read its [API page](api/sequential.md) and the
  [decision-rule examples](examples/decision-rules.md) for the inputs it expects.
- Do not present an unsupported or uncalibrated sequential, Bayesian, adaptive or causal
  method as a stable conclusion. Keep those methods exploratory.
- The package does not certify Bayesian posterior calibration or sequential error
  control for unsupported methods. Keep that work outside a stable conclusion until it is
  separately validated. Consult the [release state](engineering/release-state.md) first.

## Personal comparisons

- The four `doe4all.personal` functions are a screening shortcut for a small, low-stakes
  comparison. They do not replace a study plan, a formal analysis or professional advice.
  They do not create an assignment order, randomize rows, identify the experimental unit,
  check whether an assignment was fair, or prove that one choice caused a change.
- The labels `clear`, `likely` and `unsure` come from simple calculations. They are not
  the probability that a choice is correct, and they do not measure practical importance.
  A no-difference result does not prove equality. An `unsure` answer means that the data
  do not separate the observed gap from ordinary variation well enough for this shortcut.
  A `clear` label does not establish causality, generalize to a new population, or show
  that the difference is useful.
- `compare_options` treats separate option lists as independent. It does not model
  pairing, repeated people, batches, clusters or carry-over. Time order, changing
  conditions and selective recording can bias the result, and two observations per
  option are rarely enough. With several options the best-versus-runner-up comparison is
  exploratory and does not adjust for all comparisons made.
- `compare_before_after` pairs values by position. Do not sort, drop or reorder one
  sequence without applying the same operation to the other. It does not verify subject
  identity or separate the change from a time trend, regression to the mean, learning,
  seasonality or another event. Without a control or a defensible assignment, the change
  is not automatically a causal effect.
- `compare_settings` needs a complete, repeated two-choice grid, and it does not infer or
  repair missing combinations. It treats rows as independent and accepts no unit IDs. Its
  effects are compact screening summaries and not a replacement for a prespecified model,
  a design audit or an adjusted multiple-comparison analysis.
- `how_many_trials` is a simple two-option, equal-allocation, two-sided calculation
  targeting about 80% power at a 5% threshold, and it returns a count per option. It does
  not account for missing trials, unequal allocation, paired measurements, multiple
  settings, clusters, batches, non-independent observations, nonnumeric outcomes or
  repeated decisions while data arrive.
- If the question affects a medical, financial, safety-critical or professional decision,
  stop at this shortcut and use an appropriate qualified design and review.

## How results signal limits

A result can be valid, valid for the retained data only, or unavailable. The behavior
below lets a reader tell them apart.

- Many invalid schemas, non-finite inputs, non-estimable required terms and missing
  residual degrees of freedom block an estimate with a `TypeError`, `KeyError` or
  `ValueError`. The messages do not yet follow one uniform wording, so verify your inputs
  before you call a function.
- A calculation that can still return a useful but limited result keeps the limitation in
  the result. For example, `AnalysisResult.warnings` records randomization-unit problems,
  missing cells, non-estimable columns and unavailable comparisons.
- An undefined numerical quantity is represented as `NaN` and not converted to a
  finite-looking value. A targeted `UserWarning` identifies an expected degeneracy that
  the caller should investigate. Many aggregations silently skip `NaN`, so check for it
  before summarizing.
- Exceptions are caught only when a simulation or diagnostic contract defines how the
  failure is represented. Unexpected exceptions and unexpected warnings propagate.

| Condition | Public behavior |
| --- | --- |
| Zero variation in an F test | The F statistic and p-value are `NaN`, and a `UserWarning` says the test is undefined. |
| Zero Lenth pseudo standard error | `LenthResult` keeps `pse=0` and returns `NaN` margins and no active effects, with a warning. |
| Failed GLM comparison in power simulation | The comparison counts in `PowerResult.n_failed` and emits one summary warning. |
| Unexpected GLM runtime warning | The warning stays visible to the caller. |
| Complete separation of covariates | The standardized mean difference is `NaN`, a warning identifies the separation, and `table.attrs["separated"]` marks it. |

Power and adaptive simulation results report attempts separately from valid studies. A
failed study is not a successful non-effect without its failure count. Contributor rules
for warnings and failures are kept in the
[warnings and failures record](https://github.com/JEstebanMejiaV/doe4all/blob/main/engineering-records/warnings-and-failures.md).
