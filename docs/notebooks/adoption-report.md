# Who is comparable?

ATE for all eligible units

Arm 1 — Start now. Arm 0 — Wait four weeks.

Status — sensitive

Missing endpoints use within-arm linear predictions conditional on baseline. Single imputation omits uncertainty, so intervals are withheld.

Matching reuses controls. Check their effective sample size even with excellent balance.

A sensitivity scenario changes the sign or the decision. Review its assumptions before acting.

## Propensity overlap before restriction

| arm | n | min_score | max_score | outside | excluded |
| --- | --- | --- | --- | --- | --- |
| 0 | 503 | 0.176 | 0.818 | 0 | 0 |
| 1 | 497 | 0.176 | 0.818 | 0 | 0 |

## Protocol

| item | value |
| --- | --- |
| eligibility | Active users at launch |
| baseline | 2026-01-01 |
| treatment | adopted |
| intervention | Start now |
| alternative | Wait four weeks |
| covariates | experience |
| follow_up | week 4 |
| outcome | output |
| losses | No measurement at a scheduled visit |
| contrast | ATE |
| post_treatment | week_2 |
| assignment | Voluntary adoption on launch day |

## Analysis settings

| item | value |
| --- | --- |
| propensity | estimated logistic |
| level | 0.95 |
| seed | 0 |
| folds | 2 |
| bootstrap | 0 |
| decision_threshold | 3.5 |
| restriction | False |
| support_caliper |  |

## Losses by group and visit

| time | arm | total | observed | missing | missing_rate |
| --- | --- | --- | --- | --- | --- |
| week 2 | 0 | 503 | 459 | 44 | 0.0875 |
| week 2 | 1 | 497 | 433 | 64 | 0.1288 |
| week 4 | 0 | 503 | 397 | 106 | 0.2107 |
| week 4 | 1 | 497 | 388 | 109 | 0.2193 |

## Weights and effective sample size

| method | arm | n | used | discarded | ess | max_weight | p99_weight | above_10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IPW | 0 | 503 | 503 | 0 | 298.1471 | 5.4945 | 5.4945 | 0 |
| IPW | 1 | 497 | 497 | 0 | 289.674 | 5.6818 | 5.6818 | 0 |
| AIPW | 0 | 503 | 503 | 0 | 294.5945 | 5.9524 | 5.9524 | 0 |
| AIPW | 1 | 497 | 497 | 0 | 286.7172 | 6.122 | 6.122 | 0 |
| match_0.01 | 0 | 503 | 2 | 501 | 1.4113 | 409.0 | 0.0 | 2 |
| match_0.01 | 1 | 497 | 497 | 0 | 497.0 | 1.0 | 1.0 | 0 |
| match_0.05 | 0 | 503 | 2 | 501 | 1.4113 | 409.0 | 0.0 | 2 |
| match_0.05 | 1 | 497 | 497 | 0 | 497.0 | 1.0 | 1.0 | 0 |
| match_0.1 | 0 | 503 | 2 | 501 | 1.4113 | 409.0 | 0.0 | 2 |
| match_0.1 | 1 | 497 | 497 | 0 | 497.0 | 1.0 | 1.0 | 0 |

## Balance with the original pooled SD

| method | covariate | pooled_sd | before | after |
| --- | --- | --- | --- | --- |
| IPW | experience | 0.3837 | 1.6731 | 0.0 |
| AIPW | experience | 0.3837 | 1.6731 | -0.0133 |
| match_0.01 | experience | 0.3837 | 1.6731 | 0.0 |
| match_0.05 | experience | 0.3837 | 1.6731 | 0.0 |
| match_0.1 | experience | 0.3837 | 1.6731 | 0.0 |

## Effect for the declared population

| method | target | population | estimate | above_threshold |
| --- | --- | --- | --- | --- |
| IPW | ATE | ATE for all eligible units | 3.9199 | True |
| AIPW | ATE | ATE for all eligible units | 3.9004 | True |

The decision requires a point estimate above 3.5 units. Interpret the interval and sensitivity results before taking action.

## Separate matched treated populations

| caliper | replacement | retained | discarded | population | mean_distance | max_distance | unique_controls | reused_controls | max_reuse | estimate | sign_changed | decision_changed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | True | 497 | 0 | ATT | 0.0 | 0.0 | 2 | 2 | 409 | 4.7566 | False | False |
| 0.05 | True | 497 | 0 | ATT | 0.0 | 0.0 | 2 | 2 | 409 | 4.7566 | False | False |
| 0.1 | True | 497 | 0 | ATT | 0.0 | 0.0 | 2 | 2 | 409 | 4.7566 | False | False |

Nearest absolute propensity distance, with replacement. Changes compare each subset with unrestricted matching. No automatic interval or ordinary bootstrap for fixed-neighbor matching.

## Sensitivity to weighting and hidden confounding

| method | scenario | limit | capped | excluded | estimate | sign_changed | decision_changed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IPW | cap weights | 5.0 | 179 | 0 | 4.2187 | False | False |
| IPW | cap weights | 10.0 | 0 | 0 | 3.9199 | False | False |
| IPW | trim people (new population) | 0.05 | 0 | 0 | 3.9199 | False | False |
| IPW | trim people (new population) | 0.1 | 0 | 0 | 3.9199 | False | False |

Caps limit weights while keeping everyone. Trimming excludes people outside the symmetric score bounds. An empty estimate means the remaining groups cannot be compared.

## Missing outcome assumptions

| method | treated_shift | control_shift | estimate | sign_changed | decision_changed |
| --- | --- | --- | --- | --- | --- |
| IPW | 0.0 | 0.0 | 3.9199 | False | False |
| AIPW | 0.0 | 0.0 | 3.9004 | False | False |
| IPW | -6.0 | 0.0 | 2.6923 | False | True |
| AIPW | -6.0 | 0.0 | 2.6834 | False | True |
| IPW | 0.0 | 6.0 | 2.66 | False | True |
| AIPW | 0.0 | 6.0 | 2.6617 | False | True |
| IPW | -25.0 | 0.0 | -1.1952 | True | True |
| AIPW | -25.0 | 0.0 | -1.1704 | True | True |

Shifts apply only to missing outcomes, relative to the predictions in each arm. A zero shift assumes the same conditional mean for observed and missing users.

- Shifting missing outcomes by -6 in arm 1 and +0 in arm 0 changes the decision for IPW and AIPW.

- Shifting missing outcomes by +0 in arm 1 and +6 in arm 0 changes the decision for IPW and AIPW.

- Shifting missing outcomes by -25 in arm 1 and +0 in arm 0 changes the decision for IPW and AIPW.

## Assumptions that could invalidate the comparison

Consistency requires a well-defined intervention and alternative. No residual confounding under the adjustment requires measuring the common causes of treatment and outcome. Positivity requires comparable alternatives throughout the target population. Observable balance alone does not demonstrate these assumptions. Check alignment at time zero, interference, missing outcomes and model adequacy. Intervals assume independent units and do not account for choosing a population after inspecting the data.

Further reading in [Causal Inference: What If by Hernán and Robins](https://miguelhernan.org/whatifbook).
