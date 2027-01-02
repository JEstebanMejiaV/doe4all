# Warnings and failure semantics

This page records how `doe4all` distinguishes an expected numerical edge case from an
unexpected failure. It is part of the public engineering contract and applies to the
current release line.

## Contract

- Many invalid schemas, non-finite inputs, non-estimable required terms and missing
  residual degrees of freedom block an estimate with a `TypeError`, `KeyError` or
  `ValueError`. The wording of these errors is not uniform across the package yet.
- A calculation that can still return a useful but limited result keeps the limitation in
  the result. For example, `AnalysisResult.warnings` records randomization-unit problems,
  missing cells, non-estimable columns and unavailable comparisons.
- A numerical quantity that is undefined is represented as `NaN` rather than converted
  to a finite-looking value. A targeted `UserWarning` identifies an expected degeneracy
  when the caller needs to investigate it.
- Exceptions are caught only when a simulation or diagnostic contract defines how the
  failure is represented. Unexpected exceptions and unexpected warnings propagate.

## Intentional numerical edge cases

| Condition | Public behavior | Regression contract |
| --- | --- | --- |
| Zero variation in an F test | The F statistic and p-value are `NaN`; a `UserWarning` says the test is undefined. | `tests/test_analysis.py::test_constant_responses_do_not_produce_significance` |
| Zero Lenth pseudo standard error | `LenthResult` keeps `pse=0`, returns `NaN` margins and no active effects, with a warning. | `tests/test_analysis.py::test_aliases_are_one_signal_and_zero_pse_cannot_select_effects` |
| Failed GLM comparison in power simulation | The comparison counts in `PowerResult.n_failed` and emits one summary warning. The exact expected non-convergence warning is handled locally. | `tests/test_simulation.py::test_glm_failures_are_reported_and_never_reject` |
| Unexpected GLM runtime warning | The warning remains visible to the caller. | `tests/test_simulation.py::test_unexpected_glm_runtime_warning_remains_visible` |

The power and adaptive simulation results report attempts separately from valid studies.
A failed study is not treated as a successful non-effect without the failure count. A
bootstrap interval reports failed resamples and requires at least two successful finite
estimates. These counts are conditional on the supplied model, loss rule and simulation
parameters.

## Warning policy

The pytest configuration does not ignore all `RuntimeWarning` instances. A warning filter
is not a substitute for a test. Expected warnings are asserted at the call site with
`pytest.warns` or are converted into an explicit result field.

The only local suppression in the notebook builder targets the two Python 3.14--3.15
`asyncio` deprecation messages produced while selecting the Windows event-loop policy.
The slow notebook test asserts those expected warnings on runtimes that emit them. The
GLM simulation path similarly targets only the exact non-convergence message; a different
`RuntimeWarning` is not suppressed.

These filters are temporary compatibility measures for known library or platform
messages. They must be removed when the underlying dependency no longer emits them or
when the package can use a replacement API without changing supported behavior.

## Failure review rules

When adding a catch, the implementation must identify the exception types, the result
field or warning that records the condition, and a focused regression test. A catch must
not turn a missing input, a singular model or an unexpected numerical warning into a
successful-looking estimate. Silent row or observation exclusions require an explicit
missing-data policy and a visible count or blocker in the result.

**Rationale.** Statistical results are reviewable only when callers can distinguish a
valid estimate, an estimate conditional on retained data and an unavailable estimate.
Keeping undefined fields undefined and retaining failure counts prevents warnings from
being hidden merely to make a test suite pass.

**Acceptance criteria.** New numerical paths have a focused valid-case test, an invalid or
degenerate-case test, and a documented result or warning contract. Global warning filters,
catch-all exception handlers and silent exclusions are not introduced.
