# Performance and resource behavior

This page records the resource behavior of the public simulation, resampling, model
validation and notebook paths. It is an engineering decision record for R6, R7, R13,
R16 and R18. The review describes current costs and caller-controlled parameters; it does
not change numerical behavior or set a universal data-size limit.

## Scope and decision

The repository has no general-purpose benchmark dependency and no performance threshold
that would be meaningful across operating systems, Python versions and BLAS libraries.
This task does not claim a runtime or memory optimization, so it adds no benchmark test
or timing assertion. A future optimization must first identify a representative input
shape and fixed seed, then add a performance or memory check alongside the numerical
regression checks before claiming an improvement.

The current policy is:

- expose simulation, bootstrap, fold and notebook-size parameters at the public or
  script boundary;
- keep random generators explicit and preserve the existing result schemas;
- gate resource-heavy pytest paths with the repository's `slow` marker;
- use analytic calculations or `n_sim=0` where the public API already provides them;
- do not hide resource use behind an implicit global timeout or silently reduce a
  requested simulation count;
- treat large observational validation runs as explicit scripts, not default tests or
  documentation execution.

## Current slow paths

### Power simulation

`doe4all.simulation.simulate_power` calls the supplied callback once per requested
`n_sim` study. Its memory use is approximately one callback-sized study at a time, but
its runtime is proportional to `n_sim` times the callback cost. The default is
`n_sim=1000`; callers should choose the count and `seed` for the Monte Carlo precision
needed by the estimand rather than treating the default as a validation guarantee.

`doe4all.simulation.power_design` has two materially different paths:

- The Gaussian path constructs a response matrix with shape `(n, n_sim)` and projects it
  through the full and reduced design matrices. The response matrix alone contains
  `n * n_sim` float64 values, or about `8 * n * n_sim` bytes, before temporary QR and
  residual arrays are counted. Runtime grows with both the number of observations `n`
  and the requested simulation count.
- The binomial and Poisson paths fit a full and a reduced GLM for every simulated study.
  This is approximately `2 * n_sim` IRLS fits, each with up to the `glm` default
  `max_iter=100` iterations. The design frame is copied once for the simulation and
  receives a new response column for each iteration, so the caller's frame is not
  modified. Runtime grows with `n_sim`, the number of model columns and the IRLS work;
  failed fits are retained in the result's `n_failed` count.

`doe4all.design_power.design_power` uses a different Gaussian simulation path. When
`n_sim > 0`, it sets a simulation chunk to `max(1, 200_000 // n)` columns, targeting
at most about 200,000 response cells per chunk when `n` is at most 200,000. Larger
`n` values still run one simulated column at a time. This avoids retaining all simulated
responses at once. Its default `n_sim=0` returns the analytical calculation only. The
non-Gaussian branch delegates to `power_design` and therefore has the repeated-GLM cost
above.

The analytical power functions in `doe4all.power` and the analytical branch of
`design_power` avoid Monte Carlo storage and repeated simulated fits. They still perform
numerical distribution evaluations and sample-size searches, so the requested model
size and search range remain relevant.

### Resampling and repeated fitting

`doe4all.observational.bootstrap_ci` calls the estimator anew for every bootstrap draw.
Its runtime is therefore `O(n_boot * estimator cost)` and it materializes a resampled
copy of each input array for one draw. `ipw_effect(..., n_boot>0)` refits estimated
propensity scores in each draw. `crossfit_aipw` fits nuisance models separately for
each requested fold and treatment arm; increasing `n_folds` increases fitting work and
reduces the training rows in each fold. The public `n_boot`, `n_folds` and `seed`
parameters make these choices explicit.

`doe4all.inference.cross_validate_by_unit` intentionally fits one model after holding
out each independent unit. `compare_models_by_unit` repeats that leave-one-unit-out
process for every candidate formula. Its cost is proportional to the number of units
multiplied by the number of formulas and the fit cost. This is required for the stated
independent-unit validation contract, so a result object from the full fit is not reused
as a substitute for an out-of-sample fit.

The separate `tools/validate_observational.py` script is a larger validation workload.
Its defaults are `reps=10000`, `n=1000`, four scenarios and one worker. Each supported
scenario performs IPW, cross-fitted AIPW and matching calculations; `--workers` enables
an explicit process pool. This script is reproducibility and calibration work, not a
default pytest or notebook step. Run it with a smaller explicit `--reps` while iterating
and record the final `reps`, `n`, `workers` and seed when reporting results.

### Notebook execution

Generated notebooks are checked for source synchronization and stored outputs in the
normal test suite. Full kernel execution is a separate `@pytest.mark.slow` check in
`tests/test_notebooks.py`; it runs each generated notebook with a 900-second client
timeout in an isolated temporary directory. The timeout is a failure guard for a stuck
kernel, not a performance target. Notebook sources remain under
`tools/notebooks/src/`; generated outputs under `docs/notebooks/` are not edited by hand.

The current case studies are teaching examples, not capacity benchmarks. The largest
resource-relevant examples are:

| Source case | Resource drivers | Current parameters and expectations |
| --- | --- | --- |
| `06-ab-testing.py` | Callback simulations and repeated binomial GLM fits | Six two-arm power points use `n_sim=400`; three three-page scenarios use `n_sim=2_000` and fit a GLM per study; the peeking example uses a vectorized `(2_000, 14)` simulation. |
| `07-observational-study.py` | Bootstrap refits, logistic propensity fits and cross-fitting | `n=3000`; two bootstrap intervals use `n_boot=100`; the report uses `n_folds=5`. The separate validation script documents the larger 10,000-repetition workload. |
| `10-sequential-experimentation.py` | Design search and prediction-variance evaluation | The response-surface comparison evaluates a `101 x 101` region, or 10,201 rows, for each candidate design. The fitted designs remain small, with 23 runs in the final example. |
| Other case studies | Small design matrices, plots and a few model fits | Inputs are pedagogical examples and should not be read as supported capacity limits. |

The source files expose these values directly so a reader can reduce a workload for an
interactive run or increase it for a reproducible analysis. Changing a notebook source
requires rebuilding its matching generated notebook and reviewing stored outputs.

## Test gates

The repository's `tests/conftest.py` defines `--runslow` and the `RUN_SLOW` environment
variable. Fast local tests skip items marked `slow`; CI or an explicit slow run includes
them. Resource-heavy simulation regression cases in `tests/test_mixture_msa_sim.py` and
`tests/test_design_power.py` are marked slow because they request thousands of simulated
studies or repeated GLM fits. The full notebook execution case is already marked slow,
as are the existing extended statistical checks listed in
`docs/engineering/quality-validation.md`.

The usual commands are:

```text
python -m pytest tests/ -q
python -m pytest tests/ --runslow -q
python -m pytest tests/test_notebooks.py --runslow -q
```

The first command checks API and numerical contracts without opting into the resource
heavy paths. The second includes the simulation and notebook gates. The third is useful
when notebook sources or their dependencies changed. Use explicit seeds in any local
comparison and inspect `--durations` output when reviewing a change; do not turn a local
runtime observation into a repository-wide threshold.

## Change acceptance

A change that only documents or gates existing work must preserve numerical outputs,
public imports, result fields, simulation counts and generated notebook content. A
change that claims faster runtime or lower memory must additionally provide:

1. a fixed representative input shape and explicit seed;
2. a before/after measurement or check for the claimed resource;
3. numerical equivalence or an explicitly reviewed tolerance for the same estimand;
4. coverage of the large dimension that drives the cost (`n_sim`, `n_boot`, `n_folds`,
   number of units, candidate formulas or prediction-grid rows); and
5. documentation of the workload and the limits of the comparison.

No such optimization is part of this review, so no numerical implementation or
performance assertion was added.
