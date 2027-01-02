# Architecture boundaries

This page is the versioned map of the package dependency direction. It protects R10
and is maintained independently of local `.kiro/` files. The public source of truth is
the package, this page and `tools/check_architecture.py`.

## Layer ownership

| Layer | Canonical contents | May import | Must not do |
| --- | --- | --- | --- |
| Public facade | `doe4all/__init__.py` | Public domains, reports, shared helpers and compatibility paths needed to preserve top-level exports | Define a second calculation or make compatibility paths the preferred import in new code |
| Public domains | Design, planning, analysis, inference, power, observational, causal, data and Personal modules under `doe4all/` | Shared private helpers and other public domain result objects | Import `doe4all.cases` or `doe4all.reporting`; use `doe4all.data` and `doe4all.report` instead |
| Shared private helpers | Root modules beginning with `_`, including `_validate`, `_formula`, `_linmodel`, `_summaries`, `_tables` and `_format` | Other shared private helpers and third-party runtime dependencies | Import a public domain, report or compatibility module |
| Reports and presentation | `report.py`, `planning_report.py` and `plots.py` | Public result-producing domains and shared helpers | Recalculate values that already exist in a result object |
| Compatibility | `cases.py` and `reporting.py` | Only their canonical target, respectively `doe4all.data` and `doe4all.report` | Define functions, classes, validation rules or serialized schemas of their own |

The facade is the one deliberate exception to the compatibility import rule. It keeps
historical top-level names available while the compatibility modules themselves remain
thin re-exports. New implementation and documentation use `doe4all.data` and
`doe4all.report`.

## Current import map

The checker resolves static imports under `doe4all/`, including imports nested in
functions and excluding imports guarded by `TYPE_CHECKING`. The current package map is
grouped below so that an import review can identify a boundary change without reading
every file.

### Public domains to shared helpers

The analysis, design, GLM, mixed-model, mixture, optimal-design, simulation, robust,
MSA and transformation modules use the shared private validation, formula, linear-model,
summary, table or formatting helpers. No shared private helper imports a public domain.
The remaining public domains use those helpers through the same direction when they
validate inputs or consume result tables.

### Public domains to public domains

These are the cross-domain edges currently treated as intentional result or planning
composition:

| Source | Imported public domains |
| --- | --- |
| `doe4all.ab` | `doe4all.power` |
| `doe4all.adaptive` | `doe4all.economics`, `doe4all.simulation` |
| `doe4all.ancova` | `doe4all.analysis` |
| `doe4all.audit` | `doe4all.analysis`, `doe4all.inference` |
| `doe4all.augment` | `doe4all.optimal` |
| `doe4all.budget` | `doe4all.economics`, `doe4all.power` |
| `doe4all.design` | `doe4all.optimal` |
| `doe4all.design_power` | `doe4all.power`, `doe4all.simulation` |
| `doe4all.economics` | `doe4all.msa`, `doe4all.power`, `doe4all.simulation` |
| `doe4all.inference` | `doe4all.analysis`, `doe4all.ancova`, `doe4all.mixed`, `doe4all.posthoc` |
| `doe4all.interpretation` | `doe4all.analysis`, `doe4all.audit`, `doe4all.inference` |
| `doe4all.measurement` | `doe4all.economics`, `doe4all.msa`, `doe4all.power` |
| `doe4all.observational` | `doe4all.causal` |
| `doe4all.planning` | `doe4all.augment`, `doe4all.design`, `doe4all.optimal` |
| `doe4all.planning_report` | `doe4all.economics`, `doe4all.interpretation`, `doe4all.plots`, `doe4all.report` |
| `doe4all.plots` | `doe4all.analysis`, `doe4all.power` |
| `doe4all.report` | `doe4all.analysis`, `doe4all.audit`, `doe4all.inference`, `doe4all.interpretation`, `doe4all.plots` |
| `doe4all.selection` | `doe4all.analysis` |
| `doe4all.simulation` | `doe4all.glm` |
| `doe4all.target_trial` | `doe4all.observational`, `doe4all.plots`, `doe4all.report` |
| `doe4all.validation` | `doe4all.economics`, `doe4all.simulation` |
| `doe4all.personal.plans` | `doe4all.design` |
| `doe4all.personal.analysis` | `doe4all.analysis`, `doe4all.personal.plans`, `doe4all.plots` |
| `doe4all.personal.sizing` | `doe4all.power` |

These edges have no new cycle outside the reviewed lazy Personal edge:
`doe4all.personal.analysis -> doe4all.personal.plans -> doe4all.personal.analysis`.
The two modules use deferred imports to share the public `Plan` and `Verdict` objects
without creating an import-time initialization cycle. The exact component is kept as a
baseline in the checker; any additional or changed cycle fails until the owning boundary
is reviewed.

### Compatibility and report edges

- `doe4all.cases -> doe4all.data` is the historical case-catalog wrapper.
- `doe4all.reporting -> doe4all.report` is the historical report wrapper.
- `doe4all.report` and `doe4all.planning_report` consume result objects and rendering
  helpers. They do not own the statistical fitting, inference or planning formulas.
- The top-level facade imports compatibility paths only to preserve existing top-level
  exports. This exception does not authorize new modules to import a compatibility path.

## Calculation ownership and duplicate-path guard

Canonical ownership is explicit:

| Calculation or public behavior | Canonical owner | Compatibility or presentation behavior |
| --- | --- | --- |
| Case catalog and case metadata | `doe4all.data` | `doe4all.cases` re-exports the objects |
| Experiment report construction and exports | `doe4all.report` | `doe4all.reporting` re-exports the objects; formats consume `ExperimentReport.tables` |
| Model fitting and core experiment analysis | `doe4all.analysis` | Inference, audit and reports consume `FitResult` or analysis results |
| Power and simulation calculations | `doe4all.power` and `doe4all.simulation` | Planning and assurance compose their result objects |
| Beginner plans and plain-language analysis | `doe4all.personal.plans` and `doe4all.personal.analysis` | `doe4all.personal.simple` is the four-function facade |

The checker records the existing repeated helper names as a baseline because they predate
this boundary check: `_default_formula`, `_factor_names`, `_groups`, `_interval`,
`_metrics`, `_nonnegative`, `_wilson` and `how_many_trials`. It fails when a repeated
module-level symbol is added, removed from its reviewed locations or moved to a new
location. The baseline is a review signal, not permission to copy a statistical formula.
An intentional extraction must leave one owner, update this map and include an ADR.

Run the deterministic check with:

```bash
python tools/check_architecture.py
python tools/check_architecture.py --show-map
```

The check parses only versioned package files. It does not import `.kiro/`, read local
agent configuration or require optional documentation and plotting dependencies.

## Acceptance criteria

- `tools/check_architecture.py` reports no new dependency cycles or forbidden import
  direction.
- Compatibility modules import only their canonical modules and contain no implementation
  definitions.
- New or changed repeated top-level calculation symbols fail the check until their
  ownership is reviewed.
- The import map and canonical owners remain versioned under `engineering-records/`.
- Tests exercise the check without making `.kiro/` a package, build or CI prerequisite.
