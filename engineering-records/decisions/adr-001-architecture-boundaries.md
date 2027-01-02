# ADR-001: Enforce the existing package boundaries

- **Status:** Accepted
- **Scope:** Package imports, compatibility wrappers and calculation ownership
- **Requirements:** R10 and R16

## Context

The package has public domain modules, shared private helpers, report/presentation
modules and historical compatibility paths. The intended direction was documented, but a
new import could introduce a cycle or a second calculation path without a deterministic
check. The compatibility modules `doe4all.cases` and `doe4all.reporting` are public
contracts, so removing or replacing them is not an acceptable enforcement shortcut.

## Decision

Keep the current runtime module boundaries and enforce them with a dependency-free AST
checker in `tools/check_architecture.py`.

- Shared private helpers may depend only on shared private helpers and runtime
  dependencies.
- Public domains may use shared helpers and compose other public result-producing
  domains, but new code must not import compatibility modules.
- Reports and presentation consume result objects and do not become alternative owners of
  statistical calculations.
- Compatibility modules may only re-export their canonical targets and may not define
  functions, classes, validation rules or serialized schemas.
- New strongly connected components outside the reviewed baseline in the static package
  import graph fail the check.
- Repeated module-level symbols are compared with the reviewed baseline. A new or moved
  duplicate fails until a single owner and the associated decision are recorded.

The top-level facade remains allowed to import compatibility paths because it preserves
existing top-level exports. This is a compatibility exception, not a direction for new
implementation modules.

The checker records the existing deferred Personal dependency cycle as a reviewed
baseline: `doe4all.personal.analysis` and `doe4all.personal.plans` refer to each other's
public result types through runtime-local imports and `TYPE_CHECKING` imports. It fails
for any additional or changed cycle. This keeps the current public Personal API intact
while preventing a new cycle from being added unnoticed.

## Consequences

The check runs without importing `doe4all`, optional dependencies or `.kiro/`. It can
therefore run in a clean checkout and in CI. Existing repeated helper names remain
visible as a finite baseline rather than being silently expanded. A future extraction or
module-boundary change must update the architecture map, move the calculation to one
canonical owner, add focused contracts and add a new decision record when the boundary
changes.

The static check cannot prove behavior inside dynamically generated imports or detect
mathematically equivalent formulas with different names. Those cases still require
focused tests and review. The check is a guard against common, reviewable dependency and
ownership regressions, not a substitute for statistical validation.

## Acceptance criteria

- The architecture map under `engineering-records/architecture-boundaries.md` describes
  public domains, shared helpers, reports and compatibility paths.
- `python tools/check_architecture.py` passes on the current source tree and reports
  cycles, forbidden direction and new duplicate definitions deterministically.
- Compatibility imports and wrapper-only behavior remain covered by tests.
- The implementation, tests and documentation work when `.kiro/` is absent.
- Any future runtime boundary change updates this ADR history or adds a linked ADR with
  rationale, owner, tests and user-facing compatibility notes.
