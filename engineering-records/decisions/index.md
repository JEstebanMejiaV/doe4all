# Engineering decision register

This register is the versioned index for material architecture, API, release,
statistical-safety and documentation decisions. It applies to the current release line
and treats sequential/Bayesian work as released but exploratory. The
individual policy pages linked below remain the detailed contracts; this page makes the
rationale, acceptance criteria, evidence and review responsibility easy to trace.

## Review and ownership

The repository does not declare a separate organizational roster. The default path owner
in [`.github/CODEOWNERS`](https://github.com/JEstebanMejiaV/doe4all/blob/main/.github/CODEOWNERS)
is `@JEstebanMejiaV`. The role descriptions below identify the review responsibility for
a change; they do not invent additional named owners.

| Area | Owning artifact set | Expected review role and trigger |
| --- | --- | --- |
| Architecture and calculation ownership | `doe4all/`, `tools/check_architecture.py`, `tests/test_architecture.py`, [architecture boundaries](../architecture-boundaries.md) | Package/API maintainer reviews import direction, canonical calculation ownership and compatibility wrappers whenever a boundary or result-producing module changes. |
| Public API and serialized contracts | `doe4all/`, `tests/test_api_contracts.py`, [API matrix](https://github.com/JEstebanMejiaV/doe4all/blob/main/docs/engineering/quality-validation.md#public-api-and-compatibility-matrix) | API maintainer reviews imports, aliases, fields, validation and errors whenever a public symbol or payload changes. |
| Release state and distribution | `pyproject.toml`, `doe4all/__init__.py`, release policy, changelog and release checks | Release maintainer reviews version, support, package and workflow claims whenever metadata, release documentation or publication checks change. Publishing remains a separate human-approved action. |
| Statistical safety | analysis, planning, observational and causal modules plus their contracts and guides | Statistical/method reviewer checks estimand, units, uncertainty, support, missing-data and exploratory-status claims whenever an estimate or interpretation changes. |
| Documentation and notebooks | `README.md`, `docs/`, `docs/api/`, `tools/notebooks/src/`, generated notebook outputs and documentation tests | Documentation maintainer reviews audience route, runnable examples, source/output synchronization and limitations whenever public guidance changes. |

A pull request that changes one of these areas should name the applicable decision ID,
requirements, tests run and user-facing note. When no distinct role is assigned, the
repository's default CODEOWNER is the required reviewer. A decision record documents the
review expectation; it does not replace code review, test approval or release approval.

## Decision records

### ADR-001: Architecture boundaries and one calculation owner

- **Status:** Accepted. See [ADR-001](adr-001-architecture-boundaries.md).
- **Requirements:** R10, R16.
- **Rationale:** Public domains, shared helpers, reports and compatibility modules need
  a deterministic dependency direction so a refactor cannot add a cycle or a second
  statistical calculation. Compatibility imports remain available because they are
  public contracts.
- **Acceptance criteria:** `tools/check_architecture.py` reports no new forbidden edge,
  cycle or duplicate calculation owner; compatibility wrappers remain re-exports; and
  the package, tests and documentation work without `.kiro/`.
- **Evidence:** [architecture tests](https://github.com/JEstebanMejiaV/doe4all/blob/main/tests/test_architecture.py),
  [API compatibility tests](https://github.com/JEstebanMejiaV/doe4all/blob/main/tests/test_api_contracts.py),
  [repository map](https://github.com/JEstebanMejiaV/doe4all/blob/main/docs/engineering/repository-map.md) and the [Professional workflow](../../docs/professional.md).

### DEC-002: Preserve public API and serialized compatibility

- **Status:** Accepted.
- **Requirements:** R3, R16.
- **Decision:** Keep existing top-level exports, aliases, compatibility modules and
  documented serialized field names. Use `doe4all.data` and `doe4all.report` in new code
  and examples. Validate public inputs at the boundary without making compatibility
  modules alternate implementations.
- **Rationale:** Import paths, aliases, result fields and actionable failures are part of
  the user's contract even when the underlying calculation is unchanged. One canonical
  implementation prevents reports and wrappers from drifting.
- **Acceptance criteria:** Canonical and compatibility imports resolve as documented;
  alias identity and serialized fields pass contract tests; invalid inputs name the
  offending argument or column and the correction; and caller-owned data is preserved
  where the API promises it.
- **Evidence:** [API matrix](https://github.com/JEstebanMejiaV/doe4all/blob/main/docs/engineering/quality-validation.md#public-api-and-compatibility-matrix), [boundary validation policy](https://github.com/JEstebanMejiaV/doe4all/blob/main/docs/engineering/quality-validation.md#api-boundary-validation),
  [API contract tests](https://github.com/JEstebanMejiaV/doe4all/blob/main/tests/test_api_contracts.py),
  [reproducibility tests](https://github.com/JEstebanMejiaV/doe4all/blob/main/tests/test_reproducibility_contracts.py),
  and the [API reference](../../docs/api/index.md).

### DEC-003: Keep release and exploratory claims consistent

- **Status:** Accepted for the current release line.
- **Requirements:** R2, R16.
- **Decision:** Treat `0.11.1` as the current declared release line and `0.11.0` as the previous
  release. Treat sequential
  and Bayesian functionality as released but exploratory where uncalibrated. Keep
  package metadata, README, security policy, changelog, citation and executable release
  checks aligned. Do not publish or deploy as part of a documentation or engineering
  change.
- **Rationale:** A single release state prevents users from mistaking exploratory methods or
  stale support claims for supported behavior and gives release reviewers one checkable
  source of policy.
- **Acceptance criteria:** `doe4all.__version__`, package metadata and public support
  claims agree on `0.11.1`; every sequential or Bayesian claim states its exploratory
  status where uncalibrated; release
  checks pass from a clean checkout; and publication remains human-approved.
- **Evidence:** [release state](https://github.com/JEstebanMejiaV/doe4all/blob/main/docs/engineering/release-state.md), [release tests](https://github.com/JEstebanMejiaV/doe4all/blob/main/tests/test_release.py),
  [`check_release_state.py`](https://github.com/JEstebanMejiaV/doe4all/blob/main/tools/check_release_state.py),
  the [README release note](https://github.com/JEstebanMejiaV/doe4all/blob/main/README.md) and the
  [Advanced methods boundary](../../docs/advanced.md#audience-and-scope).

### DEC-004: Make statistical safety visible and conditional

- **Status:** Accepted.
- **Requirements:** R9, R16.
- **Decision:** Require the caller to state the estimand, response, factor or covariate
  support, and experimental, assignment and analysis units before interpreting an
  estimate. Preserve uncertainty, assumptions, missing-data decisions, overlap or
  support limits, warnings and data-quality blockers. Keep unsupported causal, adaptive,
  sequential and Bayesian methods exploratory until separately calibrated and released.
- **Rationale:** Row order, repeated readings and a precise numerical result do not prove
  randomization, independence, replication or causal identification. Visible conditions
  let a reviewer distinguish a supported estimate from a conditional or blocked result.
- **Acceptance criteria:** Public workflows do not infer units or randomization from row
  order; results and audits retain relevant uncertainty, assumptions, support and
  missing-data information; blockers and unexpected warnings remain visible; and
  unsupported or uncalibrated methods are not presented as stable conclusions.
- **Evidence:** [boundary validation policy](https://github.com/JEstebanMejiaV/doe4all/blob/main/docs/engineering/quality-validation.md#api-boundary-validation),
  [warnings and failures](../warnings-and-failures.md), [professional workflow](../../docs/professional.md),
  [advanced methods](../../docs/advanced.md),
  [professional workflow tests](https://github.com/JEstebanMejiaV/doe4all/blob/main/tests/test_professional_workflow.py),
  [inference tests](https://github.com/JEstebanMejiaV/doe4all/blob/main/tests/test_inference.py),
  and [observational tests](https://github.com/JEstebanMejiaV/doe4all/blob/main/tests/test_observational.py).

### DEC-005: Organize public guidance by user journey

- **Status:** Accepted.
- **Requirements:** R5, R16.
- **Decision:** Keep `README.md` as a concise landing page with Personal, Professional
  and Advanced routes. Put workflow explanations in `docs/`, public symbol contracts in
  `docs/api/`, engineering policy in `docs/engineering/`, and notebook editing sources
  in `tools/notebooks/src/`. Run selected documentation examples and check generated
  notebook synchronization without requiring `.kiro/`.
- **Rationale:** Audience-specific routes reduce the chance that a beginner treats a
  shortcut as a professional design, while API and engineering contracts remain
  discoverable and reviewable by maintainers. Source-backed examples reduce drift.
- **Acceptance criteria:** Each route states audience, inputs, outputs, assumptions,
  limitations and a next step; README links to the routes; public API pages describe
  supported contracts; selected examples execute without network access; and generated
  notebooks match their editable sources.
- **Evidence:** [README routes](https://github.com/JEstebanMejiaV/doe4all/blob/main/README.md#choose-a-route), [Personal guide](../../docs/personal.md),
  [Professional guide](../../docs/professional.md), [Advanced guide](../../docs/advanced.md),
  [documentation tests](https://github.com/JEstebanMejiaV/doe4all/blob/main/tests/test_docs.py),
  [notebook tests](https://github.com/JEstebanMejiaV/doe4all/blob/main/tests/test_notebooks.py),
  and the [repository map](https://github.com/JEstebanMejiaV/doe4all/blob/main/docs/engineering/repository-map.md).

## Change record

This register is intentionally additive. It does not alter statistical calculations,
public result schemas, release metadata or publication workflows. Add a new decision
entry or a linked ADR when one of the decisions above changes; update the affected
policy page, focused tests and user-facing guide in the same review.
