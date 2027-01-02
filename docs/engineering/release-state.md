# Release state

This page is the public source of truth for the declared release line, previous release
and support boundary. It is versioned with the repository so README, security guidance,
changelog and package metadata can be checked against the same policy.

<!-- release-state: current=0.11.1 previous=0.11.0 -->

## Current release line

`0.11.1` is the current declared release line. It is the version published by the
package metadata and reported by `doe4all.__version__`. It is a patch release for
documentation, tooling, workflow and test hygiene. Runtime behavior is unchanged from
`0.11.0`.

The project remains alpha software. Public APIs may change before `1.0.0`, with
compatibility changes recorded in the changelog.

## Previous release

`0.11.0` is the previous release. It introduced the sequential and Bayesian
functionality. That functionality is part of the released line but remains exploratory
where it is uncalibrated or unsupported, and it must not be described as a stable
feature beyond its documented scope. The reader-facing statement of this boundary
is on [Limitations and assumptions](../limitations.md#sequential-bayesian-and-adaptive-methods).

## Support policy

Security fixes apply to the current released `0.11.x` line. Older release lines are not
supported.

The executable release check validates these claims across this page, `README.md`,
`SECURITY.md`, `CHANGELOG.md`, `CITATION.cff`, `pyproject.toml` and
`doe4all.__version__`:

```bash
python tools/check_release_state.py
```

## Acceptance criteria

A release-state change is ready when the current package version, citation metadata,
public documentation, support table and changelog all agree on `0.11.1`; `0.11.0` is
identified as the previous release; the sequential/Bayesian functionality is
consistently identified as released but exploratory where uncalibrated; and the
executable check passes from a clean checkout.
