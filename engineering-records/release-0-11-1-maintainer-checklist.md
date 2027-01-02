# Release 0.11.1 maintainer checklist

Every step below belongs to the Maintainer. The release agent prepared and validated the `release/0.11.1` branch. It does not merge, tag, publish, create a GitHub release or trigger any workflow.

0.11.1 is a patch release with documentation, tooling, workflow and test-hygiene changes. Runtime code under `doe4all/` is unchanged from 0.11.0 except for the `__version__` value. PyPI already hosts 0.11.0, and PyPI does not accept a second upload of the same version, so a failed 0.11.1 upload needs a new version number.

Gate evidence is in `engineering-records/release-0-11-1-gate-report.md`. Port decisions are in `engineering-records/release-0-11-1-port-notes.md`.

## 1. Confirm decisions before merging

- [ ] **Release date.** `CHANGELOG.md` (`## [0.11.1] - 2027-01-01`) and `CITATION.cff` (`date-released: "2027-01-01"`) carry `2027-01-01`. That value is the system date of the test machine, not a confirmed date. Confirm it or change it in both files. Keep both in sync, because `tools/check_release_state.py` requires a dated `[0.11.1]` section and a `date-released` value. Run `python tools/check_release_state.py` and `python tools/check_version.py` after any edit.
- [ ] **Support policy.** `SECURITY.md` and `docs/engineering/release-state.md` support the `0.11.x` line and mark `0.10.x` and older as unsupported. Confirm this policy or edit both files.
- [ ] **Newly visible warnings.** The patch no longer hides `RuntimeWarning` and confidence-interval `UserWarning` messages in the test run. Read "Remaining warnings and open items" in the gate report and accept them or file follow-up issues.

## 2. Open the pull request and wait for CI

- [ ] Open a pull request from `release/0.11.1` into `main`: `https://github.com/JEstebanMejiaV/doe4all/pull/new/release/0.11.1`.
- [ ] Wait until all CI checks pass (`ci.yml`, plus `ci-full.yml` and `docs.yml` where they apply). Fix failures with new commits on the branch. Do not force push.
- [ ] Review the diff. Check that `git diff --name-only v0.11.0 -- doe4all` lists only `doe4all/__init__.py`.

## 3. Merge

- [ ] Merge the pull request into `main`. Note the merge commit hash. If you squash or rebase, the tag must point at the resulting `main` commit, not at the branch head.
- [ ] Pull `main` locally and confirm `python tools/check_version.py` prints version 0.11.1.

## 4. Tag

- [ ] Create the tag on the merge commit and push it:

  ```text
  git switch main
  git pull --ff-only origin main
  git tag -a v0.11.1 -m "doe4all 0.11.1"
  git push origin v0.11.1
  ```

  Confirm `git rev-parse v0.11.1^{commit}` equals the merge commit. Do not move or delete `v0.11.0`.

## 5. Rehearse on TestPyPI

`.github/workflows/publish.yml` has two triggers:

- `workflow_dispatch` runs the build job and, when the boolean input `approve_testpypi` is true, publishes to TestPyPI through the `testpypi` environment.
- A published GitHub Release runs the build job and publishes to PyPI through the protected `pypi` environment. There is no manual-dispatch route to PyPI.

Steps:

- [ ] Confirm the pending publishers exist. PyPI needs workflow `publish.yml` with environment `pypi`. TestPyPI needs the same workflow with environment `testpypi`. Both GitHub environments must exist, and `pypi` must require manual approval (see "Releasing" in `docs/development.md`).
- [ ] In GitHub, open Actions > Publish > Run workflow. Select branch `main` (or the tag `v0.11.1`). Set `approve_testpypi` to `true`. Leaving it `false` builds and checks the package but skips the upload.
- [ ] Wait for the `build` job, then the `publish-testpypi` job. The build job runs repository hygiene, `check_version.py`, `check_release_state.py`, `poetry check --lock`, `python -m build`, `twine check --strict` and the isolated wheel tests.
- [ ] Check `https://test.pypi.org/p/doe4all` for 0.11.1. The upload uses `skip-existing`, so a repeat run does not fail.
- [ ] Optional: install from TestPyPI in a clean environment (`pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "doe4all==0.11.1"`).

## 6. Publish to PyPI

- [ ] In GitHub, create a Release for the existing tag `v0.11.1` (Releases > Draft a new release > choose tag `v0.11.1`) with the title `v0.11.1`, release notes taken from the `0.11.1` CHANGELOG entry, and click **Publish release**. Publishing the release starts `publish.yml`. The workflow runs `python tools/check_version.py` with the release tag name and compares it with the package version, so the tag must be exactly `v0.11.1`.
- [ ] When the `publish-pypi` job waits for review, approve the protected `pypi` environment. Approve only after the `build` job is green.
- [ ] Confirm the job finishes and `https://pypi.org/p/doe4all` lists 0.11.1.

## 7. Verify the installation from PyPI

- [ ] In a clean virtual environment outside the repository:

  ```text
  python -m venv verify-0-11-1
  verify-0-11-1/Scripts/python -m pip install --upgrade pip        # Windows
  verify-0-11-1/Scripts/python -m pip install "doe4all==0.11.1"
  verify-0-11-1/Scripts/python -c "import doe4all; print(doe4all.__version__)"
  ```

  On Linux or macOS replace `Scripts` with `bin`. The last command must print `0.11.1`.
- [ ] Compare the SHA-256 values of the files on PyPI (project page > Download files > view hashes) with the local build artifacts below. The hashes match only if the build is byte-identical. A different hash is expected when the CI build differs from the local build (timestamps, build tool versions), so treat a mismatch as a prompt to inspect, not as proof of tampering.

  | File | Size | SHA-256 (local build, gate task 4.3) |
  | --- | --- | --- |
  | `doe4all-0.11.1-py3-none-any.whl` | 284352 bytes | `71EC0FDE8A3170EE40DD3FC6D7282A69665DE610E3CEAA835FA211266B9E2EF7` |
  | `doe4all-0.11.1.tar.gz` | 255611 bytes | `FF315E56370A81C583181401AA445AFB5F6F0172390F5ED4AF905E685DB5E9B3` |

  Compute a local hash with `certutil -hashfile <file> SHA256` on Windows or `sha256sum <file>` on Linux.

## 8. Optional: deploy the documentation

- [ ] Run the manual docs workflow (`.github/workflows/docs.yml`, Actions > Docs > Run workflow) from `main` after the merge. The workflow also builds on every push to `main` (build only). Deployment to GitHub Pages happens only on a manual run with the boolean input `deploy` set to `true`. Skip this step if you do not publish the documentation site for this patch.

## If something fails

- A failed TestPyPI rehearsal costs nothing. Fix on a branch, merge, and rerun.
- If the PyPI upload fails before any file is accepted, fix the cause and rerun the failed job.
- If PyPI accepted any file, version 0.11.1 is used. Yank it if it is wrong and release 0.11.2. Do not delete and recreate `v0.11.0`.
