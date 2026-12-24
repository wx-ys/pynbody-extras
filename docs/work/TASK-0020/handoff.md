## 2026-12-25 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-25 — Audit reproductions and implementation

The branch `codex/science-contracts` starts at `aeb507e`. The local audit and the paired TASK-0020 specifications define this change. See [ADR-062](../../adr/0062-scientific-consistency.md) for the compatibility decisions.

### Failures observed before the fixes

- P0. The first recipe regressions had 11 failures. A changed field could save a length under the total-mass key. The partial-load regressions had six failures in both directions across SQL store and Database. Signing just the parent, changing a live expression and mixing session-only inputs exposed five more cases. Recycled addresses returned 2 for a particle of mass 9. A changing provider issued two revisions per engine run and three per two-column sample row.
- P1. Changing only the units of kinetic energy or radius changed rotation fractions and aperture masses. Unit-bearing or masked bounds could silently change membership. Table projections exposed masked payloads or mixed units. Converting a float32 mass to kg could return infinity. A masked integer image changed Gini and M20. Tiny unequal widths could pass the uniform-pixel test. A discrete mass fraction of 0.07 returned radius 10 instead of 1 at the exact jump.
- P2. Caller mutation and the 128-byte inline limit changed how boundary recipes behaved. A mixed observation lost named bands in panels. Single rays and cameras disagreed for narrow kernels near an endpoint. The import regression exposed 17 direct property dependencies on radial internals.
- P3–P4. Eight onboarding cases failed before the executable example, the matching bilingual snippets and the scientific route terms were added. The three rotation-curve paths already agreed and form a positive control.

### Validation procedure

- Use the workspace's uv-managed Python 3.11 environment, the test data already present and the matching native build. Run from the worktree root. No native source changed.
- Run the focused regressions in `tests/test_live_recipe_consistency.py`, `test_partial_snapshot_identity.py`, `test_scientific_unit_boundaries.py`, `test_enclosed_fraction_methods.py`, `test_scientific_table_projections.py`, `test_recipe_axes.py`, `test_analysis_onboarding.py` and the existing imaging, gravity, layout and camera suites.
- Run `examples/first_analysis.py` and the Makefile checks through `uv run --no-sync python`. Run unfiltered pytest with the real snapshots, slow packaging tests and a disposable local PostgreSQL database in addition to SQLite.
- An initial Windows sandbox run passed 7,225 tests and failed two infrastructure checks. The nested pytest probe inherited the checkout's root from its temporary directory. Setuptools interpreted braces in the isolated uv build path as variables. Repeat outside that directory with ordinary Windows temporary and build paths. No assertions were suppressed.

### Scope

The regression data cannot identify invalid records in existing users' stores. Recompute affected revisions from the original inputs. Historical versions remain addressable. Detached tables may no longer have the snapshot conversion parameters. The import scan covers explicit Python imports. The checks do not certify every scientific model, hardware backend or platform.

## 2026-12-25 — Integration record for [PR #139](https://github.com/wx-ys/pynbody-extras/pull/139)

This completion record takes effect when the PR merges. Commit `63a38b2` contains the implementation. The remaining changes record evidence and link the PR.

- Distribution version and lock checks, Ruff, mypy over 422 files, the separate typing fixture, docs and disclosure freshness passed. The Git pre-commit checks also passed.
- Windows fast pytest passed 7,181 tests with 71 deselected. The default full run passed 7,252 tests. After adding the two revision-provider regressions, the expanded unfiltered run with SQLite and temporary loopback PostgreSQL passed 7,273 tests in 527.71 seconds. The server was stopped. The final provider callback parameter spelling was aligned with the typing protocol and 135 identity, selection, sample and guide tests passed again.
- The 13 warnings cover the SQLite WAL advisory, an empty filtered sample and the upstream angular-momentum deprecation. No Linux or macOS run was requested.
- Comparing `docs/agent/inventory.csv` at the base and implementation showed identical export mappings for 741 records. Using `tests/import_graph.py` on both trees gave no import-time cycle. Property dependencies on private bin modules fell from 38 distinct edges to 25. The three existing function-local cyclic groups remain.
- The example confirmed 100 solar masses, 1 kpc, an 8 by 12 image and replay agreement. English and Chinese queries ranked the intended API first for half-mass radius, rotational support, gas mass flux and an SPH camera. A separate unit check preserved rotational support within floating-point precision and surface density at 3.5721442783 solar masses per square kpc across pc, kpc and Mpc.
