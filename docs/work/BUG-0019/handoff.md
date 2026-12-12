# BUG-0019 · Handoff / 交接

## 2026-12-13 · Triage

- State: ready
- Done: Reproduced on Windows with CPython 3.11.15 at `30d8098`. The larger fixture returned the same derived value for auto, a subsequent hit and refresh. Only the second call read from the store.
- Next: Start with a failing comparison of field values, units and root indices on both samples, with and without `db.particle_cache()`. Include a nested selection and a missing field.
- Blockers: None for characterization. Review the proposed behavior before implementation.

## 2026-12-13 · Verification

- State: in-progress
- Done: The two Gadget fixtures exposed 12 failures before the change, plus six for intersections and historical identity. The maintainer approved native family views for the standalone filter and unambiguous intersections, with a new signature and pinned historical reads. The data include 9 and 135 particles, with caching on and off.
- Next: Review the implementation and integration checks before merge.

## 2026-12-13 · Mixed-field read order

- State: in-progress
- Done: On Gadget3 snapshot 103 (4,194,304 particles), compare a parent of 512 reversed gas entries including a duplicate and 512 dark matter particles to an independent load. The old reader failed on `u`. Direct gas selection and intersection with a median iord cut now agree on `rho`, `u`, `mass`, units and root indices.
- Finding: With the 135-particle fixture, `Pipeline({"all": ParamSum("rho"), "gas": ParamSum("rho").filter(FamilyFilter("gas"))})` reads a global SPH value on both paths. The live native gas view then gives the same global value. Two independent manual runs on the object recover the saved gas field with caching either on or off.
- Next: Review the handling of field name collisions. Reloading behind the caller's back could lose edits or transforms. Do not alter the caller's root arrays.

## 2026-12-13 · Collision policy confirmed

- State: in-progress
- Decision: The maintainer requires an explicit error before an ambiguous result can be stored. The filtered family view checks the requested field at array read time. It never changes the input root.
- Done: Four mixed-Pipeline regressions failed to raise before the fix. The Gadget suite now passes all 32 tests. The failed automatic run leaves zero stored results. A separate gas calculation succeeds within the same cache block. A mass-only read still succeeds and the original global array is unchanged.
- Next: Include the decision and the pinned-version behavior in the PR.

## 2026-12-13 · Preloaded root

- State: in-progress
- Done: A custom loader returning an already ambiguous root failed the new test with caching enabled. A copy-on-access view could hide one of the array names. The guard now checks its backing root without loading arrays. All 34 Gadget checks passed, including the cached and uncached variants. The 66 Gadget and selection observation tests also passed in the original checkout.
- Follow-up: When upgrading pynbody, rerun the family and cache tests. The guard extends FamilySubSnap at `_get_array` and reads `CopyOnAccessSimSnap._copy_from`.

## 2026-12-13 · Integration review

- State: review
- Done: Verified against main at `30d8098` on Windows with CPython 3.11.15, pynbody 2.8.0, pandas 3.1.2 and the native extension. Version sync, `uv lock --check`, Ruff, mypy (151 modules), the docs checks and `git diff --check` passed.
- Evidence: `python -m pytest -q -rs --tb=short` passed 2,273 tests including the Gadget and Arepo data cases.
- Next: Check the cross-platform jobs on `codex/fix-particle-measurements-and-triage`. Mark done only after merge and verification.

## 2026-12-13 · Verified on main / 主分支验证

- State: done. [PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) merged at `3cf30f3`.
- Windows, macOS and Ubuntu passed on the [PR](https://github.com/wx-ys/pynbody-extras/actions/runs/49033403651) and [main](https://github.com/wx-ys/pynbody-extras/actions/runs/49036899682). 粒子族视图、同名字段冲突和缓存测试通过。
