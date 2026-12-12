## 2026-12-12 — local review

- Missing eager identities, stale transformed sums, repeated NaN fills and both parent-selection orders failed before the fixes.
- Keep ordered active queries in the constructor state, normalize string and sequence input, and lift them once to the product grid. Respect explicit empty fills. Scope each selection by its parent and use the canonical filter hash.
- Run `python -m pytest -m "not data and not slow" tests/test_bin_signature.py tests/test_saved_bins.py tests/test_pipeline_branch_scopes.py`.
- Python 3.13, pynbody 2.8.0 on Windows. SQLAlchemy is unavailable offline, the broken-symlink fixture requires Windows privileges and OSF test data could not be fetched.
- Review ADR-0025 and verify on a fully provisioned runner before merging.
- Fast suite on Windows: 1,335 passed, 69 skipped, 5 deselected, 28 failed and 56 errors. Diagnostics cite unavailable SQLAlchemy or WinError 1314. The full suite exited while requesting OSF data.
- Focused calculator, bin, codec, store, plotting and dependency-layer run: 392 passed, 6 skipped and 3 data tests deselected. Python 3.13 mypy passed on 147 files. Changed modules pass Ruff. Local Ruff 0.15.10 flags six existing UP042 findings in enums.py. The lock pins Ruff 0.14.8.

## 2026-12-12 — Verified in the uv workspace

The Windows rerun with CPython 3.11.15, SQLAlchemy 2.0.52 and pynbody 2.8.0 resolves the earlier missing database and local privilege failures. The non-data suite passed 2,073 tests, with seven pandas-dependent skips. Pinned Ruff and mypy passed. OSF access and runs on Ubuntu and macOS remain unverified. See [BUG-0015](../BUG-0015/handoff.md) and [BUG-0017](../BUG-0017/handoff.md).

## 2026-12-13 · Integration check

- State: done
- Done: [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) merged. Replay preserves the transformed sum `[1, 3]` and restores positions. The final bin contains two stars at the root and one in the parent selection in either query order.
- Verification: [Windows, Ubuntu and macOS](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298) passed after merge. [TASK-0004](../TASK-0004/handoff.md) records the later 2,195-test Windows run with pandas and both OSF datasets.
- Next: Keep this record through the retention window.
