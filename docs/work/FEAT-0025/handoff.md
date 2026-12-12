## 2026-12-12 — local review

- All four original grid tests rejected BinNDResult. Independent versions, rendering, compression, Study copies and metadata now pass.
- Snapshot already materialized fields only. Share edges across fields, particle selections and SPH maps. Preserve units, dtype and geometry. Store a compact field inventory with each version. Reject missing fields without touching particles.
- Run `python -m pytest -m "not data and not slow" tests/test_saved_bins.py tests/test_value_codec.py tests/test_result_store.py tests/test_database.py`.
- Python 3.13, pynbody 2.8.0 on Windows. SQLAlchemy is unavailable offline, the broken-symlink fixture requires Windows privileges and OSF test data could not be fetched.
- Review ADR-0025 and verify on a fully provisioned runner before merging.
- Fast suite on Windows: 1,335 passed, 69 skipped, 5 deselected, 28 failed and 56 errors. Diagnostics cite unavailable SQLAlchemy or WinError 1314. The full suite exited while requesting OSF data.
- Focused calculator, bin, codec, store, plotting and dependency-layer run: 392 passed, 6 skipped and 3 data tests deselected. Python 3.13 mypy passed on 147 files. Changed modules pass Ruff. Local Ruff 0.15.10 flags six existing UP042 findings in enums.py. The lock pins Ruff 0.14.8.

## 2026-12-12 — Verified in the uv workspace

The Windows rerun with CPython 3.11.15, SQLAlchemy 2.0.52 and pynbody 2.8.0 resolves the earlier missing database and local privilege failures. The non-data suite passed 2,073 tests, with seven pandas-dependent skips. Pinned Ruff and mypy passed. OSF access and runs on Ubuntu and macOS remain unverified. See [BUG-0015](../BUG-0015/handoff.md) and [BUG-0017](../BUG-0017/handoff.md).

## 2026-12-13 · Integration check

- State: done
- Done: [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) merged. Each version kept its field list. The 2 × 3 map redrew with `magma` and `viridis`. A SQLite cache hit needed no particles after reopen.
- Verification: [Windows, Ubuntu and macOS](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298) passed after merge. [TASK-0004](../TASK-0004/handoff.md) records the later 2,195-test Windows run with pandas and both OSF datasets.
- Next: Keep this record through the retention window.
