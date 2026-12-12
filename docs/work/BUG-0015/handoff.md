## 2026-12-12 — local review

- Twelve initial path cases failed. Native drive and portable path cases now pass.
- Recognize an absolute Windows drive and an absolute POSIX path independently of the reader platform. Reject network paths and keep the caller's exact descriptor text. Inspect only native paths.
- Run `python -m pytest -m "not data and not slow" tests/test_external_file_refs.py`.
- Python 3.13, pynbody 2.8.0 on Windows. SQLAlchemy is unavailable offline, the broken-symlink fixture requires Windows privileges and OSF test data could not be fetched.
- Review ADR-0013 and verify on a fully provisioned runner before merging.
- Fast suite on Windows: 1,335 passed, 69 skipped, 5 deselected, 28 failed and 56 errors. Diagnostics cite unavailable SQLAlchemy or WinError 1314. The full suite exited while requesting OSF data.
- Focused calculator, bin, codec, store, plotting and dependency-layer run: 392 passed, 6 skipped and 3 data tests deselected. Python 3.13 mypy passed on 147 files. Changed modules pass Ruff. Local Ruff 0.15.10 flags six existing UP042 findings in enums.py. The lock pins Ruff 0.14.8.

## 2026-12-12 — Windows verification and CI

- Windows returned error 1314 in the test fixture's `Path.symlink_to`, before inspection. Only that error uses a substitute for link resolution via `Path.stat`. The target changes from absent to present on disk. No test is skipped and no OS privilege change is required.
- The two installation tests originally failed on Windows. Native paths used backslashes in archive comparisons and rebuilding a wheel under a long pytest directory raised WinError 3. The shared archive checker now uses POSIX paths. The rebuild uses a short temporary output directory and inherits the process environment.
- On this machine, CPython 3.11.15 defaults to cp936. With UTF-8 mode off, pynbody 2.8.0 fails while reading its own `default_config.ini`. In PowerShell set `$env:PYTHONUTF8 = '1'` for the session, use `uv sync --frozen --all-packages --all-extras`, then `uv run --no-sync python -c "import sqlalchemy; from pynbodyext import Database"`. The import passed with SQLAlchemy 2.0.52. No system locale change is needed.
- With a local uv cache, `python -m pytest -q tests/test_external_file_refs.py tests/test_installation_contract.py` passed all 115 tests, including both PEP 517 builds. The artifact pair check found 149 import files in core, none in full, no overlap, 20 native source inputs and a Windows CPython 3.11 extension.
- A separate, non-editable core installation passed `uv run --no-sync python -I -X utf8 scripts/check_installation_artifacts.py probe core native` with no SQLAlchemy, mass 6 and native circular velocity. The explicit UTF-8 flag is required because isolated mode ignores `PYTHONUTF8`.
- The new compatibility workflow runs the installed-core probe and the full workspace suite excluding external data on Windows, Ubuntu and macOS. Remote CI and the Unix platforms remain unverified locally.

## 2026-12-12 — Workspace regression

With the pinned Python 3.11 environment, `python -m pytest -q -m "not data" -rs` passed 2,073 tests. Seven pandas integrations were skipped. The six external-data cases could not run because the OSF dataset download timed out. The compatibility workflow also checks lint, package metadata and types on Ubuntu.

## 2026-12-13 · Integration check

- State: done
- Done: [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) merged. All 115 Windows path and packaging tests passed. Foreign paths round-trip unchanged. Inspection rejects them before filesystem access.
- Verification: [Windows, Ubuntu and macOS](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298) passed after merge. [TASK-0004](../TASK-0004/handoff.md) records the later 2,195-test Windows run with pandas and both OSF datasets.
- Next: Keep this record through the retention window.
