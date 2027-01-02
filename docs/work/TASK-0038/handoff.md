## 2027-01-02 — Start

- State: in-progress
- Done: reproduced the required Chinese title and checked distribution ownership.
- Next: retire already expired records against the original commit, then migrate the workflow and packaging.
- Commands: scripts/check_docs.py --base origin/main --check-retention and scripts/new_work_item.py with only an English title.
- Failing checks: 23 records due for retirement and the English-only invocation rejected.
- Blockers: none.
- Files: see the specification.
- Env: Windows and managed Python 3.11.

## 2027-01-02 — Review

- State: review on `codex/docs-install-defaults` from `d9a824ac`.
- Done: consolidated the distribution at the root per ADR-105. Storage and imaging
  install by default. Kept imports lazy and existing run metadata readable.
  Moved the extended example to the user guides. Removed 159 translations, added
  one walkthrough translation and archived 23 expired items against the original commit.
  Verified all 420 recorded files across 140 Git snapshots of work items.
- Next: review the upgrade instructions before integration. Regenerate the index
  and catalogue after combining parallel changes. No publication or version bump.
- Commands: used the Makefile equivalents with `uv run --no-sync python` for
  docs-index, check and both complementary pytest selections. Also ran `uv build`,
  artifact inspection and isolated probes, `uv pip check` and `asv check -E existing`.
- Passing checks: lock, Ruff, both mypy runs, retention, catalogue and benchmark
  discovery. Fast tests passed 11,146 with 11 pandas skips. All 75 data or slow
  tests passed. Rechecked the six affected modules with pandas 3.1.2 (101 passed).
  The final guide and installation selection passed 116 tests. Both isolated
  wheel installs passed. The README printed `[4.0, 5.0]` without extras.
- Failing checks: none outstanding. Fixed stale links and split-install assumptions
  found during migration. Repeated the Git tests with working shell permissions.
- Blockers: none. Existing warnings covered empty selections, historical signatures,
  a deprecated API and HDF units. No live PostgreSQL or cross-platform CI run.
- Files: see the promoted paths in `meta.json`, scripts, compatibility workflow,
  `pyproject.toml` and `uv.lock`. All 66 third-party lock entries stayed unchanged.
- Env: Windows x64, managed CPython 3.11.15 with MSVC and OpenMP. Tested one wheel
  against locked defaults and a second install using only the wheel and constraints.
