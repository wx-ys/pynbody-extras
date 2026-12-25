## 2026-12-26 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-26 — P0

- c735729, ADR-069 approved by owner. Baseline refresh --check passed with 3375 records, 164 columns (93 public), 17 factories, 30 posts and 4785 catalogue nodes.
- python -m pytest tests/test_flat_discovery.py -x failed at calculator/BinND because schema 2 offered actions.

## 2026-12-26 — P1 through P4, local verification

- Windows x64, CPython 3.11.15, project uv environment. The task remains in progress pending review. There is no PR or merge.
- Published read-only provider snapshots. Generated structural Post routes, factory bindings and facade lists. Preserved trusted imports, activation on demand, independent replay identity and scientific examples.
- Moved contracts into providers, grouped result fields and operation owners. Replaced the action and domain catalogue with a typed schema 3 selection index. The installed reader uses only the standard library.
- python scripts/build_disclosure.py --audit-docs returned 368 tools with zero issues. python scripts/refresh_disclosure.py --check verified 3380 inventory records and 4151 snapshot nodes. The 164 derived examples ran on synthetic inputs.
- A fixture added a calculator, a Post and a column with its factory shortcut without editing indexes. The audit caught the misspelled heading before the corrected catalogue was built and read without source providers.
- The first in-process geometry comparison saw temporary columns registered by earlier extension tests. Reproduced it with test_bin_property_migration, moved the comparison into a clean subprocess and verified late registration does not modify the snapshot. The first sandboxed sdist tests could not acquire the uv cache lock. Repeated them with the cache accessible.
- Makefile equivalents on Windows passed. Lockfile and distribution metadata, Ruff, both mypy checks, bilingual documentation checks and the generated catalogue were verified. Fast suite 7451 passed, 71 deselected. Full suite 7522 passed, 13 warnings. The warnings include 11 SQLite WAL notices, an empty particle selection and a pynbody deprecation.
- uv build produced the core sdist, native core wheel and full wheel. scripts/check_installation_artifacts.py pair and probe passed for core and full. Fresh environments matched byte for byte on the 297 default entries. In each environment, python -I -S with only the installed package location added read all 368 entries at L0 through L5 and each listed heading. The only loaded package modules were pynbodyext, log and _disclosure.
- No remote publication or non-Windows runs. Dynamic user registrations stay local. Refresh and rebuild to ship updates.

## 2026-12-26 — PR #146 integration

- State: done on integration into main
- Done: The verified implementation 73e9ac7 passed all repository hooks and was submitted in [PR #146](https://github.com/wx-ys/pynbody-extras/pull/146) against c735729. This closing change links the work item to the PR without modifying the tested package.
- Commands: python scripts/render_index.py, python scripts/check_docs.py, git diff --cached --check. See the Windows evidence above and the Cross-platform tests workflow for the integration commit.
- Next: Require a successful compatibility run on the final PR head before merging. Retain the completed work item for the repository retention period.
- Blockers: none locally
- Files: docs/work/TASK-0027, docs/work/INDEX.md
- Env: Windows x64, CPython 3.11.15.
