## 2027-01-01 — Codex

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2027-01-01 — Stage 0 and 1A

- State: review
- Done: Added regression controls for R06, R07 and W05 on top of e0a29a25. The result record and database check publication before codec or registration side effects. Sample recovery protects measured nulls, including after a refresh and JSON round trip. Full recording retains named nulls. Earlier versions remain readable.
- Failing tests: Before changes, 19 write cases, two database cases and eight sample cases failed. Review then reproduced a substituted provenance object for a different root and for a different input, plus a dropped named null on both backends. The earlier bin history test published a current run as a historic recipe. It now seeds an actual old-format record directly and asserts that new conflicting writes fail.
- Verification: 827 tests passed across persistence, execution, sample, database, study and layer contracts. The worktree interpreter loaded optional pandas from an existing environment for this run. Checked the location of the package under test. Nine disclosure tests passed after refreshing the catalogue. Both mypy commands, Ruff lint, metadata synchronization, locked dependency resolution and the disclosure check passed.
- Integration: The first fast and full attempts reported a stale packaged catalogue and a sandboxed Git clone failure. The offline full run also lacked source build dependencies. Regenerated the catalogue and verified the clone test separately. The final full run on the locked worktree passed 10,564 tests with four warnings and 11 optional pandas skips. All 101 tests in the six pandas-dependent modules passed on a separate run with pandas 3.1.2, covering every skip. Counts overlap.
- Commands: `uv run --no-sync python -m pytest -q -p no:cacheprovider --disable-warnings --tb=short -rfEs`, `uv run --no-sync python scripts/refresh_disclosure.py --check`, `uv run --no-sync python scripts/check_docs.py` and the remaining Makefile check equivalents.
- Docs: Refreshed the active index. Ran the docs-index equivalent and retention checks in a disposable local clone. Its open queue matched the working tree. The 17 unrelated expired records were retired only in that clone.
- Files: [store](../../../pynbodyext/calculate/store/base.py), [database](../../../pynbodyext/database/database.py), [sample](../../../pynbodyext/calculate/sample.py), tests, paired guides and generated catalogue.
- Env: Windows, managed Python 3.11, locked workspace, local fixtures, in-memory and SQLite stores. No external database or private simulation was used.
- Next: Review the write contract, in particular the explicit session-to-stable alias and failure handling. Keep execution cleanup (1B), interrupted publications (1C) and collisions between distinct inputs or calibrations (1D) separate.
- Blockers: No human code review or integration recorded. This change does not repair historical payloads or independently attest a caller's alias.

## 2027-01-01 — Pre-PR package boundary check

- State: review
- Failing check: `python tests/import_graph.py --private-base origin/main` flagged the new private import from the database. The preflight test failed before adding the shared method.
- Done: Moved the validation body to `ResultRecord.validate_write`. Database registration and record encoding both use it. The method returns the executed signature without touching the store. Refreshed the API inventory and disclosure.
- Checks: The import comparison, 258 storage and integration tests, 74 documentation and catalogue tests, Ruff, mypy, docs and disclosure checks passed after this move. The full-suite counts above apply to the preceding implementation.
- Next: Check hosted regressions and review feedback before integration.

## 2027-01-01 — PR #188 write contract

- State: review
- Decision: The owner delegated the write contract decision under the approved L15.42 plan. Adopt the shared validation and binding capture described in the paired specifications. There is no independent human code review on record.
- Reproduction: Direct execution without reload metadata could lose the original input identity. Python equality allowed boolean keys to match integers. Rebinding mutable result slots after validation could change the encoded values. Added regression tests before fixing these cases.
- Done: Retain the execution input separately. Compare typed runtime keys. Capture metadata and output bindings before validation and use the capture through database registration and encoding. Document the caller's responsibility for shared buffers in both languages.
- Checks: 53 write and database tests and 108 documentation and catalogue tests passed. The database already rejected a session-only registration before metadata changes. Added a regression for that path. Ruff, mypy, the private import comparison and the disclosure audit passed.
- Next: Verify the complete suite and hosted checks on the revised PR. Start 1B from the merged main branch.

## 2027-01-01 — Reference language regression

- State: review
- Reproduction: The full run and a focused rerun found an obsolete assertion that the database reference had only an English edition.
- Done: Check every package reference against the translation files on disk, including English-only references. Keep the English default-language test intact.

## 2027-01-02 — Codex / integration

Verified [#188](https://github.com/wx-ys/pynbody-extras/pull/188) (`e28811a5`) in the history of `1c9f09d0`. The integrated rerun passed [the result writes tests](../../../tests/test_result_writes.py) and [the sample recovery tests](../../../tests/test_sample_recovery.py). Closed at the documented scope.
