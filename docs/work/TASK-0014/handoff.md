## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — Codex on Windows

- State: in-progress on `codex/measurement-contracts-and-sql-history`, based on the merge of #109 at `c1e2ccc`. The four acceptance criteria follow [issue #110](https://github.com/wx-ys/pynbody-extras/issues/110).
- Done: `c559de8` fixes volume, `a78cdb3` unifies scalar checks and bin selection, `6a1fb10` guards extension names and `59b8119` streams SQL records. The paired guides explain the user-facing changes. No native, dependency, schema or recipe version change.
- Failing tests: `test_cuboid_volume.py` initially had 13 failures. Additional tests caught zero endpoints, per-axis cosmological factors and invalid box lengths. In `test_bin_extensions.py` 15 initial cases allowed conflicts or reported a generic duplicate, then probes exposed rebinding with another built-in, subclass collisions, a statistic capturing sum and non-pickleable weak subscriptions. In `test_measurement_integers.py` 14 duration cases and six selector cases failed. In `test_sql_workflows.py` four initial cases found eager reads or missing explicit cursor close. Both autocommit engine variants reproduced PostgreSQL `NoActiveSqlTransaction` with a named cursor.
- Checks: After fixes, 90 scalar, selection and assignment tests, 64 extension and query tests, 80 cuboid and related tests, and 41 real SQLite/PostgreSQL backend and workflow tests passed in their respective focused runs. The Makefile checks use `uv run --no-sync python` on Windows. The initial fast suite passed 5,257 tests with 70 deselected. A first full run passed 5,337 tests before the final six selector cases. A mypy error on a string axis was resolved with a TypeGuard. Both mypy modes, package Ruff, changed-test Ruff, distribution checks and `uv lock --check` passed.
- Compatibility: In separate interpreters, loaded the touched modules from `c1e2ccc` and the branch against the same installation. Compared 50 records across signed and unsigned recipe keys and replay, seeded sampling, neighbour density, seven query keys and their value bytes, eight particle selections, and four cuboid masks and signatures. All matched on the synthetic inputs.
- Env: Windows, uv-managed CPython 3.11.15, NumPy 2.3.5, pynbody 2.8.0, SQLAlchemy 2.0.52, SQLite 3.50.4 and temporary PostgreSQL 16.2 on loopback with psycopg. The separate PostgreSQL binaries came from pgserver 0.1.4 under the ignored cache. No global or project dependency installation. No Linux or macOS run.
- Next: Check the final unfiltered run with both SQL backends. Submit the calculation changes for human review.
- Blockers: None.

### History memory check

Peak traced Python allocations in MiB for `SQLAlchemyResultStore.list_versions`. Both implementations read the same database and returned the same ordered references.

| Backend | Versions | `c1e2ccc` | `59b8119` |
| --- | ---: | ---: | ---: |
| In-memory SQLite | 32 | 8.585 | 0.543 |
| In-memory SQLite | 256 | 65.015 | 0.655 |
| PostgreSQL | 32 | 8.585 | 2.297 |
| PostgreSQL | 256 | 65.014 | 2.412 |

1. Use a `PropertyBase` returning `"x" * (256 * 1024)` on a one-particle snapshot. Repeatedly store the same result under `("sim", "history")` and the same calculator signature.
2. At each history length, warm each implementation and compare its complete list. Before each of three calls run `gc.collect()` and start `tracemalloc`. Check the returned list length, record `tracemalloc.get_traced_memory()[1] / 2**20` and stop tracing. Report the median.
3. This excludes database and driver allocations outside Python. SQLite steps by one row. PostgreSQL fetches batches of eight. Large individual payloads and the complete reference list still cost memory. Timing and total bytes transferred were not measured.

## 2026-12-23 04:49 +08:00 — Codex on Windows

- State: review
- Done: The final run on the branch passed 5,361 tests in 327.58 seconds with SQLite and a temporary PostgreSQL 16.2 cluster. No skips. The 12 warnings cover the existing SQLite WAL version check (11) and an empty ParamSum selection (1). Stopped the test servers and released their temporary data directories.
- Commands: Ran `uv run --no-sync python -m pytest -q --tb=short -rs --durations=8` with `PYNBODYEXT_TEST_POSTGRESQL_URL` set, Agg and two OpenMP threads. Rechecked 144 guide, work-item, selector, cuboid and registration tests. Regenerated the index, ran `scripts/check_docs.py` and checked whitespace.
- Compatibility: Compared 386 same-path callables for parameter names, kinds and simple defaults, plus 29 explicit export lists. They matched. The density helper moved to the registry module and remains importable from extensions. Private radial and neighbourhood integer helpers moved to the utility layer.
- Next: Human review of the registration and measurement changes. Check the pynbody boundary integration when upgrading pynbody.
- Blockers: None for review.

## 2026-12-23 — Codex on Windows

- State: done
- Done: Merged #111 at `32fadd6`. Its tree matches the tested head `b21d4b5`.
- Next: Follow the package review in [TASK-0015](../TASK-0015/en.md).
