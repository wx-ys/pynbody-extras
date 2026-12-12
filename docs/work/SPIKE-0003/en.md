# SPIKE-0003 · Choose the transaction boundary for bulk catalogue registration

[中文](zh-CN.md) · [TASK-0004](../TASK-0004/en.md) · [Handoff](handoff.md)

## Context

For the four particles from `tests/test_database.py` use `grp = np.arange(4) % n + 5`. At n = 1, 2, 4, initial and repeat registration each issue 13, 16, 22 SELECTs and 1, 2, 4 immediate transactions respectively. A failure before writing ID 7 leaves IDs 5 and 6 visible. Retrying restores 5 through 8.

## Acceptance and verification

- [x] Count SQL and commits only inside `db.register_catalogue` and reproduce a mid-write failure. Check visible rows from a second connection.
- [x] Compare per-object, per-page and whole-catalogue rollback for retries, conflicting hosts, concurrent writers and original typed ID order.
- [x] Submit a decision with a bounded benchmark and an explicit partial-failure contract. Defer changes to write behavior until review.

## Outcome

The maintainer chose to keep each successful object visible after interruption. With IDs 8, 5, 6, 7 and a failed fourth write, per-object commits expose 8, 5, 6. Two-object pages would expose 8, 5 and an atomic catalogue would expose none. Retrying preserved order and existing primary keys. The write transaction now reads the catalogue and exact typed object together. Validation still runs after commit. Registration now takes the SQLite write lock before looking up the catalogue and its binding. This prevents races between first-time writers. For 64 objects, SELECTs fell from 202 to 138 on both runs. Both runs now begin 66 immediate transactions, including two for metadata. Repeating the registration inserts no rows.

[PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) merged. The retry and partial-publication tests passed with per-object commits. [Verification](handoff.md)
