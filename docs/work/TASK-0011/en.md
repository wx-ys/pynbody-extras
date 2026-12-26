# TASK-0011 · Run cross-platform CI only on manual dispatch

[中文](zh-CN.md) · [Verification](handoff.md)

To conserve hosted runner minutes, pushes and pull requests no longer start
[Cross-platform tests](../../../.github/workflows/compatibility.yml).
Local checks remain available through `make check` and `make test-all`.

## Run manually

Open Actions → Cross-platform tests → Run workflow and select a branch.
The standard run covers Linux, macOS, Windows and PostgreSQL.
Both extra comparisons are off by default.

- Set `sqlite_baseline` to a baseline commit or branch to compare it with the selected commit on Windows. Prefer a commit SHA for reproducibility.
- Enable `journal_compare` for full DELETE and WAL runs with data on all three systems.

The workflow requires no PR context. Neither comparison changes the standard test matrix.

## Outcome

The [compatibility workflow](../../../.github/workflows/compatibility.yml) runs on manual dispatch.

[PR #74](https://github.com/wx-ys/pynbody-extras/pull/74) merged on 2026-12-20 (`d84b6ef`). [Verification](handoff.md)
