# TASK-0007 · Progress / 进度

## 2026-12-13 · Baseline

- State: in-progress
- Input: main `3cf30f3` (PR #63). Isolated Git worktree. The original checkout is unchanged.
- `python tests/import_graph.py` and `--eager` found 151 Python modules, 562 internal edges including deferred imports and 466 startup edges. Eight cyclic components, none on startup.
- Queue: directed cycle coverage, SQLite read paths, image and HTML ownership, contributor tooling. Review durable identity and transaction proposals separately.

## 2026-12-13 · Migration and independent review / 迁移与复核

Focused test counts below overlap. Each row describes one failure or comparison and the check after migration. The [decision record](../../adr/0031-replay-and-display-boundaries.md) covers ownership and trade-offs.

| Area | Before | After |
| --- | --- | --- |
| Import contracts | Adding `database.trees → database.database` inside a known component slipped through. Eager SQLAlchemy, pandas and PowerBin probes passed on a full install. | Probes rejected. Rebuilt 151 modules, 469 startup edges, 565 total edges, 0 startup cycles, 8 deferred components with the original 84 internal edges. Three new consumers of the existing database batching helper sit outside cycles. |
| Calculator and notebook | Three unused parameter methods remained after `2fa7cb7`. A dispatch check failed for the two HTML styles. | 139 parameter and runtime cases passed. Shared fixtures kept all 33 affected test bodies unchanged, with 73 checks passing. [TASK-0005](../TASK-0005/handoff.md) records 101 passes and 256 byte-identical HTML comparisons. |
| SQLite | Four reduced-limit cases failed with too many variables. Four hits across two receipts decoded the same frame four times. | 117 checks passed including WAL consistency, alias reads, membership and confirmation. The frame probe now measures two decodes and revalidates on the next query. 32 checks passed. |
| Identity and recovery | Five regressions exposed confusion between int, float and bool. Four more exposed signed-zero visibility and recovery errors. Review found three discovery failures when no write was pending. | Typed comparisons now cover save, replay, recovery and discovery. 211 focused checks passed on the first change. Signed-zero checks covered both spellings, including reduced limits. The last 27 checks covered malformed identities and pinned and current results. |
| Scales | Nine limit checks, two named composite color bar cases and three one-sided log cases failed in successive rounds. | 80, 40 and 57 checks passed respectively. The bound comparison covered 7,200 cases. For a 2048 × 2048 float64 map, traced temporary peaks fell from about 36 to 12 MiB with inferred bounds and from 12 MiB to under 1 KiB with fixed bounds. These measurements apply to the helper. |
| Typed masks | Eight failures included silent transposition on a 4 × 4 bin grid and shape errors on a 4 × 7 grid. | 582 image checks passed. Raw pixel arrays keep their orientation, fractional weights and history. |
| Work records | Missing metadata could release an ID. Conflicting types, overflow past 9999 and an archive preflight race were reproduced. | All 17 tool tests passed, including queue edits during the Git check. Independent worktrees still need ID coordination. |

A separate syntax-tree scan found no remaining exact duplicate function bodies spanning five or more lines after removing docstrings within each of the package, scripts, tests and benchmarks. This comparison cannot detect equivalent logic written differently. The 18 changed package files retain their public call signatures. The two renderer methods now come from their local base class.

## 2026-12-13 · Integrated verification / 集成验证

- State: review. See [ADR-031](../../adr/0031-replay-and-display-boundaries.md). Keep both core proposals separate until reviewed.
- Windows, CPython 3.11.15. The isolated worktree used a uv-managed interpreter, the existing native extension, optional pandas and the local Gadget and Arepo test data. No native source changed. Make was unavailable, so its component commands ran directly.
- The initial suite passed 2,273 tests. The fast run passed 2,318 with 10 deselected before the last import guard. The final `python -m pytest -q -rs --tb=short --durations=10` passed 2,329 with no skips in 309 s, including the guard. The existing empty-particle ParamSum warning occurred in both baseline and final runs.
- Version synchronization, `uv lock --check`, Ruff, mypy on all 151 package files, separate Ruff and mypy checks of the five edited scripts, `scripts/check_docs.py` and `git diff --check` passed.
- Both quickstarts passed. A reopened database served stored snapshot, subset and halo results without loading particles. The three-node timeline kept the unbound catalogue at snapshot 97 between masses of 6 and 3 solar masses. Two manual pages gave one cache hit and one miss.
- 待人工复核核心模块的局部清理。执行入口迁移和身份字段切分另列提案。示例使用合成数据，真实 TNG 子树的对照仍由 TASK-0006 跟踪。

## 2026-12-13 · [PR #64](https://github.com/wx-ys/pynbody-extras/pull/64) review / 归档并发复核

- Two additional red cases reproduced an older index overwriting a new record during rendering or ledger updates. A third reproduced an item reopening during publication and still being archived.
- The writer reads its own inputs, replaces the complete index from a temporary sibling directory and compares against fresh metadata. It retries once and reports repeated changes. Publish before the history writes since completed items already have no index row. Verify the source again before archiving. All 20 work-item tests passed. Independent review confirmed the cases.
- Five nested identity probes failed during ORM registration as required and three valid controls succeeded. The store permits recursive tuples, while Database inputs use scalar root fields and halo numbers. Twenty-one malformed-ID probes yielded handled errors. A real Git fixture retained only the open row after archive.
- 并行工作树仍需协调编号。每个任务目录与同一对历史文件各由一名写入者负责。索引替换只保证单个文件完整，不能将两份历史文件和目录删除合并为一个事务。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #64](https://github.com/wx-ys/pynbody-extras/pull/64) merged on 2026-12-16 at [`21ae176`](https://github.com/wx-ys/pynbody-extras/commit/21ae1769ea451264bc74254953f10d173e4a423d).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
