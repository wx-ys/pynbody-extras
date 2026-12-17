## 2026-12-17 — Windows / review

### Verification

- All 14 initial Database cases failed on the missing journal API. The comparison guard failed on the missing module. After implementation, the journal, pairing and work-item checks passed together (38 cases), including the expanded automatic checkpoint and version warning coverage.
- An initial Windows backup test exposed a filesystem restriction on creating hard links. Final publication uses a same-directory no-replace rename on Windows and a no-replace hard link on POSIX. Both paths publish only after SQLite closes a standalone copy. Updated the existing namespace test to use an online backup of a live source, retaining its pinned-version assertions.
- The first full DELETE run with pandas and real data found a stale work index. All other 2,516 tests passed. Regenerated the index and verified it using the documentation suite. Repeat the full paired run and retain raw reports with the CI job.
- Ruff, mypy (157 source files), distribution version, lock and documentation checks passed. Used the underlying commands without Make on Windows.

### 本机核验

- 最初 14 项 Database 测试全部因尚无日志接口而失败，配对校验也因缺少脚本而失败。实现后加入自动检查点和版本警告用例，日志、配对和工作项测试共 38 项通过。
- Windows 初测发现硬链接受文件系统限制。备份在 SQLite 已关闭独立副本后才发布，Windows 同一文件系统内重命名，POSIX 使用硬链接，两种方式均禁止覆盖。已有命名空间用例改用在线备份，保留固定版本断言。
- 首轮含 pandas 和真实数据的 DELETE 全量运行发现工作项索引过期，其余 2,516 项通过。重新生成后文档测试通过。重新运行两种模式的完整对照，在 CI 作业中保留原始报告。
- Windows 无 Make，已分别运行 Ruff、mypy（157 个源文件）、发行版本、依赖锁和文档检查，全部通过。

### Commands / 复核命令

- `python -m pytest tests/test_database_journal.py tests/test_journal_ci.py tests/test_docs_work_items.py -q`
- `uv run --no-sync --with pandas==3.1.2 python -m scripts.journal_ci --output <report-directory>`
- `ruff check --no-fix pynbodyext`, `python -m mypy pynbodyext`, `python scripts/sync_distribution_versions.py --check`, `uv lock --check`, `python scripts/check_docs.py`
- Next / 后续 — Review effective journal counts, complete test inventories and timed pairs on all three platforms before merge. 合并前核对三平台实际日志模式、完整测试清单和配对耗时。
