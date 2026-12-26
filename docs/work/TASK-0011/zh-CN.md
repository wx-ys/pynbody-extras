# TASK-0011 · 仅在手动触发时运行跨平台 CI

[English](en.md) · [验证记录](handoff.md)

为了节省托管运行额度，推送和 PR 不再启动[跨平台测试](../../../.github/workflows/compatibility.yml)。
本地仍可用 `make check` 和 `make test-all` 验证。

## 手动运行

在 Actions → Cross-platform tests → Run workflow 选择分支。
常规检查覆盖 Linux、macOS、Windows 和 PostgreSQL。两项额外对比默认关闭。

- 填写 `sqlite_baseline` 指定基线提交或分支，在 Windows 上与本次所选提交对比。建议填完整提交 SHA 便于复现。
- 勾选 `journal_compare` 可在三个系统上分别运行带真实数据的 DELETE 和 WAL 全量对比。

工作流无需 PR 上下文。两种对比都保留常规测试矩阵。

## 结果

[兼容性工作流](../../../.github/workflows/compatibility.yml)改为手动触发。

[PR #74](https://github.com/wx-ys/pynbody-extras/pull/74) 于 2026-12-20 合并（`d84b6ef`）。[验证记录](handoff.md)
