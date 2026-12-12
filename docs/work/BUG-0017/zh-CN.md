# BUG-0017 · 在 Windows 上无需硬链接即可原子导出 StudyTable

Windows 测试环境拒绝了 `StudyTable.save()` 创建硬链接的操作，报 WinError 5。
写入中断时，清理逻辑还会尝试删除仍打开的临时文件，导致 WinError 32 掩盖原始错误。

沿用 [A26 导出约定](../../design/database-study-2026-11-16.zh-CN.md#10-验收场景)。
在目标目录写入临时文件，先关闭再发布或清理。Windows 使用重命名，POSIX 使用硬链接，
都在同一次操作中拒绝已存在的目标。只有显式指定 `overwrite=True` 才允许替换。

[测试](../../../tests/test_study_table.py)要求两个并发导出只有一个成功，另一方收到
`FileExistsError`。成功导出的表应能完整读取，且目录中没有残留临时文件。
写入中断时，旧文件应保持原样，并向调用方报告原始错误。

[验证记录](handoff.md)

## 结果

Windows 上 A26 的 5 项用例从最初 3 项失败变为全部通过。并发导出只生成一份可读的表，写入失败时保留旧文件。

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [三平台验证](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
