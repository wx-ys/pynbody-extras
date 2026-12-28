# BUG-0027 · 发布工作索引时重试短暂的 Windows 文件占用

[English](en.md) · [集成验收](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0034/zh-CN.md)

## 复现方式

验收 [PR #174](https://github.com/wx-ys/pynbody-extras/pull/174) 时，
归档测试在渲染期间发布了第二个任务，但索引里没有这个新任务。
在 Windows 下用全新的临时目录重复运行原有夹具和用例，30 次中有 1 次复现以下错误。

```text
scripts/render_index.py, write_index
    pending.replace(INDEX)
PermissionError: [WinError 5] 拒绝访问。
```

## 验收标准

- [x] 在 Windows 上因临时拒绝访问或共享冲突而无法原子替换时重试。
  重试前重新读取工作项，确保下一次成功写入就包含并发新增的任务。
- [x] 等待时间和重试次数均有上限。持续失败时抛出异常，其他权限错误立即上报。
  如果始终无法替换，已有索引应保持完整。
- [x] 保留发布期间工作项变更、无效工作项和双语历史记录的原有检查。

## 验证

用可重复的测试分别模拟临时和持续错误。运行
`uv run --no-sync python -m pytest tests/test_docs_work_items.py`，
再用全新的临时目录重复交错归档测试并执行完整集成验收。

## 结果

仅当原子替换返回错误码 5 或 32 时进入重试路径。四次重试前分别等待
10、20、40 和 80 毫秒，每次等待后重新读取当前工作项。五次尝试全部失败时，
最后一次错误原样抛出。

修复前六项新增用例中有四项失败。修复后 32 项工作记录测试全部通过。
原有交错归档用例在 50 个新目录中全部通过。用真实读句柄阻止替换 25 或
55 毫秒后，成功发布的索引包含了新任务。持续持有句柄时，调用方收到错误，
原文件保持不变。实验复现了访问错误，无法确定最初触发该错误的具体进程。
