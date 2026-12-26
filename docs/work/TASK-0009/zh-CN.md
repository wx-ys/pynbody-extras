# TASK-0009 · 精简 SQLite 注册流程并测量跨平台 CI 工作量

[English](en.md) · [验证记录](handoff.md) · [建库优化](../TASK-0008/zh-CN.md)

## 背景

[上一轮主线检查](https://github.com/wx-ys/pynbody-extras/actions/runs/49850401519)每个平台均通过 2,448 项测试。Windows 的 pytest 用时 263.20 秒，Ubuntu 为 85.78 秒，macOS 为 149.38 秒。Windows 最慢的 30 项合计 52.23 秒，其他许多用例也受到重复注册的影响。

## 验收标准

- [x] 即使其他连接已预留写权限，仓库层仍可用一次读取复核已有的 SQLite 输入或配方。校验身份、层级、位置和配方内容。未命中时在写锁内复查。
- [x] Database 在同一读快照中校验重放信息和精确选区。缺失的元数据原子写入。保留暂存成员的正式登记、回执校验和恢复流程。确认时避免加载不相关的位置。
- [x] 只复用不可变的准备数据。可写文件、数组、研究定义和数据库 UUID 各自隔离。每种导入模式只扫描一次当前检出的包，临时生成的源码仍单独扫描。
- [x] 保留三个 CI 平台、筛选条件和 JUnit XML。按用例记录准备、执行、清理耗时和 SQLite 操作次数。各平台在 pytest 结束后独立测量文件库与内存库。

## 注册与恢复

仓库层负责键查询和写锁内复查。Database 申请写权限前先关闭读快照。首次注册时，根输入、位置、描述及可选的精确视图在同一事务内写入。描述写入失败不会留下孤立位置。保存确认在读取操作记录的同一个快照内，通过重放描述校验输入层级。加载粒子和执行计算期间不持有读写事务。保存意图、精确回执、载荷和最终确认维持各自的持久化边界。表结构、日志模式和同步策略保持不变。

## 复现

```sh
uv run --no-sync python -m pytest -m "not data" -q -rs -p scripts.ci_metrics --ci-metrics=ci-metrics.json --durations=30 --durations-min=0.2 --junitxml=pytest-results.xml
uv run --no-sync python -I -S scripts/benchmark_sqlite.py --output sqlite-benchmark.json
```

各平台的 `pytest-<runner>` 产物包含上述三个文件。按需启用的计时插件按 SQL 首个关键字统计 pytest 进程内 SQLAlchemy 游标成功执行的次数，每次 executemany 计一次。提交事件只统计 SQLite 活动事务，也包含没有行变更的事务。该计数无法测量实际刷盘、直接调用 sqlite3 或子进程中的操作。除了测试标识，只记录计时和计数。

独立基准使用标准库和驱动默认设置。每个样本新建数据库，分别用 120、12 或 1 个事务插入相同的 120 行。计时排除建表和结果校验，各轮交替正序与逆序。预热一轮后记录五个样本和中位数。JSON 同时记录 Python、SQLite 版本及日志和同步模式。PR 与 [PR #68](https://github.com/wx-ys/pynbody-extras/actions/runs/49848778215) 对比，主线推送与上次主线推送对比。分别报告 pytest 与包含独立基准的完整作业耗时。计时用于诊断，托管机器之间存在波动。

## 结果

注册流程调整通过了[三平台检查](https://github.com/wx-ys/pynbody-extras/actions/runs/50061227180)。

[PR #69](https://github.com/wx-ys/pynbody-extras/pull/69) 于 2026-12-17 合并（`178c369`）。[验证记录](handoff.md)
