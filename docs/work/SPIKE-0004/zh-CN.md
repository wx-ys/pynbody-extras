# SPIKE-0004 · 复核延迟导入循环和 ORM 事务边界

[English](en.md) · [TASK-0004](../TASK-0004/zh-CN.md) · [交接记录](handoff.md)

## 背景

[架构图](../../design/architecture.md)在 `30d8098` 记录了 8 组延迟导入循环，显式启动导入无环。Database 在创建输入、验证与准备加载时仍会调用 ORM 内部接口。

## 验收与验证

- [ ] 对比 `python tests/import_graph.py --cycles` 与 `--eager --cycles` 的输出。先选一组，标明调用方与实现归属。
- [ ] 追踪一次读取、回滚和重开。保留惰性导入、只读限制与恢复能力，提交单组拆分建议及对应的循环清单缩减方案供评审。
