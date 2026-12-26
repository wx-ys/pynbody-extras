# SPIKE-0004 · 复核延迟导入循环和 ORM 事务边界

[English](en.md) · [TASK-0004](../TASK-0004/zh-CN.md) · [交接记录](handoff.md)

## 结果

评审定位了运行时循环依赖。后续 [ADR-032](../../adr/0032-flat-packages-and-sql-backends.md) 和 [PR #72](https://github.com/wx-ys/pynbody-extras/pull/72) 将执行入口移入引擎。

[PR #64](https://github.com/wx-ys/pynbody-extras/pull/64) 于 2026-12-16 合并（`21ae176`）。[验证记录](handoff.md)

## 背景

[架构图](../../design/architecture.zh-CN.md)在 `30d8098` 记录了 8 组延迟导入循环，显式启动导入无环。Database 在创建输入、验证与准备加载时仍会调用 ORM 内部接口。

## 验收与验证

- [x] 对比 `python tests/import_graph.py --cycles` 与 `--eager --cycles` 的输出。先选一组，标明调用方与实现归属。
- [x] 追踪一次读取、回滚和重开。保留惰性导入、只读限制与恢复能力，提交单组拆分建议及对应的循环清单缩减方案供评审。

## 原始方案

在没有预先捕获输入信息时，`runtime.engine.EvalEngine.run` 需要 `persistence.try_capture_input`。反向依赖来自创建引擎的 `persistence.execute`。建议只把这个执行入口移入 `engine.py`，同时迁移 `nodes/mixins.py` 和 `database/database.py` 两个调用方，保留 mixin 中的延迟导入。保持目录弱引用、默认身份提供者、缓存命中、变换前捕获、`_saved_input` 和来源信息不变。另建工厂或转发模块会多出一个维护位置。届时应删除清单中该组的两条边，循环组由 8 减至 7。评审需覆盖会话与文件输入、手动保存、缓存复用和可选依赖。

`Database._description_in` 在调用方会话内读取 InputInfo 和 DataObject。先解释所指向的选择记录，再由仓库校验层级，随后核对根对象、数量、摘要和选择绑定。整个观察可由调用方回滚。登记根对象与用 BEGIN IMMEDIATE 写入精确视图的事务各自独立。载荷写完后，元数据确认仍可能失败，应保留显式恢复回执，粒子读取继续在事务外完成。本次未调整这些事务边界与导入方向。
