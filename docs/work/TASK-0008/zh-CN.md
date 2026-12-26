# TASK-0008 · 降低 SQLite 建库开销并对比跨平台 CI 耗时

[English](en.md) · [验证记录](handoff.md) · [事务边界](../SPIKE-0004/zh-CN.md)

## 背景

[PR #67 的检查](https://github.com/wx-ys/pynbody-extras/actions/runs/49836298094)中，Windows 的 pytest 用时 998.28 秒，Ubuntu 为 122.90 秒，macOS 为 182.43 秒，三个平台各通过 2,437 项。Database、ORM 和 Study 测试密集的三个区段约占 Windows 相对 Ubuntu 额外耗时的 86%。本机跟踪发现，每个新建 Database 会在显式事务外执行 51 条 CREATE 语句。

## 验收标准

- [x] 默认 SQLite 建库时，将表结构和首个数据库 UUID 放进同一事务。失败后原有表保持完整，允许重试。多个连接并发首次打开时得到同一 UUID。
- [x] 完整数据库重开时避免申请写锁和重复插入命名空间。保留只读、禁用创建、自定义表前缀、模式映射和调用方控制事务的行为。
- [x] 夹具只复用空的 ORM 和存储表结构，每个测试独占自己的可写文件。保留文件型数据库初始化、恢复和重开测试。
- [x] 减少测试准备阶段的重复写入，绑定参数上限用例仍覆盖九个来源。
- [x] 维持原有三个平台和测试筛选条件，输出慢测试计时，为每个平台保存独立的 JUnit XML。PR 对比 #67，合并后的推送对比[上次主线检查](https://github.com/wx-ys/pynbody-extras/actions/runs/49840498016)。

## 设计决定

沿用 SQLAlchemy 适配器对可选关系存储的管理职责。私有建表函数使用调用方提供的连接。默认 SQLite 驱动下先检查是否缺表，必要时用 `BEGIN IMMEDIATE` 预留写权限，获得锁后让 SQLAlchemy 再次检查，从而避免首次打开时并发重复建表。已有事务或明确选择自动提交的连接沿用原策略。其他数据库方言继续使用 SQLAlchemy 的常规建表方式。

Database 创建仓库和结果存储对象时关闭各自的自动建表，在自己的连接上统一创建三组表和首个命名空间。已有数据库保留 UUID。回执、载荷和最终确认继续独立提交，确保中途失败后可以定位已经持久化的载荷。粒子操作仍在写事务之外。表结构、依赖分层和持久化设置保持不变。

## 对比方法

pytest 耗时取测试汇总，作业耗时取首尾日志时间戳，排除排队时间。分别对比同类触发事件并记录测试数量变化。托管机器之间存在波动，结果按实测值报告。

## 结果

SQLite 建库开销和各平台耗时见此次合并记录及[兼容性运行](https://github.com/wx-ys/pynbody-extras/actions/runs/49850401519)。

[PR #68](https://github.com/wx-ys/pynbody-extras/pull/68) 于 2026-12-17 合并（`1d6d179`）。[验证记录](handoff.md)
