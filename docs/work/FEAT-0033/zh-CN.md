# FEAT-0033: 分离包的职责并支持可插拔 SQL 后端

[English](en.md) · [验证记录](handoff.md)

## 范围

让贡献者能从公开接口快速定位到实现与测试。分开 SQL 后端策略、科学计算、持久化协调和对象映射。

## 验收标准

- [x] 包级导航链接到子目录说明与测试指引，保留共享词汇和不变量的查询入口。
- [x] 检查导入方向、启动导入和可选依赖，减少延迟循环，不增加例外。
- [x] 将方言和连接策略放在有测试的扩展接口后面。保留 SQLite 路径、只读打开、事务归属、回执、WAL 和备份。
- [x] 验证支持的后端，记录局限与架构决策，提交复核。

## 决策与使用

按维护者选择移除旧目录和导入路径，见 [ADR-032](../../adr/0032-flat-packages-and-sql-backends.md)。
直接使用 `pynbodyext.calculate`、`pynbodyext.sublink` 和 `pynbodyext.sql`。
保留发行包名和显式配方标识。可传 SQLite 文件路径或 PostgreSQL URL，也可仅对当前引擎注入后端。
参见[包导航](../../../pynbodyext/README.zh-CN.md)和[连接指南](../../database.zh-CN.md#选择后端)。

两个引擎均支持结果版本、输入与成员登记、恢复、目录与 Study。文件维护功能仅适用于 SQLite。
切换 URL 不会迁移数据库。

## 结果

扁平包结构和按引擎配置的 SQL 后端保留了存储配方的身份，见 [ADR-032](../../adr/0032-flat-packages-and-sql-backends.md)。

[PR #72](https://github.com/wx-ys/pynbody-extras/pull/72) 于 2026-12-20 合并（`05ee218`）。[验证记录](handoff.md)
