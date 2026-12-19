# 从一个分析问题找到实现

[安装与示例](../README.zh-CN.md) · [架构图](../docs/design/architecture.md) · [维护导航](AGENTS.md)

| 要做什么 | 入口 | 继续阅读 |
| --- | --- | --- |
| 定义测量、组合多个输出 | `from pynbodyext.calculate import PropertyBase, Pipeline` | [计算框架](calculate/README.md) |
| 选粒子、换参考系、测物理量 | `calc.filter(...).transform(...)` | [筛选](filters/README.md) · [变换](transforms/README.md) · [物理量](properties/README.md) |
| 看图或添加图像操作 | `ImageData` | [绘图](plot/README.md) |
| 求引力或读并合树 | `pynbodyext.gravity`、`pynbodyext.sublink.SubLinkTree` | [引力](gravity/README.md) · [树拓扑](sublink.py) |
| 保存、检索结果或做固定样本研究 | `from pynbodyext import Database` | [数据库工作流](database/README.md) |
| 关联输入、配方、运行记录 | `AnalysisRepository` | [对象映射](orm/README.md) |
| 换数据库或接入新方言 | `SQLBackend`、`SQLAlchemyResultStore` | [SQL 后端](sql/README.md) |
| 检查数组和本地扩展 | `get_array`、`native_import_error` | [通用工具](util/README.md) |

## 一次保存经过哪些层

`calculator.run(sim)` 由 `calculate` 执行，返回 `Result`。调用 `result.save(db)` 时，
`database` 协调输入和版本，`orm` 登记对象及关系，`sql` 写入结果并推进当前版本。
单独计算和读取已导出的 `StudyTable` 都可以在没有 SQLAlchemy 的环境中完成。

[迁移说明](../docs/adr/0032-flat-packages-and-sql-backends.md)列出旧路径与新入口。
`pynbodyext-core` 仍是发行包名。
