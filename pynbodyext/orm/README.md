# 输入、配方和运行记录

[包导航](../README.md) · [字段、加载、任务和研究契约](REFERENCE.md) · [维护指引](AGENTS.md)

需要自行管理元数据、加载器或多个结果存储时使用 `AnalysisRepository`。
日常保存与检索从 [Database](../database/README.md) 开始。

| 问题 | 对象与实现 |
| --- | --- |
| 模拟的哪一步，哪组粒子 | [Simulation、Timestep、DataObject、Selection](models.py) |
| 如何加载同一修订 | [DataLocation 与加载器](loading.py) · [选择回放](selections.py) |
| 执行了什么、是否成功、哪个版本 | [Recipe、Run、ResultLink](models.py) · [AnalysisRepository](repository.py) |
| 如何导出任务或按序执行一批计算 | [JobSpec](jobs.py) · [StudyReport](study.py) |

`Run` 是一次调用。缓存命中也能产生新的运行记录，并指向同一个固定结果版本。
`ResultLink` 记录结果回执。数值由命名的 [ResultStore](../calculate/store/README.md) 保存。
