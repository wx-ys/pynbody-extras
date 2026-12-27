# 维护 Database 工作流

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [行为契约](REFERENCE.md) · [用户入口](README.zh-CN.md)

[Database](database.py) 协调计算与持久化。
[公开导出](__init__.py)包含调用方处理恢复时需要的异常类型。
[ORM](../orm/AGENTS.zh-CN.md) 管理加载器和存储绑定，以及元数据事务。
[SQL 层](../sql/AGENTS.zh-CN.md) 管理方言与一致读快照。

| 变更 | 源文件 | 首轮测试 |
| --- | --- | --- |
| 保存、复用版本或凭回执恢复 | [database.py](database.py)、[_receipts.py](_receipts.py)、[models.py](models.py) | [运行模式与重开](../../tests/test_database.py)、[中断恢复](../../tests/test_database_member_recovery.py) |
| 浏览输入、关联目录对象 | [objects.py](objects.py)、[catalogues.py](catalogues.py) | [目录](../../tests/test_database_catalogues.py)、[选择回放](../../tests/test_selection_reads.py) |
| 记录粒子集合、回放选择时的参考系 | [member_models.py](member_models.py)、[member_storage.py](member_storage.py)、[members.py](members.py)、[selection_frames.py](selection_frames.py) | [成员](../../tests/test_database_members.py)、[参考系](../../tests/test_member_frames.py) |
| 将配方声明与已保存的输出匹配 | [recipe_queries.py](recipe_queries.py)、[result_queries.py](result_queries.py)、[_query_batch.py](_query_batch.py) | [输出检索](../../tests/test_database_result_queries.py)、[参数上限](../../tests/test_database_bind_limits.py) |
| 固定研究定义、追溯主分支或复用粒子 | [study.py](study.py)、[trees.py](trees.py)、[particle_cache.py](particle_cache.py) | [固定回执](../../tests/test_study_receipt_reads.py)、[主分支](../../tests/test_branch_study.py)、[粒子隔离](../../tests/test_particle_cache.py) |

在仓库根目录执行 `python -m pytest`，后接相关测试路径。

- 在写事务之外加载粒子和执行计算器。浏览元数据时避免读取粒子或解码结果载荷。
- 确认前隐藏待发布版本。恢复只接受精确回执，无法从当前缓存条目推断中断写入的版本。
- 跨页读取使用同一连接和读快照。分批时为固定参数和复合键的每个分量预留空间。

## 查询与写入的边界

由数据库构造输入的成员与目录集合。只读匹配项共用 [Matches](objects.py)。
[成员](members.py)在执行时固定生产者，只有唯一来源才记录父来源。
[存储](member_storage.py)接收已捕获的地址，查询已确认使用关系走结果发现。
目录批量注册按对象提交，中断后保留已成功对象，重试保持顺序与主键。
另测[批量注册](../../tests/test_database.py)与[导入环](../../tests/test_package_layers_contract.py)。

时间序列用 `table.timeline.cells_for_label(label)` 一次投影。键为快照号与子晕号。
区分过滤、成员未知、执行失败和成功返回空值。仅真实观测可具有固定回执。
核对[重开与缺口](../../tests/test_branch_study.py)和[真实使用](../../tests/test_particle_history_integration.py)。
