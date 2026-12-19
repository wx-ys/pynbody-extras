# Database 协调层

[上层约定](../AGENTS.md) · [行为契约](REFERENCE.md) · [用户入口](README.md)

| 变更 | 文件 | 首轮测试 |
| --- | --- | --- |
| 保存、缓存、恢复 | [database.py](database.py)、[_receipts.py](_receipts.py) | [端到端](../../tests/test_database.py)、[恢复](../../tests/test_database_member_recovery.py) |
| 目录、成员、输出检索 | [catalogues.py](catalogues.py)、[member_storage.py](member_storage.py)、[result_queries.py](result_queries.py) | [目录](../../tests/test_database_catalogues.py)、[检索](../../tests/test_database_result_queries.py) |
| 固定研究、并合树 | [study.py](study.py)、[trees.py](trees.py) | [固定回执](../../tests/test_study_receipt_reads.py)、[主分支](../../tests/test_branch_study.py) |

[ORM](../orm/AGENTS.md) 管理绑定与元数据事务。[SQL](../sql/AGENTS.md) 管理方言和快照。
跨页读取使用同一连接，按 [_query_batch.py](_query_batch.py) 预留固定参数和复合键空间。
确认前隐藏待发布版本，恢复只接受精确回执。保持元数据浏览不读取粒子或解码结果载荷。
