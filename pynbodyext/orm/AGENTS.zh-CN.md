# 维护元数据仓库

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [行为契约](REFERENCE.md) · [用法](README.zh-CN.md)

[AnalysisRepository](repository.py) 管理存储与加载器绑定。
映射类型和运行回执由[包入口](__init__.py)统一导出。
[SQL 层](../sql/AGENTS.zh-CN.md) 管理引擎配置、锁与方言。
保持独立 ORM 建表与 [Database](../database/AGENTS.zh-CN.md) 的附加表分离。

| 变更 | 源文件 | 首轮测试 |
| --- | --- | --- |
| 登记输入、配方与目录键 | [models.py](models.py)、[catalogues.py](catalogues.py)、[repository.py](repository.py) | [关联](../../tests/test_orm_associations.py)、[目录](../../tests/test_orm_catalogues.py) |
| 加载根快照、回放粒子选择 | [loading.py](loading.py)、[selections.py](selections.py) | [加载器](../../tests/test_orm_loading.py)、[选择](../../tests/test_orm_selections.py) |
| 记录调用环境、状态或回执 | [environment.py](environment.py)、[records.py](records.py)、[repository.py](repository.py) | [调用环境](../../tests/test_orm_environment.py)、[恢复](../../tests/test_orm_associations.py) |
| 重放任务、汇总串行研究 | [jobs.py](jobs.py)、[study.py](study.py) | [任务清单](../../tests/test_orm_jobs.py)、[研究报告](../../tests/test_orm_study.py) |

执行 `python -m pytest`，后接相关测试和[初始化测试](../../tests/test_sqlite_initialization.py)的路径。

- 输入或配方的键首次查询未命中时，在登记事务内重新检查后再插入。使用调用方传入的 Session 时，保留其事务与身份映射。
- 加载粒子和执行计算前，先提交运行中的记录。独立写入结果载荷，再一并提交成功状态和 `ResultLink`。
- 元数据写入失败时，检查运行状态，再用精确的版本回执调用 `finish_run`。尚未关联的版本仅可作为候选。
