# 关系映射与事务

[上层约定](../AGENTS.md) · [对象契约](REFERENCE.md) · [字段说明](README.md)

- [repository.py](repository.py) 独占存储与加载器绑定。输入和配方在登记事务内重新检查。按调用方传入的 Session 查询时保留其事务与身份映射。
- 开始运行、写入载荷、确认 `ResultLink` 分别提交。粒子加载和计算应在登记事务外完成。恢复时要求明确指定固定版本。
- 连接初始化、写锁和并发策略在 [SQL](../sql/AGENTS.md)。保持独立 ORM 建表与高层 Database 的附加表分离。
- 运行 `python -m pytest tests/test_orm_associations.py tests/test_orm_selections.py tests/test_sqlite_initialization.py`。改动加载器再跑 [加载测试](../../tests/test_orm_loading.py)。
