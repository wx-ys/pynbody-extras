# 维护存储接口

[计算器约定](../AGENTS.md) · [存储契约](REFERENCE.md) · [用法](README.md)

- 新存储实现继承 [ResultStore](base.py)，实现 `_put`、`_get_by_key`、`_delete`、`_list`、`_get_version`、`_list_versions`。已有内存实现可供对照。SQL 驱动和方言处理位于 [sql](../../sql/AGENTS.md)。
- 一次成功写入须原子地追加历史版本并推进当前指针。删除只使当前指针失效。用[版本测试](../../../tests/test_result_versions.py)覆盖旧回执、失败回滚和重新打开。
- [identity.py](identity.py) 区分输入字段类型。[codec.py](codec.py) 保留数值结构和单位。分别运行[身份测试](../../../tests/test_sim_identity_store.py)和[编解码测试](../../../tests/test_result_store.py)，避免用显示名或截短的哈希替代存储键。
