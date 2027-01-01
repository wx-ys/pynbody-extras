# 结果存储与历史版本

[English](README.md) · [计算器](../README.zh-CN.md) · [写入契约](REFERENCE.zh-CN.md) · [完整英文参考](REFERENCE.md) · [维护指引](AGENTS.zh-CN.md)

用 `InMemoryResultStore` 在同一进程里重用测量。以下三次调用使用同一个快照 `sim`。

```python
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.properties import ParamSum

store = InMemoryResultStore()
calc = ParamSum("mass")
first = calc.run(sim, store=store)
assert calc.run(sim, store=store).from_store
latest = calc.run(sim, store=store, reuse=False)
assert latest.store_ref != first.store_ref
original = store.fetch(first.store_ref)
```

输入身份和完整计算器签名哈希共同标识一项计算。每次保存返回含版本号的
`RecordRef`。刷新推进当前指针，旧回执仍可读取原值。原地修改粒子不会自动改变键，请主动刷新。
用 `store.list_versions(first.store_ref)` 枚举已保存版本。删除当前指针后，旧回执仍能取回历史版本。

直接调用 `store.store(...)` 时，请使用运行时的配方和输入身份。
存储层会在编码前拒绝失败、部分失败或地址冲突的结果。成功返回的 `None` 属于有效值。
会话输入可由调用者指定稳定别名，调用者负责确认这项对应关系，存储的来源信息保留原始会话身份。
重新保存已经读取的结果时，请沿用回执中的地址。

跨进程保存时，从 [pynbodyext.sql](../../sql/README.zh-CN.md) 导入 `SQLAlchemyResultStore`。
还需要注册对象、查询结果或恢复保存操作时，使用 [Database](../../database/README.zh-CN.md)。
