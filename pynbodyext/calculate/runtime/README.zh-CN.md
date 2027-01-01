# 一次计算如何执行

[English](README.md) · [计算器](../README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md)

调用 `calc(sim)` 得到数值。需要了解执行过程时使用 `calc.run(sim)`。

```python
from pynbodyext.properties import ParamSum

calc = ParamSum("mass")
result = calc.run(sim, cache=False)
print(result.value, result.execution_tree)
```

这里的 `cache=False` 关闭一次运行中的[节点缓存](cache.py)，仍可能命中已有的存储记录。使用[结果存储](../store/README.zh-CN.md)时，
`reuse=False` 请求重新测量并保存新版本。通过 `Database` 运行时，使用
`mode="refresh"` 达到同样目的。请分别使用 `store` 和 `database` 两套参数，勿混用。

用 `ConfiguredSnapshotIdentity.from_json` 加载[快照身份](logical_identity.py)时，
每个 JSON 对象内的字段名都必须唯一。即使两次填写的值相同，重复的 `timestep_id` 也会引发
`ValueError`。不同条目仍可将规范化后相同的路径绑定到同一身份。

多次计算且只需要数值时，可以用 `batch()` 复用配方。每次调用都会重新校验配方，
缓存仅在当次调用内共享，同一个子节点的结果仍可复用。需要进度、持久化或报告时，
使用 `run()`。进度估算只统计一次共享节点。

```python
with calc.batch() as measure:
    masses = [measure(part) for part in (sim.star, sim.dm)]
```

1. [节点入口](../nodes/mixins.py)合并 `RunOptions` 和本次覆盖值，确定身份提供者与保存策略。
2. [engine.execute](engine.py) 在变换前捕获输入，调用 `EvalEngine.run`。命中已存结果时可以直接返回。需要执行时，[ExecutionContext](context.py) 记录节点、缓存和诊断。
3. [变换作用域](transform_scope.py)在各测量退出时恢复入口参考系，覆盖异常路径。[选择观测](selection_observations.py)记录实际使用的粒子及测量参考系。
