# 维护计算器

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [术语与接口](REFERENCE.md) · [运行时](runtime/AGENTS.zh-CN.md) · [结果存储](store/AGENTS.zh-CN.md) · [分箱](bins/AGENTS.zh-CN.md) · [按框架添加科学扩展](../extensions/AGENTS.zh-CN.md)

[分层测试](../../tests/test_layering_contract.py)规定的依赖方向如下。运行时只导入同层或左侧的下层模块，函数内导入也计入检查。

```text
interfaces ← display ← params ← diagnostics ← result ← store ← runtime ← nodes ← bins ← sample ← study ← __init__
```

- 低层需要识别节点或调用上层构造器时，在 [interfaces.py](interfaces.py) 定义协议或注册点，由实现层提供行为。计算器应能在没有 SQLAlchemy 的环境中运行。
- 新增动态参数时查看 [params/fields.py](params/fields.py)。复用 [RuntimeCalculatorBase](nodes/runtime_base.py) 的参数准备和执行流程。只增加科学测量时优先在相应的科学包中扩展。
- 变更节点类型时同步检查[编码与重建](nodes/serde.py)、[签名](result/signature.py)和[文本渲染](result/render.py)。先跑[签名往返测试](../../tests/test_signature_roundtrip.py)与[计算器契约](../../tests/test_calculate_contract.py)，核对已有配方的完整哈希。

## 宿主边界

遵循 [ADR-066](../../docs/adr/0066-explicit-calculators.zh-CN.md) 和[扩展约定](../extensions/AGENTS.zh-CN.md)。
导入任何分箱宿主前就应能使用[通用 Post 协议](nodes/post.py)。
结构转换保留原操作标识，由[装配模块](../_assembly.py)解析。
科学操作按宿主查找。查看字段操作用 `Post.for_family("field")`，需要完整清单时用
`Post.qualified()`。独立的粒子测量和单源后处理计算器采用显式导入。
在新进程中模拟其他扩展损坏，核对[首次导入与回放](../../tests/test_post_host_boundaries.py)。

## 命名与回放

在 [`__init__.py`](__init__.py) 核对公开名称。把配方标签与 `signature_name` 分开处理。
重命名类时检查显式持久化名称和[配方校验](nodes/recipes.py)。
同样的参数若会产生不同物理量，请同步更新 `signature_version`。

冻结对象、独立表和固定回执见 [Study 边界](study/AGENTS.zh-CN.md)。
