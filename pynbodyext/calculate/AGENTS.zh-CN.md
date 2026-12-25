# 维护计算器

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [术语与接口](REFERENCE.md) · [运行时](runtime/AGENTS.zh-CN.md) · [结果存储](store/AGENTS.zh-CN.md) · [分箱](bins/AGENTS.zh-CN.md) · [按框架添加科学扩展](../extensions/AGENTS.zh-CN.md)

[分层测试](../../tests/test_layering_contract.py)规定的依赖方向如下。运行时只导入同层或左侧的下层模块，函数内导入也计入检查。

```text
interfaces ← display ← params ← diagnostics ← result ← store ← runtime ← nodes ← bins ← sample ← study ← __init__
```

- 低层需要识别节点或调用上层构造器时，在 [interfaces.py](interfaces.py) 定义协议或注册点，由实现层提供行为。计算器应能在没有 SQLAlchemy 的环境中运行。
- 新增动态参数时查看 [params/fields.py](params/fields.py)。复用 [RuntimeCalculatorBase](nodes/runtime_base.py) 的参数准备和执行流程。只增加科学测量时优先在相应的科学包中扩展。
- 变更节点类型时同步检查[编码与重建](nodes/serde.py)、[签名](result/signature.py)和[文本渲染](result/render.py)。先跑[签名往返测试](../../tests/test_signature_roundtrip.py)与[计算器契约](../../tests/test_calculate_contract.py)，核对已有配方的完整哈希。

## 命名与回放

在 [`__init__.py`](__init__.py) 核对公开名称。把配方标签与 `signature_name` 分开处理。
重命名类时检查显式持久化名称、别名和[配方校验](nodes/recipes.py)。
同样的参数若会产生不同物理量，请同步更新 `signature_version`。
