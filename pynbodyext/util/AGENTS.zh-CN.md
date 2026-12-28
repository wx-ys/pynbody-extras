# 维护通用工具

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [用法](README.zh-CN.md)

保持工具层独立于计算器类和数据库。

- 要求存储列或显式[气体定义](../snapshots/AGENTS.zh-CN.md)时，复用[粒子输入检查](_particle_fields.py)。分别验证冷、热缓存，并在选择期间保留单位。
- 修改字段读取或行选择时验证[派生数组](../../tests/test_util_arrays.py)和[整数 ID 匹配](../../tests/test_match_ids.py)。
- 依赖探测会在进程内缓存结果，用[原生扩展测试](../../tests/test_native_availability.py)覆盖缺失和加载失败。
- 改动类路径解析时检查[签名身份](../../tests/test_signature_type_identity.py)和[持久键](../../tests/test_flat_packages.py)。
