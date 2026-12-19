# 工具层维护

[上层约定](../AGENTS.md) · [用法](README.md)

保持工具层独立于计算器类和数据库。依赖探测涉及进程缓存，
用[原生扩展测试](../../tests/test_native_availability.py)覆盖缺失和加载失败。
改动类路径解析时检查[签名身份](../../tests/test_signature_type_identity.py)
和[持久键](../../tests/test_flat_packages.py)。
