# FEAT-0024 · 从可读签名键独立还原计算器

[ADR-0025](../../adr/0025-readable-keys-and-bin-values.md)

## 复现

展示文本不能独立还原。离线任务与 Study 也需要可读键使用的注册类型检查。

## 方案

提供 calculator.signature_key 和 CalculatorBase.from_key。缓存继续使用完整签名哈希。可读键、任务和 Study 共享类型与版本检查。按键查元数据不构造计算器。

## 验收标准

在只导入受信模块的新进程中还原过滤求和。保持输出顺序与嵌套参数。拒绝重复字段、未注册类型、版本漂移和无法还原的参数。

## 验证

`python -m pytest -m "not data and not slow" tests/test_readable_keys.py tests/test_signature_roundtrip.py tests/test_signature_type_identity.py`

[交接及验证限制](handoff.md)
