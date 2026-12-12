# FEAT-0024 · 从可读签名键独立还原计算器

[ADR-0025](../../adr/0025-readable-keys-and-bin-values.md)

## 复现

展示文本不能独立还原。离线任务与 Study 也需要可读键使用的注册类型检查。

## 方案

提供 calculator.signature_key 和 CalculatorBase.from_key。缓存继续使用完整签名哈希。可读键、任务和 Study 共享类型与版本检查。按键查元数据不构造计算器。

## 验收标准

- [x] 在只导入受信模块的新进程中还原过滤求和。保持输出顺序与嵌套参数。拒绝重复字段、未注册类型、版本漂移和无法还原的参数。

## 验证

`python -m pytest -m "not data and not slow" tests/test_readable_keys.py tests/test_signature_roundtrip.py tests/test_signature_type_identity.py`

[交接与验证](handoff.md)

## 结果

新进程重建了过滤后的质量求和计算器，签名哈希不变。按键查询元数据时没有调用构造函数。

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [三平台验证](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
