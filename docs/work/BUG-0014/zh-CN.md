# BUG-0014 · 在计算器签名中保留分箱预计算项

[ADR-0025](../../adr/0025-readable-keys-and-bin-values.md)

## 复现

在变换内预计算的和，重放时从 [1, 3] 变成了 [3, 4]。用 NaN 填空时缓存未命中。限定父选择后，最后一格本应只含一颗恒星，却会得到两颗。

## 方案

把预计算项按次序记录进构造参数，统一单个字符串与序列的写法。组合时将查询提升到乘积网格一次。尊重指定的空值。按父选择隔离子缓存，过滤器使用规范哈希。

## 验收标准

懒计算哈希保持不变。预计算与懒计算身份分开。重放时在原坐标系内测量。无论先查母样本还是先查子样本，计数都应与相应粒子集合一致。

## 验证

`python -m pytest -m "not data and not slow" tests/test_bin_signature.py tests/test_saved_bins.py tests/test_pipeline_branch_scopes.py`

[交接及验证限制](handoff.md)
