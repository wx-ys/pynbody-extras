# ADR-053 · Sightline distributions and query keys

Original proposal / 原提案 · [FEAT-0064](../work/FEAT-0064/en.md) · Implementation merged / 实现已合并 · [PR #105](https://github.com/wx-ys/pynbody-extras/pull/105)

## Decision

Resolve a View query at construction using the bin pipeline syntax, an explicit set of supported built-in reductions and camera-specific operations. Keep the requested key as the output name and save the ordinary four projection fields. Never interpret raw volume field access or reload a formula from a display label. Particle totals, arbitrary transforms and custom reducers require separate scientific definitions and are rejected.

On camera rays the measure is positive finite weight times physical length, with unit weight by default. Use the left inverse of its normalized cumulative distribution in field space, including constant plateaus as atoms. End percentiles return limits of positive support. This makes subdividing a constant chord invariant and preserves the independent historical BinND interpolation rule. Split linear fields at limiter and weight crossings. Each piece contributes a quadratic cumulative function or an atom. Group requests by field and weight and share ordered endpoints. Keep the numerical C++ kernel optional. RMS is the square root of the second raw moment. Skewness is the third standardized population moment and is undefined at zero variance.

Keep existing validity and masking policies, require physical registration of panels, and reject ambiguous units before conversion. Preserve ordinary request signatures and keep transfer sampling separate from scientific integrals.

## 中文摘要

构造 View 时解析内置统计查询，保留输出键和原有四项投影配方。相机沿正权光程定义左连续逆分布，端点取有效支撑范围，保留常值平台的概率质量。限幅线性场按拐点和权重零点分段。同场同权的百分位数共用排序。BinND 保留原有样本插值规则。偏度采用总体标准化三阶中心矩，方差为零时未定义。原生内核可选。
