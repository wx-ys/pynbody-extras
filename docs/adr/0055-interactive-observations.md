# ADR-055 · Interactive observations

Original proposal / 原提案 · [FEAT-0066](../work/FEAT-0066/en.md) · Implementation merged / 实现已合并 · [PR #115](https://github.com/wx-ys/pynbody-extras/pull/115)

Keep a single observation path. Bind vector declarations to the immutable View, retaining the old encoding when absent. Apply the camera basis before sample statistics. Use per-ray directions for radial lenses. Reject unsupported reconstructions. Preserve the scientific weighting and finite support rules of ADR-054. Share geometric neighbourhoods for compatible SPH requests within a slab while retaining field-specific missingness. Keep the existing upstream sampler separate.

Keep viewer state in viz above the calculation and plot packages. Resolve poses into ordinary requests. A preview can change sampling and precision. Only explicit full-resolution observation returns the scientific result to the caller. Store portable settings and explicit source identity, never callbacks, particle buffers or untrusted executable code. A pose change invalidates previous maps, a styling change reuses them. Linked sessions share only requested geometry in a common world frame. Recording seconds are independent of simulation times.

Extend ADR-019 with an opt-in gpu extra forwarded at the same exact core version. Import wgpu only at the explicit device boundary. Keep NumPy paths usable on headless and CPU-only installations. Device arrays, display colours and depth shading are transient.

Trace threshold surfaces on the measured field. Select the near entry of the first finite segment whose constant value reaches the threshold. Keep missing rays distinct from zero depth and reject unsupported gradients. Shading uses a separate display operation.

## 中文摘要

阈值表面取首个达到阈值的有限常值段入口。未命中与零深度分开，拒绝不支持的梯度场。光照只用于显示。

沿用现有观测、分箱与持久化契约，按光线投影矢量后再做统计。无矢量声明时保持旧配方编码。SPH 在单个薄层中共享几何，各字段独立处理缺测。交互状态留在 viz，区分视角与样式变化，预览和设备数据不进入科学结果。联动要求共用参考系。回放记录配置和明确的输入标识，操作时间独立于模拟时间。两种发行包增加可选 gpu 扩展，保留无设备的 NumPy 路径。
