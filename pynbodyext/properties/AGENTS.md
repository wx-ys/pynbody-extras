# 维护物理量测量

[上层约定](../AGENTS.md) · [用法](README.md)

- 读取粒子时实现 `PropertyBase.calculate(sim, params)`。只处理一个上游结果时采用 `PostprocessorBase.process(value)`，通过 `source=` 声明依赖，见 [ADR-014](../../docs/adr/0014-dag-value-postprocessors.md)。
- 由调用者通过[筛选](../filters/README.md)和[变换](../transforms/README.md)选择粒子和参考系。在公式中明确单位、零值和空输入行为。保持 `signature_name` 与公开导出一致。同一参数的物理含义改变时评估 `signature_version`。
- 用[基础测量测试](../../tests/test_properties.py)核对空输入，用[惯量测试](../../tests/test_inertia.py)核对精度、旋转与单位，用[流率测试](../../tests/test_radial_mass_flux.py)核对球壳边界、速度阈值和正负号。
