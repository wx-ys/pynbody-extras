# 维护分箱测量

[计算器约定](../AGENTS.md) · [使用示例](README.md) · [ADR-033](../../../docs/adr/0033-bin-measurements-and-posts.md)

- 在 [extensions.py](extensions.py) 查看统计量和派生量的声明及版本约定。
  [扩展契约](../../../tests/test_bin_extensions.py)覆盖依赖、重建、失效和 SPH 适用性。
- 科学字段由 [science.py](science.py) 登记。保持底层数值函数与兼容的 properties 入口共用，
  用[径向测量测试](../../../tests/test_bin_radial_science.py)核对单位、轴、参考系和物理定义。
- [后处理](../nodes/post.py)只消费公开值。检查[配方与存储往返](../../../tests/test_composable_measurements.py)，
  并用[类型用例](../../../tests/typing/bin_fields.py)检查启用和关闭项目插件时的推断。
