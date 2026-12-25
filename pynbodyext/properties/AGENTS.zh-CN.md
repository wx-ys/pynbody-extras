# 维护物理量测量

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [测量索引](README.zh-CN.md) · [属性迁移对照表](../calculate/bins/MIGRATION.zh-CN.md)

## 选择实现位置

本包保留历史导入路径、目录和演化史函数、结果记录及数据交换工具。新增计算器时参见[扩展维护指引](../extensions/AGENTS.zh-CN.md)和 [ADR-066](../../docs/adr/0066-explicit-calculators.zh-CN.md)。

| 工作内容 | 实现位置 |
| --- | --- |
| 读取选定的粒子 | [粒子测量](../extensions/properties/)，例如[气体流动](../extensions/properties/flows.py) |
| 处理一个上游值 | [后处理器](../extensions/postprocessors/)，例如[质量负载因子](../extensions/postprocessors/flows.py) |
| 在多个测量之间复用计算 | [共用数值函数](../extensions/_shared/)，例如[分箱轴](../extensions/_shared/axes.py)、[气体](../extensions/_shared/gas.py)、[坐标](../extensions/_shared/neighbourhood.py) |
| 匹配星表行或跨时间追踪粒子 | [星表匹配](catalogues/matching.py)和[粒子轨迹](histories/trajectories.py) |
| 读写数据产品 | [网格产品](products.py)和[字段分块](_field_blocks.py) |

- 读取粒子时实现 `PropertyBase.calculate(sim, params)`，保留调用者指定的[筛选条件](../filters/README.zh-CN.md)和[参考系](../transforms/README.zh-CN.md)。说明物理单位、空输入和分母为零时的行为。
- 处理一个上游结果时实现 `PostprocessorBase.process(value)`，通过 `source=` 声明依赖，见 [ADR-014](../../docs/adr/0014-dag-value-postprocessors.md)。若要给某类值增加具名操作，请查阅[分箱和 Post 接口](../calculate/bins/README.zh-CN.md)。
- 新的独立计算器直接从实现模块导入。导入时会注册显式声明的 `signature_name`。共用代码应独立于具体计算器。对齐目录行、按条件筛选和稳定分组时使用[目录工具](../extensions/_shared/catalogue.py)。写入前先复制借用的输入，并保留各列的单位转换上下文。

## 兼容性与验证

保留[公开入口](__init__.py)中的现有名称、历史模块路径和对应的 `.pyi` 导出。物理含义改变时评估 `signature_version`。保留 [DehnenResult](../extensions/properties/bar_pattern_speed.py) 等结果的持久化标识。检查[模块别名](../../tests/test_property_domains.py)、[计算器身份](../../tests/test_measurement_owners.py)和[运行时注解](../../tests/test_galaxy_runtime_hints.py)。

按改动范围检查[空选区](../../tests/test_properties.py)、[旋转与单位](../../tests/test_inertia.py)或[球壳边界及流率正负号](../../tests/test_radial_mass_flux.py)。修改随包签名或导入路径后，刷新[可信配方重建表](../../scripts/refresh_routes.py)。发布前遵循[披露规范](../../docs/agent/docstrings.zh-CN.md)并[刷新离线目录](../../scripts/refresh_disclosure.py)。中英文测量索引保持同步。
