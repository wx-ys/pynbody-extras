# 维护物理量测量

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [测量索引](README.zh-CN.md) · [属性迁移对照表](../calculate/bins/MIGRATION.zh-CN.md)

## 选择实现位置

本包集中提供选定的公开名称。实际修改请按[测量索引](README.zh-CN.md)找到定义模块。职责划分和导入边界见[扩展维护指引](../extensions/AGENTS.zh-CN.md)和 [ADR-067](../../docs/adr/0067-framework-boundaries.zh-CN.md)。

| 工作内容 | 实现位置 |
| --- | --- |
| 读取选定的粒子 | [粒子测量](../extensions/properties/)，例如[气体流动](../extensions/properties/flows.py) |
| 处理一个上游值 | [后处理器](../extensions/postprocessors/)，例如[质量负载因子](../extensions/postprocessors/flows.py) |
| 在多个测量之间复用计算 | [数值算法](../kernels/)或[共用工具](../extensions/_shared/)，例如[分箱轴](../extensions/properties/_axes.py)、[气体](../extensions/properties/_gas.py)、[坐标](../kernels/neighbourhood.py) |
| 匹配星表行或跨时间追踪粒子 | [分析维护指引](../analysis/AGENTS.zh-CN.md)、[星表匹配](../analysis/catalogues/matching.py)和[粒子轨迹](../analysis/histories/trajectories.py) |
| 读写数据产品 | [产品维护指引](../products/AGENTS.zh-CN.md)、[网格产品](../products/grid.py)和[字段分块](../products/_field_blocks.py) |

- 读取粒子时实现 `PropertyBase.calculate(sim, params)`，保留调用者指定的[筛选条件](../filters/README.zh-CN.md)和[参考系](../transforms/README.zh-CN.md)。说明物理单位、空输入和分母为零时的行为。
- 处理一个上游结果时实现 `PostprocessorBase.process(value)`，通过 `source=` 声明依赖，见 [ADR-014](../../docs/adr/0014-dag-value-postprocessors.md)。若要给某类值增加具名操作，请查阅[分箱和 Post 接口](../calculate/bins/README.zh-CN.md)。
- 新的独立计算器直接从实现模块导入。导入时会注册显式声明的 `signature_name`。共用代码应独立于具体计算器。对齐目录行和按条件筛选时使用[列处理工具](../kernels/catalogue.py)，稳定分组时使用[分箱工具](../kernels/catalogue_groups.py)。写入前先复制借用的输入，并保留各列的单位转换上下文。

## 公开名称与验证

选定的别名只在[公开入口](__init__.py)的 `TYPE_CHECKING` 中从定义模块导入一次。路由提供 `__all__` 及双语测量索引的名称列。仅新增归属模块需要补充双语主题行。物理含义改变时评估 `signature_version`。检查[定义模块](../../tests/test_property_domains.py)、[计算器身份](../../tests/test_measurement_owners.py)和[运行时注解](../../tests/test_galaxy_runtime_hints.py)。

按改动范围检查[空选区](../../tests/test_properties.py)、[旋转与单位](../../tests/test_inertia.py)或[球壳边界及流率正负号](../../tests/test_radial_mass_flux.py)。修改随包签名或导入路径后，刷新[可信配方重建表](../../scripts/refresh_routes.py)。发布前遵循[披露规范](../../docs/agent/docstrings.zh-CN.md)并[刷新离线目录](../../scripts/refresh_disclosure.py)。中英文测量索引保持同步。
