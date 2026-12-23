# 维护物理量测量

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [测量索引](README.zh-CN.md) · [属性迁移对照表](../calculate/bins/MIGRATION.zh-CN.md)

## 选择实现位置

- 读取粒子时实现 `PropertyBase.calculate(sim, params)`。由调用者通过[筛选](../filters/README.zh-CN.md)和[变换](../transforms/README.zh-CN.md)选择粒子和参考系。说明物理单位、空输入和分母为零时的行为。
- 只处理一个上游结果时采用 `PostprocessorBase.process(value)`，通过 `source=` 声明依赖，见 [ADR-014](../../docs/adr/0014-dag-value-postprocessors.md)。先查阅[分箱查询](../calculate/bins/README.zh-CN.md)，复用现有的剖面和图像操作。
- 按物理量归类相关算法。共用的气体单位和球壳定义见 [`_gas.py`](_gas.py)，坐标和最小镜像处理见 [`_neighbourhood.py`](_neighbourhood.py)。
- 处理对齐的目录列、筛选行和按原顺序分组时复用 [`_catalogue.py`](_catalogue.py)，保持该模块独立于具体测量。数值输入可能与调用方共享内存，写入前先复制。用所在列的单位转换上下文处理筛选阈值，并由具体测量明确缺失值规则。参见[目录测试](../../tests/test_catalogue_columns.py)。

## 公开名称与验证

在 [`__init__.py`](__init__.py) 中导出计算器，保持 `signature_name` 可从公开路径导入。
同一配方的物理含义改变时评估 `signature_version`。核对[签名身份](../../tests/test_signature_type_identity.py)
和[运行时注解](../../tests/test_galaxy_runtime_hints.py)。

按改动范围检查[空输入](../../tests/test_properties.py)、[精度、旋转与单位](../../tests/test_inertia.py)
以及[球壳边界、速度阈值和流率正负号](../../tests/test_radial_mass_flux.py)。
使用 [Discovery 段](../../docs/agent/docstrings.zh-CN.md)自动生成科学查询路径，并执行
`uv run --no-sync python scripts/refresh_disclosure.py`。没有 `__all__` 的模块可通过文档声明以自身导入路径加入披露。
修改人工维护的测量表时保持中英文同步。
