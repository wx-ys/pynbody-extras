# FEAT-0030 · 测量径向质量流率并按查询顺序匹配粒子 ID

[English](en.md) · [交接记录](handoff.md)

## 目标

在选定的快照视图上测量球壳内的瞬时质量流率，并根据粒子或示踪粒子 ID 列表找到对应行。沿用现有 Calculator DAG、输入身份、SubLink 拓扑与存储约定。

## 验收标准

- [x] `RadialMassFlux(rmin, rmax)` 在当前参考系中计算质量乘以径向速度的有符号和，再除以壳厚。球壳左闭右开，排除原点，空壳为零。支持流入、流出、净流率、径向速率下限、自选质量字段及带单位的动态半径。
- [x] 验证原生气体视图、配方重建、单位换算和无效输入。计算器不隐式居中、处理周期边界或添加哈勃流。
- [x] `pynbodyext.util.arrays.match_ids(reference, query)` 返回两组整数索引。参考 ID 唯一，保留查询顺序和重复项，忽略缺失项。全未命中时返回空索引，有符号与无符号整数混用时仍须精确匹配。
- [x] 用中英文说明测量参考系、流率符号与 ID 匹配规则。

## 结果

[PR #65](https://github.com/wx-ys/pynbody-extras/pull/65) 于 2026-12-16 合并（`956f9ce`）。[验证记录](handoff.md)

[使用示例](../../particle_recipes.zh-CN.md#球壳流率与粒子-id) 演示气体流出测量和重复 ID 查询。流率单位为 Msol/yr，流入为负，流出为正。ID 匹配只给出两侧数组的行号，不能据此推断演化关系。

[流率测试](../../../tests/test_radial_mass_flux.py) 覆盖符号和单位换算，并在真实 Gadget 视图上对照 pynbody 的径向速度。[ID 测试](../../../tests/test_match_ids.py) 覆盖顺序、重复、缺失和整数边界。详见[本地验证记录](handoff.md)。
