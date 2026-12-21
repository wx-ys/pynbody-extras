# 维护粒子筛选

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [用法](README.zh-CN.md)

- 在 [filt.py](filt.py) 用 `FilterBase` 定义谓词。动态参数通过 `Param` 声明字段和单位。在 [`__init__.py`](__init__.py) 导出时保持 `signature_name` 可从公开路径导入。
- `FamilyFilter` 对外返回掩码，内部用 `FilterResult` 传递粒子族。仅交集能保留明确的族约束。保留父选择的顺序和重复成员。全局字段与族字段重名时按 [ADR-030](../../docs/adr/0030-filter-family-views.md) 在读取时拒绝歧义。
- 布尔运算和视图消费由[筛选节点](../calculate/nodes/filters.py)处理。调整组合逻辑时核对[动态半径与观测记录](../../tests/test_selection_observations.py)和[签名回放](../../tests/test_signature_type_identity.py)。
