# 独立研究结果

[English](AGENTS.md) · [计算框架](../AGENTS.zh-CN.md) · [数据库契约](../../database/REFERENCE.md#database-studies-adr-021)

[定义](definition.py)负责对象顺序、标签和摘要。检查[冻结研究](../../../tests/test_database_study.py)。
[结果表](table.py)负责独立单元格、掩码和可移植序列化。检查[表的往返](../../../tests/test_study_table.py)与[时间轴缺口](../../../tests/test_branch_study.py)。

- `SavedResultRef` 固定数据库、输入、计算器和版本。验证[回执读取](../../../tests/test_study_receipt_reads.py)，同时检查 StudyCell.ref 与 recovery_ref。
- `SavedResultRef` 随值传入[交互记录](../../viz/interactive/_recording.py)、[光锥](../../analysis/lightcone.py)与[角动量历史](../../analysis/histories/_angular.py)。即使没有直接导入也需检查序列化。
- `SavedResultRef` 也可以经[可视化加载](../../viz/storage.py)传到数据库读取接口。
  修改引用格式时验证[局部加载](../../../tests/test_viz_storage.py)、[光锥](../../../tests/test_lightcone.py)与[力矩](../../../tests/test_torque_models.py)。
- `TimelineView` 区分过滤、失败与未知节点。比较[红移](../../../tests/test_study_redshift.py)时保留单位、成功返回的空值和覆盖范围。

用 `python -m pytest` 运行上述测试。缺少数据库绑定时仍需能加载这个包。
