# 维护分析函数

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [分析导航](README.zh-CN.md)

- 将函数和对应的结果记录放在一起。导入分析模块时避免加载具体计算器。若确实依赖上游计算器，只在所需的执行分支中解析，见[轨道环境测量](catalogues/environment.py)。
- 使用[星表列工具](../kernels/catalogue.py)转换物理阈值，用[分组工具](../kernels/catalogue_groups.py)稳定分箱。掩码可能遮住底层列的单位。用 `values_in_column` 在主列的参考系中换算边界。运行 `python -m pytest tests/test_catalogue_columns.py`。
- 用 [timeline_values](histories/timeline.py) 一次读取映射或研究表。递增宇宙年龄使用 `snapshot_axis`。缺失时刻保留原因，采样间隔过大时在后一个端点标记中断，保留该点的测量。
- 对脱离数据库的[轨迹](histories/trajectories.py)进行索引前先调用 `validate_tracks`。按行保留重复查询。统计物理粒子群时要求 ID 唯一。未采样速度时该量不可用。先测试单个使用方，然后运行 `python -m pytest tests/test_particle_history_integration.py tests/test_particle_trajectories.py`。
- 检查[导入边界](../../tests/test_property_domains.py)。修改选定的公开名称时遵循[测量指引](../properties/AGENTS.zh-CN.md)。
