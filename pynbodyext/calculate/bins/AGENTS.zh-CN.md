# 维护分箱测量

[English](AGENTS.md) · [计算器约定](../AGENTS.zh-CN.md) · [使用示例](README.zh-CN.md) · [ADR-033](../../../docs/adr/0033-bin-measurements-and-posts.md) · [按框架添加科学扩展](../../extensions/AGENTS.zh-CN.md)

## 定位实现

| 修改目标 | 源码 | 回归测试 |
| --- | --- | --- |
| 轴与成员分配 | [nodes.py](nodes.py) 组合轴，[axis_materializer.py](axis_materializer.py) 确定边界，[executor.py](executor.py) 分配成员 | [分箱分配](../../../tests/test_bin_assignment.py) |
| 现场查询与缓存 | [result.py](result.py) 提供 `BinNDResult`，[query.py](query.py) 分派查询，[_query_cache.py](_query_cache.py) 管理缓存 | [选区与缓存](../../../tests/test_bins_cache_view.py) |
| 参考系有效期与标量列 | [_scope.py](_scope.py)、[columns.py](columns.py) 和 [ADR-081](../../../docs/adr/0081-composable-grid-measurements.zh-CN.md) | [执行作用域](../../../tests/test_bin_execution_scopes.py)、[选列](../../../tests/test_grid_selection.py)与[精度](../../../tests/test_per_bin_precision.py) |
| 共享测量 | [扩展接口](measurements/)与[私有测量实现](_measurements/) | [结果复用](../../../tests/test_shared_grid_measurements.py)与[径向成员](../../../tests/test_fixed_radial_membership.py) |
| 选列与归档 | [arrays.py](arrays.py) 定义各维字段，[archive.py](archive.py) 创建 `SavedBins` | [保存与读取](../../../tests/test_saved_bins.py) |
| 宿主协议 | [剖面](profiles.py)、[图像](images.py)和[体数据](volumes.py)定义带类型的计划与数据约定。[Field2D](arrays.py) 和 [MapJob](nodes.py) 提供字段操作。 | [后处理](../../../tests/test_composable_measurements.py) |
| 值转换与共享列标识 | [适配器](_adapters/)将所选字段交给目标宿主，并保留测量时记录的设置。 | [宿主隔离](../../../tests/test_post_host_boundaries.py) |
| 现场与存档字段的像素边界和面积 | [_projection.py](_projection.py) | [职责边界](../../../tests/test_scientific_layout.py) |
| 科学计算内核 | [数值内核](../../kernels/AGENTS.zh-CN.md)接收输入值，[适配器](_adapters/)处理分箱选择与宿主方法 | [径向字段](../../../tests/test_bin_radial_science.py) |
| SPH 几何、散射与渲染接口 | [_sph/geometry.py](_sph/geometry.py)、[scatter.py](_sph/scatter.py)、[upstream.py](_sph/upstream.py) | [执行](../../../tests/test_sph_execution.py) |

## 添加测量

- 二维字段操作放在 [field_posts](../../extensions/field_posts/)，继承 `Post` 并设置 `family = "field"`。图像、剖面和体数据操作分别继承 `ImagePost`、`ProfilePost` 和 `VolumePost`。字段沿用分箱轴序，图像沿用像素顺序。读取已归档的测量结果应能独立于粒子测量扩展。
- 在 [statistics.py](statistics.py) 查看 `@statistic`，在 [extensions.py](extensions.py) 查看 `@derived` 和查询版本约定。
  [扩展契约](../../../tests/test_bin_extensions.py)覆盖依赖、重建、失效和 SPH 适用性。
- 科学字段与查询工厂放在 [bin_derived](../../extensions/bin_derived/)，由 [science.py](science.py) 提供已发现的快捷方法。保持底层数值函数与兼容的 properties 入口共用，
  用[径向测量测试](../../../tests/test_bin_radial_science.py)核对单位、轴、参考系和物理定义。
- [后处理](../nodes/post.py)只消费公开值。检查[配方与存储往返](../../../tests/test_composable_measurements.py)，
  并用[类型用例](../../../tests/typing/bin_fields.py)检查启用和关闭项目插件时的推断。

## 核对自动发现

使用 [query_factories()](science.py) 和 [DEFAULT_REGISTRY.derived_definitions()](registries.py)
读取已提交注册项的只读快照，后者包含隐藏列。重新生成[发布目录](../../../docs/adr/0069-flat-disclosure.zh-CN.md)
之前运行 `python scripts/build_disclosure.py --audit-docs`。核对[列文档](../../../tests/test_bin_column_docs.py)
和[快照关联](../../../tests/test_registry_audit.py)。

在发行版中，用 `disclose(kind="derived", axes=("rxy",))` 按声明的坐标筛选可见列，
用 `disclose("binnd/derived/A2", level=2)` 查看字段要求。
得到实测网格后，调用 `grid.queries.names()` 进一步检查实时可用条件。

## 保持延迟导入

将绘图导入推迟到调用时，见[导入测试](../../../tests/test_bins_import_weight.py)。
只有 [_pynbody_render.py](_sph/_pynbody_render.py) 能调用 `pynbody.sph._render`，见[接口契约](../../../tests/test_pynbody_render_contract.py)。
投影调度和平滑长度复用遵循 [ADR-057](../../../docs/adr/0057-compatible-sph-execution.zh-CN.md)。
改动前核对[批处理计算](../../../tests/test_sph_execution.py)和[缓存匹配条件](../../../tests/test_sph_prepared.py)。
中心采样的原生分派遵循 [ADR-058](../../../docs/adr/0058-centre-sampled-sph.zh-CN.md)。
检查[逐像素一致性](../../../tests/test_sph_centre.py)和[树复用](../../../tests/test_sph_tree_reuse.py)。
