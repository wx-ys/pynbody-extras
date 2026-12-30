# 从分析问题找到实现

[English](README.md) · [安装](../README.zh-CN.md#安装) · [可运行示例](../examples/README.zh-CN.md) · [架构图](../docs/design/architecture.zh-CN.md) · [维护指南](AGENTS.zh-CN.md) · [按框架添加科学扩展](extensions/README.zh-CN.md)

## 从快照开始

| 目标 | Python 入口 | 代码与用法 |
| --- | --- | --- |
| 读取快照或推导气体字段 | `pynbody.load`、`pynbodyext.snapshots` | [原生读取与气体字段](snapshots/README.zh-CN.md) |
| 选择粒子并设置参考系 | `.filter(...)` 和 `.transform(...)` | [筛选](filters/README.zh-CN.md)和[变换](transforms/README.zh-CN.md) |
| 测量星系、比较目录或分析气体 | `pynbodyext.properties` | [按研究主题查找物理量](properties/README.zh-CN.md) |
| 制作径向剖面或二维地图 | `Bin1D`、`BinND` | [分箱查询](calculate/bins/README.zh-CN.md)和[逐项迁移对照](calculate/bins/MIGRATION.zh-CN.md) |
| 定义新物理量或组合多个输出 | `PropertyBase`、`PostprocessorBase`、`Pipeline` | [计算图](calculate/README.zh-CN.md)与[运行过程](calculate/runtime/README.zh-CN.md) |
| 计算孤立或周期引力势、加速度与潮汐张量 | `pynbodyext.gravity` | [引力](gravity/README.zh-CN.md)与[原生实现](../cpp/README.zh-CN.md) |
| 追踪前身星系并绘制并合树 | `SubLinkTree`、`plot_merger_tree` | [树拓扑](sublink.py)、[HDF5 读取](_sublink_io.py)与[绘图](plot/README.zh-CN.md) |
| 测量或处理图像和体数据 | `ImageData`、`RenderResult` | [数值成像](imaging/README.zh-CN.md) |
| 绘图、分组色条和局部放大 | `plot.panels.draw`、`viz.panels` | [绘图](plot/README.zh-CN.md)、[图像操作](plot/image/README.zh-CN.md) |
| 观测模拟、数组和已存体数据 | `viz.scene`、`viz.view`、`viz.HDF5Storage` | [可视化](viz/README.zh-CN.md) |
| 查找字段、匹配 ID 或检查原生扩展 | `get_array`、`match_ids`、`native_import_error` | [通用工具](util/README.zh-CN.md) |

## 追踪一次计算结果

`calculator.run(sim)` 执行计算图，返回 [Result](calculate/result/result.py)。
[存储接口](calculate/store/README.zh-CN.md)说明如何标识配方、编码结果与读取指定版本。

调用 `result.save(db)` 后，[Database](database/README.zh-CN.md) 协调输入和保存流程，
[ORM](orm/README.zh-CN.md) 将输入、配方和运行记录关联到回执，
[SQL 适配器](sql/README.zh-CN.md) 写入载荷并更新当前版本。
导出的 [StudyTable](calculate/study/table.py) 在数据库关闭后仍能读取。

单独计算和读取独立结果表都可以不安装 SQLAlchemy。完整安装会加入数据库支持。
旧模块名和持久化配方标识见[导入路径迁移说明](../docs/adr/0032-flat-packages-and-sql-backends.md)。

## 源码归属

[数值内核](kernels/README.zh-CN.md)处理输入值，[数据产品](products/README.zh-CN.md)负责数据格式和读写，
[分析函数](analysis/README.zh-CN.md)组合星表、历史序列与测量结果。
[宿主声明](_wiring.py)列出可信协议，[自动发现](_assembly.py)在首次使用时加载宿主扩展。
独立计算器显式导入。详见 [ADR-067](../docs/adr/0067-framework-boundaries.zh-CN.md)。
