# 设计与实施记录

[English](README.md) · [架构与状态归属](architecture.zh-CN.md) · [待办任务](../work/INDEX.md) · [历史记录](../history/README.zh-CN.md)

按[模块地图](../../pynbodyext/AGENTS.zh-CN.md)选入口，用[源码查询](../agent/locate.zh-CN.md)找定义、调用者和测试。
用法由专题指南维护，当前行为由所属模块的 REFERENCE 和测试定义。ADR 保留理由、科学假设与适用版本，
后续决策优先。日期命名的设计稿仅说明当时的选择。进度查工作索引，过去的实施细节按编号查历史提交。

## 按变更查找实现

| 领域 | 实现与测试 | 决策与依据 |
| --- | --- | --- |
| 快照读取与派生数组 | [数据层](../../pynbodyext/snapshots/AGENTS.zh-CN.md) · [原生读取](../../tests/test_arepo_snapshot.py) | [ADR-080 与复用审查](../adr/0080-snapshot-boundary.zh-CN.md) |
| 测量参考系 | [变换](../../pynbodyext/transforms/README.zh-CN.md)、[退出检查](../../tests/test_transform_exit_safety.py) | [ADR-093](../adr/0093-measurement-frames.zh-CN.md) |
| 局部开发和共享契约 | [验证与变更范围](locality.zh-CN.md) | [ADR-079](../adr/0079-local-contracts.zh-CN.md) |
| 导入、模块归属与延迟循环 | [包级约定](../../pynbodyext/AGENTS.zh-CN.md)、[分层测试](../../tests/test_package_layers_contract.py) | [模块归属](../adr/0029-implementation-ownership.md)、[框架边界](../adr/0067-framework-boundaries.zh-CN.md) |
| 随包工具目录 | [读取指南](../agent/disclosure.zh-CN.md)、[API 审计](../agent/audit.zh-CN.md)、[目录测试](../../tests/test_flat_discovery.py) | [ADR-069](../adr/0069-flat-disclosure.zh-CN.md) 定义了 `disclose()` 返回的扁平映射 |
| 丝状结构与输运 | [指南](../filaments.zh-CN.md)、[数值检验](../../tests/test_filament_numerics.py)和[截面检验](../../tests/test_filament_measurements.py) | [ADR-077](../adr/0077-filaments.zh-CN.md) 区分几何骨架、密度脊线与连通分支持久性 |
| 科学扩展与独立计算器 | [编写指南](../../pynbodyext/extensions/README.zh-CN.md)、[宿主测试](../../tests/test_host_lifecycle.py) | [显式导入](../adr/0066-explicit-calculators.zh-CN.md)、[输入和注册规则](../adr/0068-scientific-inputs.zh-CN.md) |
| 计算、回放与结果检索 | [计算器](../../pynbodyext/calculate/AGENTS.zh-CN.md)、[身份测试](../../tests/test_logical_snapshot_identity.py) | [输入身份](../adr/0062-scientific-consistency.zh-CN.md)、[查找与复用](../adr/0063-scientific-lookups.zh-CN.md)、[配方快照](../adr/0064-recipe-snapshots.zh-CN.md) |
| 带类型的分箱测量与后处理 | [分箱扩展](../../pynbodyext/calculate/bins/AGENTS.zh-CN.md)、[迁移测试](../../tests/test_bin_property_migration.py) | [测量类型](../adr/0033-bin-measurements-and-posts.md)、[加权查询](../adr/0054-weighted-query-contract.md) |
| 暗晕边界 | [剖面与粒子测量](../splashback.zh-CN.md)、[轨道对照](../../tests/test_splashback_orbits.py) | [ADR-076](../adr/0076-halo-boundaries.zh-CN.md) |
| 作用量和恒星输运 | [正则坐标](../actions.zh-CN.md)、[迁移收支](../migration.zh-CN.md)、[重放](../../tests/test_action_workflow.py) | [ADR-090](../adr/0090-actions-and-migration.zh-CN.md) |
| 二维投影结构 | [模型与测量](../photometric_decomposition.zh-CN.md)、[重放](../../tests/test_photometry_workflow.py) | [ADR-084](../adr/0084-photometric-decomposition.zh-CN.md)、[ADR-091](../adr/0091-photometric-calibration.zh-CN.md) |
| 固定势轨道反演 | [参考系和假设](../schwarzschild.zh-CN.md)、[解析对照](../../tests/test_schwarzschild_science.py) | [ADR-085](../adr/0085-orbit-superposition.zh-CN.md) |
| 恒星归属和身份 | [方法与收支](../stellar_decomposition.zh-CN.md)、[工作流](../../tests/test_stellar_workflow.py) | [ADR-082](../adr/0082-stellar-decomposition.zh-CN.md) |
| 恒星成分制图 | [投影与相空间图](../stellar_maps.zh-CN.md)、[测试](../../tests/test_stellar_maps.py) | [ADR-083](../adr/0083-stellar-maps.zh-CN.md) |
| 张量维里分析 | [参考系与控制体](../tensor_virial.zh-CN.md)、[解析检验](../../tests/test_tensor_virial.py) | [ADR-092](../adr/0092-tensor-virial.zh-CN.md) |
| 结果存储、元数据与 SQL 引擎 | [Database](../../pynbodyext/database/AGENTS.zh-CN.md)、[ORM](../../pynbodyext/orm/AGENTS.zh-CN.md)、[SQL](../../pynbodyext/sql/AGENTS.zh-CN.md)、[后端测试](../../tests/test_sql_workflows.py) | [SQL 后端](../adr/0032-flat-packages-and-sql-backends.md)、[SQLite 日志选项](../database.zh-CN.md#本地-sqlite-日志检查点与备份) |
| 回放、卡片与图像 | [展示测试](../../tests/test_display_styles.py)、[图像测试](../../tests/test_plot_image_bins.py) | [ADR-031](../adr/0031-replay-and-display-boundaries.md) |
| 模拟成像与图像排布 | [场景](../../pynbodyext/viz/README.zh-CN.md)、[面板](../observation_panels.zh-CN.md) | [交互观测](../adr/0055-interactive-observations.md)、[数值成像与绘图](../adr/0056-simulation-imaging-and-figures.zh-CN.md) |
| SPH 投影调度、平滑长度和局部放大图 | [分箱](../../pynbodyext/calculate/bins/README.zh-CN.md)、[性能测量](../../benchmarks/README.zh-CN.md) | [ADR-057](../adr/0057-compatible-sph-execution.zh-CN.md) |
| 原生计算与数组归属 | [C++ 指南](../../cpp/README.zh-CN.md)、[数组测试](../../tests/test_gravity_views.py) | [粒子测量](../adr/0034-particle-measurement-kernels.md)、[投影](../adr/0035-projection-kernels.md)、[沉积](../adr/0036-deposition-and-catalogue-reductions.md)、[分箱与引力](../adr/0037-bin-assignment-and-direct-gravity.md)、[缓冲区归属](../adr/0038-native-array-ownership.md) |
| 网格中心采样 SPH | [配对实现](../../cpp/image/scatter.cpp)、[共用行块](../../tests/test_sph_multifield.py) | [ADR-058](../adr/0058-centre-sampled-sph.zh-CN.md) |

## 复现科学结果

- 解读新的 TNG50 时间轴前，先对照一棵独立核验过的子树，逐点检查主分支、缺测原因和固定版本。[TASK-0006](../work/INDEX.md) 追踪这项验证。参见 [SubLink 与粒子重叠](../adr/0026-particle-overlap-and-sublink.md)和[时间轴与批量分析](../adr/0027-study-timeline-and-batches.md)。
- 复用历史结果前，先核对[粒子族视图中的气体字段](../adr/0030-filter-family-views.md)、[非默认引力设置](https://github.com/wx-ys/pynbody-extras/pull/63)和[输入修订](../adr/0062-scientific-consistency.zh-CN.md)。保留固定版本的观测。若读取器拒绝旧格式或缓存身份存疑，请用原始输入在新数据库中重新测量。详见[支持范围](../adr/0068-scientific-inputs.zh-CN.md#支持范围)。

## 已被替代的设计

- [ADR-059](../adr/0059-progressive-disclosure.zh-CN.md) 和 [ADR-060](../adr/0060-packaged-disclosure.zh-CN.md) 记录了原有的主题与行动菜单。查询随包工具时，按[当前指南](../agent/disclosure.zh-CN.md)用 `kind` 和 `system` 筛选。
- [ADR-061](../adr/0061-scientific-source-layout.zh-CN.md)、[ADR-065](../adr/0065-host-extensions.zh-CN.md) 和 [ADR-066](../adr/0066-explicit-calculators.zh-CN.md) 记录了包结构调整过程。[ADR-067](../adr/0067-framework-boundaries.zh-CN.md) 移除了旧版兼容路径，[ADR-068](../adr/0068-scientific-inputs.zh-CN.md) 列出已移除的读取器和二进制接口。

## 数据库设计沿革

| 设计评审 | 决策与实施 |
| --- | --- |
| [计算、存储和查询](calculator-data-2026-12-12.zh-CN.md) | [结果存储](../../pynbodyext/calculate/store/README.zh-CN.md)与[现行数据库指南](../database.zh-CN.md) |
| [粒子成员与输出检索](database-member-queries-2026-11-19.zh-CN.md) | [六阶段实施与验收](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/design/2026-11-19-pipeline-membership-and-result-queries-plan.zh-CN.md)、[ADR-024](../adr/0024-saved-members-and-output-discovery.md) |
| [研究与独立结果表](database-study-2026-11-16.zh-CN.md) | [ADR-021](../adr/0021-database-studies-and-detached-tables.md) 和 [PR #56](https://github.com/wx-ys/pynbody-extras/pull/56) 记录结果复用、失败单元和重新打开的处理规则 |
| [数据库用户接口](database-ux-2026-11-14.zh-CN.md) | [ADR-020](../adr/0020-database-user-interface.md)、交付 FEAT-0013–0017 的 [PR #55](https://github.com/wx-ys/pynbody-extras/pull/55) 和[使用指南](../database.zh-CN.md) |

## 早期设计

[V1 设计](v1-2026-11-09.md)、[契约确认](implementation-approval.md)和[打包提案](packaging-decision.md)保留早期约束。
当前行为见 ADR-011 至 019 及[安装矩阵](installation-matrix.md)。交付与验收细节可从[历史索引](../history/README.zh-CN.md)追溯。
