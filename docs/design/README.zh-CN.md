# 设计与实施记录

[English](README.md) · [架构与状态归属](architecture.zh-CN.md) · [待办任务](../work/INDEX.md) · [历史记录](../history/README.zh-CN.md)

当前契约见 [CONTEXT.zh-CN.md](../../CONTEXT.zh-CN.md)，使用示例见[包导航](../../pynbodyext/README.zh-CN.md)。
下方的设计评审记录了这些契约的演变过程。采用提案前，先核对相应的[架构决策](../adr/)及其状态。
工作项的当前状态由 `docs/work/<ID>/meta.json` 记录。

[渐进式披露提案](../adr/0059-progressive-disclosure.zh-CN.md) · [API 审计依据](../agent/audit.zh-CN.md)

## 按变更查找实现

| 领域 | 实现与测试 | 决策与依据 |
| --- | --- | --- |
| 导入、模块归属与延迟循环 | [包级约定](../../pynbodyext/AGENTS.zh-CN.md)、[分层测试](../../tests/test_package_layers_contract.py) | [ADR-029](../adr/0029-implementation-ownership.md)、[TASK-0004](../work/TASK-0004/zh-CN.md)、[SPIKE-0004](../work/SPIKE-0004/zh-CN.md) 与后续的[功能包拆分](../adr/0032-flat-packages-and-sql-backends.md) |
| 计算、回放与结果检索 | [计算器](../../pynbodyext/calculate/AGENTS.zh-CN.md)、[身份测试](../../tests/test_logical_snapshot_identity.py) | [数据流评审](calculator-data-2026-12-12.zh-CN.md)、[身份解析提案](../work/SPIKE-0005/zh-CN.md) |
| 带类型的分箱测量与后处理 | [分箱扩展](../../pynbodyext/calculate/bins/AGENTS.zh-CN.md)、[迁移测试](../../tests/test_bin_property_migration.py) | [ADR-033](../adr/0033-bin-measurements-and-posts.md)、[FEAT-0044](../work/FEAT-0044/zh-CN.md) |
| 结果存储、元数据与 SQL 引擎 | [Database](../../pynbodyext/database/AGENTS.zh-CN.md)、[ORM](../../pynbodyext/orm/AGENTS.zh-CN.md)、[SQL](../../pynbodyext/sql/AGENTS.zh-CN.md)、[后端测试](../../tests/test_sql_workflows.py) | [FEAT-0033](../work/FEAT-0033/zh-CN.md)、[SQLite 日志选项](../work/FEAT-0032/zh-CN.md) |
| 回放、卡片与图像 | [展示测试](../../tests/test_display_styles.py)、[图像测试](../../tests/test_plot_image_bins.py) | [ADR-031](../adr/0031-replay-and-display-boundaries.md)、[TASK-0007](../work/TASK-0007/zh-CN.md)、[HTML 分发评审](../work/TASK-0005/zh-CN.md) |
| 模拟成像与图像排布 | [场景](../../pynbodyext/viz/README.zh-CN.md)、[面板](../observation_panels.zh-CN.md) | [ADR-056](../adr/0056-simulation-imaging-and-figures.zh-CN.md)、[三种算法对照](../work/SPIKE-0007/zh-CN.md) |
| SPH 投影调度、平滑长度和局部放大图 | [分箱](../../pynbodyext/calculate/bins/README.zh-CN.md)、[性能测量](../../benchmarks/README.zh-CN.md) | [ADR-057](../adr/0057-compatible-sph-execution.zh-CN.md) |
| 原生计算与数组归属 | [C++ 指南](../../cpp/README.zh-CN.md)、[数组测试](../../tests/test_gravity_views.py) | [粒子测量](../adr/0034-particle-measurement-kernels.md)、[投影](../adr/0035-projection-kernels.md)、[沉积](../adr/0036-deposition-and-catalogue-reductions.md)、[分箱与引力](../adr/0037-bin-assignment-and-direct-gravity.md)、[缓冲区归属](../adr/0038-native-array-ownership.md) |
| 网格中心采样 SPH | [配对实现](../../cpp/image/scatter.cpp)、[共用行块](../../tests/test_sph_multifield.py) | [ADR-058](../adr/0058-centre-sampled-sph.zh-CN.md)、[SPIKE-0008](../work/SPIKE-0008/zh-CN.md) |

## 复现科学结果

- 解读新的 TNG50 时间轴前，先对照一棵独立核验过的子树，逐点检查主分支、缺测原因和固定版本。[TASK-0006](../work/TASK-0006/zh-CN.md) 追踪这项验证。参见 [SubLink 与粒子重叠](../adr/0026-particle-overlap-and-sublink.md)和[时间轴与批量分析](../adr/0027-study-timeline-and-batches.md)。
- 复用历史结果前，先核对[粒子族视图中的气体字段](../work/BUG-0019/zh-CN.md)与[非默认引力设置](../work/BUG-0018/zh-CN.md)。[PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) 也覆盖了[线性色限](../work/BUG-0020/zh-CN.md)和[目录登记重试](../work/SPIKE-0003/zh-CN.md)。当时的 Windows、Ubuntu 与 macOS 验证结果对应那个版本。

## 数据库设计沿革

| 设计评审 | 决策与实施 |
| --- | --- |
| [粒子成员与输出检索](database-member-queries-2026-11-19.zh-CN.md) | [六阶段实施与验收](2026-11-19-pipeline-membership-and-result-queries-plan.zh-CN.md)、[ADR-024](../adr/0024-saved-members-and-output-discovery.md) |
| [研究与独立结果表](database-study-2026-11-16.zh-CN.md) | [ADR-021](../adr/0021-database-studies-and-detached-tables.md)、[SPIKE-0002](../work/SPIKE-0002/zh-CN.md) 和 [FEAT-0018](../work/FEAT-0018/zh-CN.md) 记录结果复用、失败单元和重新打开的处理规则 |
| [数据库用户接口](database-ux-2026-11-14.zh-CN.md) | [ADR-020](../adr/0020-database-user-interface.md)、交付 FEAT-0013–0017 的 [PR #55](https://github.com/wx-ys/pynbody-extras/pull/55) 和[使用指南](../database.zh-CN.md) |

## 2026-11-09 的 V1 记录

[V1 设计](v1-2026-11-09.md)和[实现审查](review-2026-11-09.md)以 `5df15dd` 为基线，
依据原设计文档第 21–22.7 节、项目需求、既有决策、源码与测试整理而成。
10 月 22 日的 Workspace/Artifact 整体重建方案留作历史参考。

- [实施计划](implementation-roadmap.md)、[既有决策索引](decisions.md)和[契约确认](implementation-approval.md)记录了 ADR-011–019 的由来。FEAT-0010 说明了粒子族分块的顺序约束。
- [本地交付审查](local-delivery-review-2026-11-09.md)早于[集成记录](integration-2026-11-09.md)。集成记录列出 BUG-0010–0012、FEAT-0005–0012 和 TASK-0002 的合并与验证情况。
- 对照[打包提案](packaging-decision.md)、[发行包归属](../adr/0019-full-core-distribution-ownership.md)与[实际安装矩阵](installation-matrix.md)。[11 月归档](../history/2026-11.zh-CN.md)链接到归档前的工作项和交接记录。
