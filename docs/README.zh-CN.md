# 科学分析与贡献指南

[English](README.md) · [包导航](../pynbodyext/README.zh-CN.md) · [可运行示例](../examples/README.zh-CN.md) · [设计](design/README.zh-CN.md) · [工作项](#工作项与交接)

[离线查找工具](agent/disclosure.zh-CN.md) · [用智能体规划分析](agent/README.zh-CN.md) · [科学文档字符串](agent/docstrings.zh-CN.md) · [公开 API 审计](agent/audit.zh-CN.md)

## 按分析问题查找示例

| 分析对象 | 指南 |
| --- | --- |
| 初次测量 | [在内存中创建三颗恒星](../README.zh-CN.md#第一次分箱) · [球壳流率、形态、剖面和 SPH 图](particle_recipes.zh-CN.md) |
| 快照输入 | [读取 AREPO 区域](arepo.zh-CN.md) · [选择粒子](../pynbodyext/filters/README.zh-CN.md) · [选定坐标系](../pynbodyext/transforms/README.zh-CN.md) |
| 星系结构与演化 | [自旋、束缚能与径向输运](galaxy_diagnostics.zh-CN.md) · [盘稳定性、棒模与空间场](fields_and_dynamics.zh-CN.md) |
| 粒子引力 | [选择边界、求解器和软化核](../pynbodyext/gravity/README.zh-CN.md) · [在固定场中求值](../examples/gravity_solvers.py) |
| 自适应引力势 | [选择与筛选势场](adaptive_potential.zh-CN.md) · [精度与性能](adaptive_validation.zh-CN.md) |
| 张量维里分析 | [分源动力学支撑、旋转棒与固定体积气体输运](tensor_virial.zh-CN.md) |
| 测试粒子动力学 | [重建引力势、积分轨道与解读频率图](orbits.zh-CN.md) |
| 恒星轨道 | [作用量、角变量与导引中心](actions.zh-CN.md) · [测量径向迁移](migration.zh-CN.md) |
| 固定势轨道叠加 | [构建轨道库、反演权重并检验退化](schwarzschild.zh-CN.md) · [科学对照和开销](schwarzschild_performance.zh-CN.md) |
| 恒星成分 | [测量同能量圆度、分类恒星并追踪粒子身份](stellar_decomposition.zh-CN.md) |
| 恒星成分制图 | [对比投影、轨道坐标与各成分收支](stellar_maps.zh-CN.md) |
| 角动量 | [分解引力矩，检验角动量交换、输运与时间积分](torque.zh-CN.md) |
| 相空间混合 | [估计六维密度与按粒子 ID 追踪超额质量](phase_space.zh-CN.md) |
| 恒星形成与气体 | [恒星形成与反馈](formation_and_feedback.zh-CN.md) · [热气体与粒子演化史](gas_and_histories.zh-CN.md) · [云团稳定性与曲面输运](gas_dynamics.zh-CN.md) |
| 气体化学 | [电离、自屏蔽、分子与冷却](thermochemistry.zh-CN.md) |
| 观测量 | [星系环境与光谱](environments_and_spectra.zh-CN.md) · [投影信号、流动与条件统计](observations_and_flows.zh-CN.md) |
| 大尺度结构 | [宇宙网分类、潮汐各向异性与自旋对齐](cosmic_web.zh-CN.md) |
| 丝状结构 | [提取骨架、匹配示踪物、测量剖面和输运](filaments.zh-CN.md) |
| 暗晕外围 | [密度最陡斜率、首次远心点与粒子分解](splashback.zh-CN.md) |
| 光度成分检出 | [在相关噪声下校准误检率、完整度与参数区间](photometric_calibration.zh-CN.md) |
| 二维结构分解 | [联合拟合投影质量和光度，比较有限孔径与外推占比](photometric_decomposition.zh-CN.md) |
| 模拟成像 | [光学薄 X 射线地图](xray_maps.zh-CN.md) · [拟合椭圆等光度线](isophotes.zh-CN.md) · [测量速度场椭圆](kinemetry.zh-CN.md) · [用多面板比较观测](observation_panels.zh-CN.md) |
| 气体可视化 | [统一相机投影与有序体渲染](volume_rendering.zh-CN.md) |
| 粒子相机 | [RGB、分块读取与远程交互](particle_rendering.zh-CN.md) · [大规模预览](particle_scaling.zh-CN.md) · [有限 SPH 视线](sph_cameras.zh-CN.md) · [运动、相机组与逐帧输出](particle_motion.zh-CN.md) |
| 绘图配色 | [物理量选色、项目配置与来源](plot_colors.zh-CN.md) |
| 矢量场 | [相机分量](vector_views.zh-CN.md) · [线积分卷积](line_integral_convolution.zh-CN.md) |
| 交互观测 | [相机控制与回放](interactive_observations.zh-CN.md) · [SPH 抽样](particle_previews.zh-CN.md) · [阈值表面](threshold_surfaces.zh-CN.md) · [GPU 预览](preview_effects.zh-CN.md) |
| 星气联合渲染 | [单元内梯度、星光衰减与多快照演化](evolving_volumes.zh-CN.md) |
| 恒星测光 | [单元质量守恒、恒星族合成和尘埃消光](conservative_starlight.zh-CN.md) |
| 目录与大体积数据 | [星系样本](galaxy_populations.zh-CN.md) · [粒子和目录测量](simulation_measurements.zh-CN.md) · [分块剖面、网格与光锥](grids_and_lightcones.zh-CN.md) |
| 保存的结果 | [数据库、粒子选择和研究](database.zh-CN.md) · [结果存储与重放](../pynbodyext/calculate/store/README.zh-CN.md) |

## 工作项与交接

先从[待办列表](work/INDEX.md)定位未完成工作，只读该项的 `meta.json`、双语规格和最新交接条目。
近期完成的工作在[工作目录](work/)，更早的详情通过[编号索引](history/README.zh-CN.md)回到 Git 查阅。

### 新建或接手

```bash
make work-item TYPE=bug TITLE_EN="Short English title" TITLE_ZH="简短中文标题"
make docs-index
```

- 按议题或规格开始，有议题时填入编号。目录名永久不变。即使在浅克隆中，分配器也会检查现存工作项和双语月度索引，写入文件前在共享 Git 目录中原子预留编号。创建中断可能留下空号。
- 从最新 main 开始。独立克隆无法看到彼此尚未发布的预留，集成前核对新增项，冲突时另取新号。不要填补空号或复用旧号。重新开启时分配新号并在 `related` 中写明原编号。
- 编号、负责人和状态以 `meta.json` 为准。未完成时使用 `draft`、`ready`、`in-progress`、`blocked` 或 `review`。在 `en.md` 和 `zh-CN.md` 中保留当前目标、必要事实、下一步和验收要求。需求变更先同步更新双语规格。
- 按[测试与评审流程](../AGENTS.zh-CN.md)执行。使用[模板字段](work/_template/handoff.md)向 `handoff.md` 按日期追加记录，写明失败和通过的检查、下一步和阻塞。不要写入密钥或机器专属路径。

### 完成与归档

1. 合并并验证后，把长期决策写入[设计记录](design/README.zh-CN.md)，行为契约写入所属参考文档，科学依据和用法写入指南，可复现证据写入测试、示例或基准。局限和迁移建议留在同一权威来源。保持双语互链，历史背景用编号或固定提交链接引用。
2. 在双语规格中补充结果，逐项验收并追加最终证据。把 `status` 改为 `done`，填写 `completed`（YYYY-MM-DD）、`resolution`、适用时的 `pr` 以及 `promoted`。列出相对仓库根目录的长期路径，例如 `["docs/database.md", "docs/database.zh-CN.md"]`。确认无内容需要提炼后才可填 `[]`。提交完整记录。
3. 按 UTC+08 保留**七个自然日**。12 月 21 日完成的工作保留至 12 月 27 日结束，12 月 28 日到期。只清理 `done`。未完成项即使 `updated` 很早或残留完成日期，也不会因此关闭。
4. 日常执行 `make docs-index` 刷新待办并清理已提交、无本地改动的到期记录。每种语言只留一行指向 Git 的编号索引。一起核对并提交双语索引和删除操作。遇到未提交文件或入链时，先处理再重试。已成功清理的各项独立生效。

| 操作 | 在项目环境中运行 |
| --- | --- |
| 刷新并清理（`make docs-index`） | `python scripts/archive_work_item.py --expired` |
| 只读检查（`make docs-check`） | `python scripts/check_docs.py` |
| 严格排查到期记录（`make docs-retention`） | `python scripts/check_docs.py --check-retention` |
| 对照集成基线核验编号保留 | `python scripts/check_docs.py --base origin/main` |
| 编辑中仅刷新待办 | `python scripts/render_index.py` |

[每日检查](../.github/workflows/work-retention.yml)单独核验保留边界。PR 检查会列出到期项并拒绝丢失编号。
[保留机制测试](../tests/test_docs_work_items.py)覆盖日期边界、浅克隆、并行工作树和写入中断恢复。
