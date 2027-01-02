# 科学分析与贡献指南

[English](README.md) · [包导航](../pynbodyext/README.zh-CN.md) · [可运行示例](../examples/README.zh-CN.md) · [设计](design/README.md) · [开发工作流程（英文）](README.md#work-items-and-handoff)

[离线查找工具](agent/disclosure.zh-CN.md) · [用智能体规划分析](agent/README.zh-CN.md) · [科学文档字符串](agent/docstrings.md) · [公开 API 审计](agent/audit.md)

## 按分析问题查找示例

| 分析对象 | 指南 |
| --- | --- |
| 初次测量 | [从三颗恒星到质量图](first_measurement.zh-CN.md) · [球壳流率、形态、剖面和 SPH 图](particle_recipes.zh-CN.md) |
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
