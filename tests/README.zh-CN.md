# 按变更查找测试

[English](README.md) · [仓库指南](../AGENTS.zh-CN.md) · [包维护导航](../pynbodyext/AGENTS.zh-CN.md) · [架构](../docs/design/architecture.zh-CN.md)

在开发环境的仓库根目录运行 pytest。先找与功能最接近的 `test_<feature>.py`，
再结合测量所跨越的接口补充契约测试。

| 变更 | 优先核对 |
| --- | --- |
| 快照读取与气体字段 | [分块读取](test_arepo.py)、[原生读取](test_arepo_snapshot.py)、[依赖与顺序](test_snapshot_fields.py)、[持久化副本](test_particle_cache_gadget.py) |
| 公开导入与安装 | [包分层](test_package_layers_contract.py)、[独立导入](test_flat_packages.py)、[发行包归属](test_installation_contract.py) |
| 计算节点或配方 | [计算图契约](test_calculate_contract.py)、[签名回放](test_signature_roundtrip.py)、[变换作用域](test_pipeline_branch_scopes.py) |
| 剖面或网格测量 | [测量组合](test_composable_measurements.py)、[单位](test_bin_scientific_units.py)、[归档值](test_saved_bins.py) |
| 引力 | [快照单位](test_gravity_snapshot_field.py)、[孤立模型](test_gravity_continuum.py)、[周期参考](test_gravity_ewald.py)、[网格模式](test_gravity_mesh.py)、[分裂核](test_gravity_split.py)、[FMM](test_gravity_fmm.py)、[分析接口](test_gravity_analysis.py) |
| 物理量 | [惯量](test_inertia.py)、[径向流率](test_radial_mass_flux.py)、[星系样本](test_galaxy_populations.py) |
| 检出和不确定性 | [校准和重拟合](test_photometry_calibration.py)、[协方差](test_photometry_covariance.py)、[投影导数](test_photometry_derivatives.py)、[存储与重放](test_photometry_workflow.py) |
| 二维光度分解 | [轮廓](test_photometry_profiles.py)、[像素](test_photometry_render.py)、[拟合](test_photometry_fit.py)、[边界](test_photometry_contracts.py)、[恢复](test_photometry_recovery.py)、[重放](test_photometry_workflow.py) |
| 作用量与恒星迁移 | [参考势](test_action_reference.py)、[角变量](test_action_angles.py)、[拟合](test_action_fit.py)、[焦距](test_focal_scan.py)、[导引半径](test_guiding_centre.py)、[演化](test_radial_migration.py)、[受力检验](test_action_quality.py)、[重放](test_action_workflow.py) |
| 自适应引力势 | [选模](test_adaptive_potential.py)、[解析检验](test_adaptive_science.py)、[球谐](test_expansion_statistics.py)与[网格](test_cylindrical_statistics.py)统计、[轨道](test_orbit_fidelity.py)及[重放](test_adaptive_workflow.py) |
| 恒星动力学分解 | [轨道特征](test_stellar_features.py)、[估计器](test_stellar_estimators.py)、[演化](test_stellar_history.py)、[流程与重放](test_stellar_workflow.py) |
| 恒星制图 | [测量、对齐与配方](test_stellar_maps.py)、[总览与布局](test_stellar_overview.py) |
| 轨道叠加 | [初值](test_schwarzschild_starts.py)、[驻留时间](test_schwarzschild_library.py)、[PSF 和矩](test_schwarzschild_signals.py)、[反演](test_schwarzschild_fit.py)、[解析对照](test_schwarzschild_science.py)、[收敛性](test_schwarzschild_comparisons.py)、[图像](test_schwarzschild_panels.py)、[流程](test_schwarzschild_workflow.py) |
| 张量维里分析 | [参考系](test_tensor_virial.py)、[分源求解](test_virial_gravity.py)、[时间导数](test_virial_history.py)、[气体边界](test_gas_virial.py)、[可复现实例](test_virial_example.py) |
| 图像或原生加速 | [像素顺序](test_plot_image_bins.py)、[扩展可用性](test_native_availability.py)、[原生计算对照](../cpp/README.zh-CN.md) |
| 数据库、版本与恢复 | [SQL 工作流](test_sql_workflows.py)、[结果版本](test_result_versions.py)、[故障恢复](test_database_member_recovery.py) |
| 并合树、研究和时间序列 | [SubLink](test_sublink.py)、[主分支](test_branch_study.py)、[红移对齐](test_study_redshift.py) |
| 仓库工具 | [指南导航](test_package_guides.py)、[工作项](test_docs_work_items.py)、[测量基准](test_measurement_benchmarks.py) |

[conftest.py](conftest.py) 管理共享夹具和数据标记。可复用的测试工具见
[calculate_helpers.py](calculate_helpers.py) 和 [native_helpers.py](native_helpers.py)。
[import_graph.py](import_graph.py) 可独立执行。[typing/bin_fields.py](typing/bin_fields.py) 由 mypy 检查。

```sh
python -m pytest -q tests/test_package_guides.py
python -m pytest -m "not data and not slow"
python -m pytest
```

最后一条命令包含数据测试，首次运行可能下载约 1.1 GB。
