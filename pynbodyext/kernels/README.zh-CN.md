# 数值算法

[English](README.md) · [包结构](../README.zh-CN.md) · [维护指南](AGENTS.zh-CN.md)

实时测量与已存数据分析共用同一套数值算法。处理独立数组时可以直接导入函数。
导入这些模块不会注册计算器，也不需要执行任何分箱查询。

```python
import numpy as np
from pynbodyext.kernels.vectors import spin_angle_deg
from pynbodyext.kernels.dynamics import epicyclic_frequency

assert spin_angle_deg([0, 0, 1], [0, 0, -1]) == 180
np.testing.assert_allclose(epicyclic_frequency([1, 2, 4], [10, 20, 40]), [20, 20, 20])
```

上例的本轮频率计算以 kpc 为半径单位，以 km/s 为速度单位，返回带有 km/s/kpc
单位的频率。各函数的单位和缺失值约定见对应的文档字符串。

| 计算内容 | 实现 |
| --- | --- |
| 向量方向、径向投影、环带与轨道频率 | [向量](vectors.py)、[动力学](dynamics.py)、[径向质量](radial.py) |
| 展开精度 | [嵌套方案](expansion.py)、[成对统计](_mode_statistics.py)、[受力诊断](field_diagnostics.py)和[独立核求和](force_reference.py) |
| 平滑势和测试粒子 | [球谐展开](_scf.py)、[物理单位](orbit_units.py)、[盘样条](_cylindrical.py)、[积分](_orbits.py)、[谱线](frequencies.py) |
| 恒星运动学 | [圆轨道参考](circularity.py)、[环带谐波](bars.py)、[归属](stellar_classification.py)、[镜像](_stellar_histograms.py)、[混合模型](_stellar_mixture.py)和[高斯 EM](_gaussian_em.py) |
| 暗晕边界 | [局部斜率](_steepening.py)、[球壳积分拟合](_truncated.py)、[轨道转向](_passages.py) |
| 网格分配、插值、实 FFT 波数与投影覆盖率 | [网格](grids.py)、[覆盖率](coverage.py) |
| 周期引力势海森矩阵、速度剪切与潮汐不变量 | [宇宙网](cosmic_web.py) |
| 丝状结构 | [骨架提取](_filament_detection.py)、[几何与距离](filaments.py)、[匹配](filament_matching.py)、[截面积分](_filament_sections.py) |
| 射线、体数据采样与积分曲线 | [直角网格射线](grid_rays.py)、[叶网格](leaf_grid.py)、[流线](streamlines.py) |
| 连通区域、边界表面与粒子几何 | [团块目录](clump_catalogue.py)、[表面](surfaces.py)、[邻域](neighbourhood.py) |
| 局部密度估计与粒子支撑域 | [邻域密度](environment.py)、[SPH 采样](sampling.py) |
| 六维度量和相体积 | [熵划分、平滑与超额质量](_phase_space.py) |
| 分组求和、速度矩与孔径内混合 | [统计矩](moments.py)、[运动学](kinematics.py) |
| 棒结构检测与丰度梯度 | [棒结构](bars.py)、[丰度](abundance.py)、[直线拟合](fitting.py) |
| 气体、引力不稳定性与环带透镜效应 | [气体](gas.py)、[金斯尺度](jeans.py)、[引力透镜](lensing.py) |
| 黑洞光度与反馈状态 | [吸积](accretion.py) |
| 气体热化学 | [氢平衡与分配](thermochemistry.py)、[离子表与插值](ionization.py) |
| 物理量列、单位与巡天距离 | [目录](catalogue.py)、[数值检查](values.py)、[观测距离](observation.py) |
| 区间、星表分组、加权分位数 | [边界](intervals.py)、[稳定分组](catalogue_groups.py)、[分位数](weighted_quantiles.py) |
| 光谱、位置速度与条件分布 | [通道积分](spectra.py)、[PPV](ppv.py)、[归一化](conditional.py) |
| 恒星形成、测光与极值 | [时间窗](formation.py)、[测光](photometry.py)、[极值](extrema.py) |

调用方先从选定的快照中提取粒子数组，再调用内核。[分箱测量](../calculate/bins/_measurements/)
负责提供粒子归属并检查参考系。[科学扩展](../extensions/README.zh-CN.md)
负责定义查询、参数与后处理操作。
