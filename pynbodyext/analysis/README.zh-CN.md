# 已测量数据的分析

[English](README.md) · [包导航](../README.zh-CN.md) · [维护指引](AGENTS.zh-CN.md) · [测量索引](../properties/README.zh-CN.md)

这些函数接受星表列、研究结果和已测量的数组。可以直接导入，也可以使用测量索引里的公开入口。

```python
from pynbodyext.analysis.catalogues.population import conditional_percentiles

sample = conditional_percentiles([9.1, 9.6, 10.3], [1.0, 2.0, 3.0], [9, 10, 11], percentiles=[50])
assert sample.counts.tolist() == [2, 1]
```

| 输入 | 相关模块 |
| --- | --- |
| 星表列 | [匹配](catalogues/matching.py)、[样本统计](catalogues/population.py)和[聚类](catalogues/clustering.py) |
| 快照或研究表 | [时刻与覆盖](histories/timeline.py)、[粒子轨迹](histories/trajectories.py)、[质量组装](histories/assembly.py)和[事件窗口](histories/windows.py) |
| 多个时刻的骨架图 | [分支匹配与歧义](histories/filaments.py)、[测量指南](../../docs/filaments.zh-CN.md) |
| 暗晕边界 | [首次轨道转向](histories/splashback.py)、[事件统计](histories/halo_boundary.py)和[密度测量](../../docs/splashback.zh-CN.md) |
| 按物理区域选势 | [自适应拟合](adaptive.py)、[源预算](_potential_sources.py)、[候选比较](_potential_search.py)和[精度报告](potential_quality.py) |
| 已定心粒子或已保存的势场 | [引力势拟合](potential.py)、[测试粒子轨道](orbits.py)和[频率图](frequencies.py) |
| 轨道不变量与迁移 | [作用量](actions.py)、[轨道拟合](action_fit.py)、[焦距扫描](focal_scan.py)、[导引中心](guiding.py)和[恒星演化史](histories/migration.py) |
| 固定场与示踪星族 | [轨道叠加接口](schwarzschild/__init__.py)、[权重和诊断](../../docs/schwarzschild.zh-CN.md) |
| 恒星分解 | [测量结果](stellar.py)、[特征输入](stellar_features.py)、[成分演化](histories/components.py) |
| 相空间样本 | [质量密度和超额质量](phase_space.py)、[追踪的粒子群](histories/phase_space.py) |
| 角动量 | [带符号的力矩与空间汇总](torque.py)、[时间预算](histories/angular_momentum.py) |
| 张量维里分析 | [粒子矩](virial.py)、[气体应力](gas_virial.py)、[时间导数](histories/virial.py)、[张量维里分析](../../docs/tensor_virial.zh-CN.md) |
| 投影结果 | [速度矩](kinematics.py)、[等光度线](photometry.py)、[谱线轮廓](line_profiles.py)和[光锥](lightcone.py) |

粒子测量和依赖上游结果的计算器见[扩展](../extensions/README.zh-CN.md)。读写测量字段见[数据产品](../products/README.zh-CN.md)。

## 解读采样覆盖

带掩码的星表行沿用底层列的单位。源快照的换算上下文仍可用时，应将输出边界与距离转成物理单位。若以前分层抽样时使用了带掩码和单位的分箱边界，请用原始列和随机种子重新抽样，再计算下游加权结果。旧实现可能按错误单位的边界数值划分样本。

帧缺失会中断轨迹。某个粒子在有效帧中缺失，可能只是它已离开选择范围。若以前脱离数据库使用的轨迹包含整数或带掩码的存在标记、非有限的实测位置，或同一帧同时标记为缺失和粒子存在，请从原始样本重新计算事件并保留原始回执。存储的配方和结果格式保持不变。

孔径穿越的半径和时间默认使用 kpc 和 Gyr。带单位的量在比较前换算，边界点计入外侧。计算回收时长可用相对时钟，首次落入则使用非负的宇宙年龄。
