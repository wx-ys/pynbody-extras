# FEAT-0052 · 原生 Voronoi 穿胞、梯度重建与多时刻星气联合渲染

[English](en.md) · [架构决定](../../adr/0041-evolving-volume-scenes.md) · [验证](handoff.md)

## 目标

在[既有渲染框架](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0051/zh-CN.md)上加入原生穿胞、线性场、多快照和受前景气体吸收的星光。

## 验收标准

- [x] 提供有限和周期 Voronoi 射线的原生追踪与 Python 回退。验证等距、薄单元、数组所有权和独立路径。
- [x] 支持带物理单位的外部梯度与拟合梯度、可选限幅、标量投影和有序弦段内采样。
- [x] 用同一台相机按时间逐个渲染真实快照。单独标记可选的线性帧混合，限制常驻场景数量。
- [x] 将恒星投影到相机，仅用各恒星前方的气体衰减星光。保留原有纯气体路径、覆盖率和透射率。
- [x] 以真实气体和恒星数据验证并展示时间序列，完成针对性、原生、仓库和完整测试。

## 范围

不涉及恒星形成模型、标定恒星光谱、散射或模拟状态插值。默认行为保持既有测量不变。

## 结果

[PR #94](https://github.com/wx-ys/pynbody-extras/pull/94) 于 2026-12-22 合并（`d6b6cfd`）。[验证记录](handoff.md)

[指南](../../evolving_volumes.zh-CN.md)和[示例](../../../examples/evolve_volume.py)涵盖单个 AGORA 快照
和孤立盘模拟的时间序列。[验证记录](handoff.md)列出耗时、数值一致性、梯度限幅的影响，
并说明如何区分原始快照帧与混合过渡帧。
