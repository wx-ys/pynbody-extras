# FEAT-0053 · 守恒重建 Voronoi 单元平均值并渲染经尘埃消光的恒星族

[English](en.md) · [架构决定](../../adr/0042-conservative-stellar-rendering.md) · [验证](handoff.md)

## 目标

[FEAT-0052](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0052/zh-CN.md) 的密度采样图出现 7.7% 的差异。分别检验单元积分、
探测器采样和视野边界的影响。利用星龄、初始质量和金属丰度合成恒星族亮度，计算光束
通过前景尘埃后的直接星光。

## 验收标准

- [x] 计算有限和周期 Voronoi 单元的体积、质心和包围半径。提供 SciPy 对照，验证不对称单元及真实数据。
- [x] 限幅线性重建保留单元平均值或指定的单元积分。独立于像素总和验证非零梯度及单元积分。
- [x] 用 pynbody 恒星族表计算三个 AB 波段，明确单位、初始质量和越界行为。验证表格内的真实恒星。
- [x] 根据尘埃密度或气体密度和金属丰度，逐波段计算到恒星处的消光，计入部分弦段。保留原有灰色发射与传输调用。
- [x] 完成仓库检查，提供双语指南及可复现的真实模拟数据数值和可视化示例。

## 范围

守恒重建需要指定区域内完整的生成点集合。不模拟散射入射光、尘埃发射或完整光谱。
保留已有生成点拟合和质量加权模式。

## 结果

[PR #95](https://github.com/wx-ys/pynbody-extras/pull/95) 于 2026-12-22 合并（`37b2e3e`）。[验证记录](handoff.md)

[指南](../../conservative_starlight.zh-CN.md)和[示例](../../../examples/render_stellar_dust.py)涵盖质量与光度计算。[验证记录](handoff.md)区分了三维积分与有限探测器采样，并列出恒星族表的适用范围。
