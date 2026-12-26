# FEAT-0035 · 测量热气体、投影信号、物质循环与并合历史

[English](en.md) · [验证记录](handoff.md)

## 验收条件

- [x] 分球壳和温度相测量质量、体积、各相比例、温度、熵代理量、发射量和可选冷却时间。使用显式提供且带物理单位的字段。
- [x] 按物理像素积分给定能段的 X 射线光度与热、运动学 SZ 信号。验证归一化、像素朝向、视线符号和空像素。
- [x] 对稳定 ID 采样并按帧记录覆盖情况。支持固定或变化孔径，识别反复喷出与再吸积，保留未知区间和时长边界。
- [x] 沿 SubLink 的实际连边识别并合，比较事件前后的标量测量，保留单位、区间、缺测和来源信息。不按行序推断并合，不插补缺测值。
- [x] 检验配方回放、离线读取、可用的真实数据和解析示例，运行本地全量测试。

## 范围

复用现有计算器、气体与径向辅助函数、网格几何、ID 匹配、树遍历和 StudyTable 时间轴。保留数据库结构，避免隐式下载发射模型，不增加运行依赖。

## 结果

[PR #75](https://github.com/wx-ys/pynbody-extras/pull/75) 于 2026-12-20 合并（`e267b4d`）。[验证记录](handoff.md)

[使用指南](../../gas_and_histories.zh-CN.md) 组合了 `CGMProfile`、`RadialTransport` 与
`GasProjection`，并演示了 `ParticleSample`、`particle_trajectories`、
`threshold_crossings` 和 `merger_changes`。[验证记录](handoff.md) 说明了受控输入、限制和本地测试结果。
