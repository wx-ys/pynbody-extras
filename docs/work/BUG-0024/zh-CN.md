# BUG-0024 · 修复跨编译器的 Sibson 体积分割并允许引力计算的舍入误差

[English](en.md) · [问题 #133](https://github.com/wx-ys/pynbody-extras/issues/133)

## 背景与复现

提交 `36f0446` 的[第 32 次运行](https://github.com/wx-ys/pynbody-extras/actions/runs/51525766466)
中，Ubuntu 和 macOS 各有八项紧凑布局直接引力比较失败，日志中的最大相对差异不超过
3.69e-14。Ubuntu 另有九项原生 Sibson 测试报错
`ValueError: Unresolved Sibson cell overlap`。编译器实验见[交接记录](handoff.md)。

## 目标

允许紧凑布局和稠密布局的引力计算路径之间存在微小的双精度舍入差异。
保留 [ADR-049](../../adr/0049-periodic-mesh-memory.md) 中的几何与体积校验。
保持引力求解器、公开接口和存储方式不变。

## 验收标准

- [x] 按目标点顺序比较紧凑布局与稠密双精度的加速度和势，采用 `rtol=1e-13`、
  `atol=1e-12`。要求结果为有限的 float64 数组且形状正确，保留原有内存归属检查。
- [x] 对周期裁切的回归用例，使用 SciPy 独立重算单元体积作为参照。
  保留归一化前 1e-9 的体积分割相对误差上限。
- [x] 检查有限域与周期域插值、平移查询、108 组几何、网格存储与切片。
  执行仓库检查并手动触发跨平台工作流。

## 结果

108 组几何和 Windows 全量检查通过。[第 33 次运行](https://github.com/wx-ys/pynbody-extras/actions/runs/51543464376)通过了 Ubuntu、macOS、Windows 及 PostgreSQL 检查。

[PR #134](https://github.com/wx-ys/pynbody-extras/pull/134) 于 2026-12-24 合并（`d43a4b8`）。[验证记录](handoff.md)
