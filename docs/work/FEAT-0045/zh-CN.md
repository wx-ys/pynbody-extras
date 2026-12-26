# FEAT-0045: 加速分箱分位数、速度结构函数与椭球壳拟合

[English](en.md) · [ADR-034](../../adr/0034-particle-measurement-kernels.md) · [验证记录](handoff.md)

## 目标

降低粒子分析的计算时间和内存读写量，保留物理单位、配方身份、选择边界和现有估计量。

## 验收标准

- [x] 一次原生调用处理按箱排列的普通中位数和分位数。覆盖小数百分位、带符号零、
  重复值、空箱、跨量级权重、字段变换、单位和自定义统计。
- [x] 通过 pynbody 的 C++ 树分块处理无序速度对。在周期和孤立样本中与直接枚举的
  计数和三个速度矩核对。保留快照的 SPH 状态、最小镜像的平局规则及半开区间。
- [x] 两种椭球壳定义均按输入顺序选取成员。保留加权薄 SVD、迭代次数、收敛标志和
  不可分辨的方向。在边界可能受舍入影响时，按原 NumPy 算法复核。
- [x] 借用兼容粒子列且不改写原数组。本地内核缺失或数值范围不安全时可用原始路径。
- [x] 在同一环境对比两个版本，在[交接记录](handoff.md)中报告数值一致性、耗时与局限。

## 复现

激活项目环境并编译当前版本的可选扩展后，在仓库根目录运行以下命令。
为基线选取尚未使用的路径。该基线在这些测试中无需本地扩展。

```sh
git worktree add --detach .cache/particle-baseline 0fd87a8
python -X utf8 benchmarks/compare/particle_kernels.py --source .cache/particle-baseline --save .cache/before.npz
python -X utf8 benchmarks/compare/particle_kernels.py --compare .cache/before.npz --save .cache/after.npz
```

两次运行使用同一份 Gadget 测试快照，检查程序启动时显示的两个绑定名称。计时排除读取快照，
每次使用新网格避开缓存命中，并在输出加速比前核对结果。本次保留 SPH 分位数、FoF 分组、
引力求解器和各物理量的原有定义。

## 结果

原生路径覆盖分位数、速度配对与壳层拟合，验证包含 Python 回退路径。

[PR #85](https://github.com/wx-ys/pynbody-extras/pull/85) 于 2026-12-20 合并（`1f677a5`）。[验证记录](handoff.md)
