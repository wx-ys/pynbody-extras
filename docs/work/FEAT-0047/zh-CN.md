# FEAT-0047 · 加速守恒沉积、粒子分组与星系统计

[English](en.md) · [ADR-036](../../adr/0036-deposition-and-catalogue-reductions.md) · [验证记录](handoff.md)

## 目标

降低粒子与星系统计的计算开销，保留离散守恒、筛选边界、物理单位与配方标识。

## 验收标准

- [x] 用原有网格中心树对照二维投影和三维 SPH 沉积，覆盖非均匀网格、
  周期边界、权重、有符号分量、漏采与核边界。
- [x] 保持 FoF 标签、数量、父子关系、叶节点和排序后的束缚能输入一致，
  验证重合粒子和等于连接长度的边界情形。
- [x] 用原 NumPy 合并算法对照标量及矢量的分块统计，覆盖零权重、大偏置、
  带步幅输入、单位转换和对齐与未对齐块的切换。
- [x] 保持重合但身份不同的星系、相同身份排除、有序与无序配对、
  加权和以及逐一删除子区域后的所有估计值。
- [x] 验证有无原生测量扩展时的行为。在相同输入上测量完整的公开调用，
  记录内存开销的变化。

## 复现

在项目环境中构建可选扩展，准备 Gadget 测试快照。从仓库根目录运行，
基线目录使用尚未创建的路径。

```sh
git worktree add --detach .cache/groups-baseline 127a3ad
python -X utf8 benchmarks/compare/deposition_and_groups.py --source .cache/groups-baseline --save .cache/groups-before.npz
python -X utf8 benchmarks/compare/deposition_and_groups.py --compare .cache/groups-before.npz --save .cache/groups-after.npz
```

脚本核对所有记录的物理量和单位，原生计时包含建树和分箱过程。
重复次数、分配峰值的统计范围、数值对照及验证结果见[交接记录](handoff.md)。

## 结果

原生沉积、分组与目录归约已和参考计算核对。

[PR #87](https://github.com/wx-ys/pynbody-extras/pull/87) 于 2026-12-21 合并（`90be41e`）。[验证记录](handoff.md)
