# FEAT-0046 · 加速网格斜投影与速度通道积分

[English](en.md) · [ADR-035](../../adr/0035-projection-kernels.md) · [验证记录](handoff.md)

## 目标

减少有限射线穿越直角网格以及 PPV 通道积分的耗时与临时分配。保留公开的
计算配置和单位。有序逐段记录和自适应网格仍使用原来的追踪实现。

## 验收标准

- [x] 用逐条射线核对全部九张图，覆盖非均匀网格、周期平铺、轴重排、缺失值、
  并列峰值和可选权重。
- [x] 对照逐段记录，验证普通网格光锥的共动和物理路径，覆盖缺失快照、
  无有效覆盖的壳层和单位换算。
- [x] 保持零线宽通道边界、混合线宽、有限速度窗口、高斯双侧尾翼和每个像素的累加顺序。
- [x] 直接读取兼容的带步幅数组，避免复制整个网格和立方体，限制临时空间，
  并验证缺少原生绑定时的回退路径。
- [x] 用相同输入对比第一阶段完成时与本次优化后的完整公开调用。

## 复现

先构建可选扩展，使用项目环境和 Gadget 测试快照。在仓库根目录执行以下命令，
基线工作树使用尚未创建的目录。

```sh
git worktree add --detach .cache/projection-baseline 1f677a5
python -X utf8 benchmarks/compare/projections.py --source .cache/projection-baseline --save .cache/projection-before.npz
python -X utf8 benchmarks/compare/projections.py --compare .cache/projection-before.npz --save .cache/projection-after.npz
```

检查启动时打印的绑定名称。脚本在预热后计时，核对数值图、NaN 位置、
单位及立方体逐元素结果，另用一次调用测量 Python 分配追踪器可见的峰值。
运行环境、结果、限制和验证命令见[交接记录](handoff.md)。

## 结果

投影和速度通道内核为数值敏感的输入保留回退路径。

[PR #86](https://github.com/wx-ys/pynbody-extras/pull/86) 于 2026-12-20 合并（`127a3ad`）。[验证记录](handoff.md)
