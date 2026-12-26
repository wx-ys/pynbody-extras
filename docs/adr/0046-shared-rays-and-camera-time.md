# ADR-046 · Shared ray traversal and camera time

Original proposal / 原提案 · [FEAT-0057](../work/FEAT-0057/en.md) · Implementation merged / 实现已合并 · [PR #99](https://github.com/wx-ys/pynbody-extras/pull/99)

## Decision

Keep the existing View settings, Observation result and signed Post. When several quantities are requested, the plot layer traces one bounded batch at a time. All scalar reductions and the optional linear render consume the same ordered cell segments. Keep the existing per-geometry field and weight rules. The optional C++ reducer fuses constant-field moments across maps. Affine reconstruction retains the existing exact piecewise moment operations and the render's midpoint sampling. Opaque gas never truncates the scientific path. Keep the independent operations as reference implementations.

Pair already defined camera poses with explicit physical sample times. Resolve time to a snapshot or a pair of bracketing snapshots without opening volumes. Render both sides at the requested pose and transfer before any display blend. Retain source indices and fractions in EvolutionFrame. Reuse the existing frame codec and Database summary. A schedule contains runtime sources and loaders and stays outside portable calculator settings. Keep physical measurements on actual volumes.

## 中文摘要

保留 View、Observation 与 Post 签名。上层传入观测请求，绘图层按批生成一次有序穿胞结果，C++ 融合常量场归约。梯度场沿用分段积分，显示保持原有中点采样。科学投影不受消光截断。相机位姿与物理采样时间显式配对，相邻快照在同一位姿和传递函数下分别渲染，只混合显示结果。EvolutionFrame 沿用现有存储，带加载器的运行时调度不写入配方。
