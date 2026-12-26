# ADR-040 · Ordered kernels, Voronoi generators and camera paths

Original proposal / 原提案 · [FEAT-0051](../work/FEAT-0051/en.md) · Implementation merged / 实现已合并 · [PR #93](https://github.com/wx-ys/pynbody-extras/pull/93)

Extends [ADR-039](0039-cartesian-volume-rendering.md).

## Decision

Keep camera geometry, units, masks and the transfer function in Python. Add
optional numeric bindings for Cartesian cell crossings and ordered composition.
Preserve the Python paths for absent or older extensions. Follow the existing
[array ownership contract](0038-native-array-ownership.md).

A nearest-site Voronoi cell is convex. On a finite segment, squared distances
have a common quadratic term. Given the winners at both ends, inspect their
bisector. If another generator is closer there, split and continue. Otherwise
the two winning cells cover the segment. Treat periodic images as separate
generators and keep ray positions unwrapped. Supply all sites, since discarding
a generator outside the view can change a cell inside it. A finite ray bounds
the open tessellation. Explicit box lengths enable periodicity.

Keep the spatial index separate from the emission model. Both representations
feed ordered samples to the same transfer function. The index is an in-memory
object, independent of snapshots and the portable calculator value format.
Generate views lazily from individual cameras. External encoders belong to
examples so the package can stream frames without opening windows or files.

## Limits

First-order fields describe the Euclidean tessellation implied by the input.
Saved mesh faces, gradients and boundary conditions are not inferred. The
movie shows one snapshot from different viewpoints. Doppler coloring must
track each new sightline. The example uses scalar fields valid in every view.

## 中文摘要

复用现有相机、单位、掩码和传递函数。C++ 可选加速笛卡尔穿格及有序合成。Voronoi
追踪直接使用生成点，通过端点所属单元和中垂面上的最近点细分射线，显式区分周期映像。
几何索引只在内存中使用。相机轨迹逐帧输出，示例负责视频编码。仅展示同一快照的视角变化。
