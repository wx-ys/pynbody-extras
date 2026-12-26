# ADR-041 · Native Voronoi geometry and evolving stellar scenes

Original proposal / 原提案 · [FEAT-0052](../work/FEAT-0052/en.md) · Implementation merged / 实现已合并 · [PR #94](https://github.com/wx-ys/pynbody-extras/pull/94)

Extends [ADR-040](0040-voronoi-and-animation.md).

## Decision

Keep generator indexing below the plot layer. Build an optional C++ index
that owns its site coordinates and IDs. Preserve the Python/SciPy traversal
for old or missing extensions and numerical fallback. The packed output
retains ray offsets, lengths and original generator indices.

Reconstruction is opt-in. A field may use supplied spatial derivatives or
a local affine fit. Keep the constant field available. Integrate scalar
measurements independently of nonlinear emission. In a reconstructed RGB
volume evaluate the transfer function at subsegment midpoints. Make the
number of samples explicit so convergence can be tested.

Project detached stellar positions and linear RGB into detector pixels.
Use the same ray opacities as gas emission, including the partial chord
in front of a source. An unresolved source adds light and does not change
transmittance or coverage. A joint scene exposes the same render call as
gas for camera paths and time sequences. Do not persist a spatial index
or stellar object as part of an existing calculator value.

Stream time-tagged scenes from one run in a common frame. At each snapshot
render again from its own sites and particles. Uniform movie frames may
dissolve adjacent linear images and carry explicit source indices and weight.
Never infer a material correspondence from a moving mesh's row order.

## Limits

Point source weights, visual opacity and color are display choices. Supplying
a flux at the detector is the caller's responsibility. There is no automatic
inverse-square correction, stellar synthesis or mass-conserving interpolation
between snapshots.

## 中文摘要

原生索引独立持有生成点与编号，沿用现有穿胞输出并保留 Python 回退。可选梯度用于
标量积分及 RGB 子段采样。恒星作为点光源按深度接受前景气体衰减，保持气体透射率
与覆盖率。多快照按物理时间逐个渲染，额外的过渡帧记录来源及混合权重。
未假设网格行号跨时刻对应。
