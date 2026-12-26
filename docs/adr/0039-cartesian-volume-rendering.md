# ADR-039 · Shared Cartesian cameras and ordered volume rendering

Original proposal / 原提案 · [FEAT-0050](../work/FEAT-0050/en.md) · Implementation merged / 实现已合并 · [PR #92](https://github.com/wx-ys/pynbody-extras/pull/92)

## Decision

Keep the typed field and its detached, portable measurement in calculate/bins.
A volume carries physical Cartesian geometry and scalar columns in bin order.
Selecting a column does not convert a cell total to a density. Bind the existing
Post machinery to obtain the same volume from a recipe. Accept both forms of
projected geometry at the existing ProjectionImage boundary.

Share the numerical camera and Cartesian ray routines in util, below both plot
and calculate. The existing properties keep their public names, native projection
path and signatures. An orthographic pixel uses the existing finite segment.
A perspective pixel uses the light-cone tangent plane and radial distances.
The observer looks from the start of each ray towards its end.

Keep illustrative emission and absorption in plot.volume. Accumulate in order
from the observer using foreground transmittance and the constant-cell solution.
Reuse ordered chords. A batch gathers multiple scalar fields from the same cells.
Keep RGB channels separate from ImageData. Physical ray_transfer and scientific
integrals stay independent of the transfer function, exposure and presentation.

## Consequences

The renderer can run on detached values without a snapshot, ORM, GUI or extra
dependency. Orthographic projection keeps the existing Python fallback and
optional native kernel. Ordered rendering needs the per-segment samples the
native statistics kernel discards. Use bounded batches and check direction,
empty rays, masks, periodicity and convergence against single-ray solutions.
Reconstructing AREPO mesh connectivity is outside this decision.

## 中文摘要

沿用带类型分箱和 Post，在计算层提供可离线使用的三维场。相机和穿格数值逻辑下沉至
util，供物理投影与绘图复用。观测者在射线起点，按从近到远的顺序累积，使用前景透射率
和胞内常系数解。展示用颜色和吸收不参与科学积分。RGB 帧与二维标量图保持独立。
本次不重建 AREPO 网格连接。
