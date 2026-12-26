# ADR-042 · Cell means and direct stellar light

Original proposal / 原提案 · [FEAT-0053](../work/FEAT-0053/en.md) · Implementation merged / 实现已合并 · [PR #95](https://github.com/wx-ys/pynbody-extras/pull/95)

Extends [ADR-041](0041-evolving-volume-scenes.md).

## Decision

Use the ordered ray index for cell geometry. Its optional native kernel and
the independent SciPy fallback return volume, unwrapped volume centroid and
bounding radius in physical coordinates. Require an explicit periodic box
or finite bounds containing the generators. Treat cell averages as values
at volume centroids. Optionally derive them from cell integrals divided by
geometric volumes. Limit the slope once for the whole cell. Pointwise
clipping can change the integral of an asymmetric cell.

Keep the original generator fit opt-in separately. A ray samples a line and
a camera samples pixel centers. A finite crop can cut cells. No global
rescaling of pixels may be used to establish or enforce conservation.

Use the active pynbody simple stellar population table or a caller-supplied
table to compute intrinsic luminosity densities in three AB bands. Require
birth masses, ages and absolute metal fractions. Explicitly handle table
limits. The stellar layer normalizes the three channels with a common scale.

Keep the scalar transfer and coverage contracts. Foreground dust contributes
a three-band extinction coefficient only for stellar sources. Integrate
the same ordered subsegments to the depth of each source. Specify dust
density directly or model it with a dust-to-metals ratio. The caller selects
mass extinction coefficients appropriate to the three bands.

## 中文摘要

有限域或周期域内按体积质心重建，用包围半径约束整条斜率，保持单元平均值或指定积分。
不对相机采样图整体归一化。恒星族合成使用 pynbody 表、初始质量、星龄和金属质量分数。
按恒星深度积分三波段前景尘埃消光，沿用标量气体传输接口。
