# ADR-043 · Ordered volume kernels and image postprocessing

Original proposal / 原提案 · [FEAT-0054](../work/FEAT-0054/en.md) · Implementation merged / 实现已合并 · [PR #96](https://github.com/wx-ys/pynbody-extras/pull/96)

Extends [ADR-039](0039-cartesian-volume-rendering.md) through
[ADR-042](0042-conservative-stellar-rendering.md).

## Decision

Keep all five numerical operations optional in the existing pybind11 module.
Borrow checked arrays synchronously under [ADR-038](0038-native-array-ownership.md).
Compute positions independently along each ray. For rendering, omit the
per-sample direction output. For scalar projections retain directions and
integrate affine products between clipping and weight crossings. Accumulate
optical depth within each occupied detector pixel up to the depth of each
star. Resolve transfer parameters and physical scales in Python and evaluate
gas emission, opacity and valid path lengths together on large batches.
Older builds can fall back independently for each operation.

ArepoVTK's cell sampling in `src/arepo.cpp` and the AREPO public solver's
`src/mesh/voronoi/voronoi_gradients_lsf.c` illustrate substeps and slope
limiting. Keep this project's existing reconstruction, periodic image
convention, transfer function and missing-data rules. No solver linkage or
mesh connectivity is required. These operations do not change recipe identity.

Keep image processing under the existing ImageData view registry. Connect
the calculator's post view when both packages are loaded, in either order,
with a private notification in util. Importing calculate alone must leave
plot unloaded. Importing plot alone must leave calculate unloaded. Previously
created images see the same registered view as restored or binned images.
RGB display frames remain separate from scalar images.

Explicit Cartesian edges, lows and highs are assigned in the units of the
position field. Reject mismatched units before conversion to numeric arrays,
including on detached paths. Keep automatic conversion for scalar range limits.
Old archives cannot reveal discarded boundary units. Recompute affected bins
from particles after correcting the inputs. Check masks before freezing
camera parameters as plain recipe values. Resolve non-string widths through
the same kpc conversion as Camera, including scalar pynbody units.

## 中文摘要

可选 C++ 内核分别处理逐射线中点、梯度采样、分段积分、气体传递系数和到恒星深度的前景消光。
沿用原有数值模型、配方与回退路径。计算层和绘图层都加载后，通过轻量通知注册
同一图像后处理视图。分箱前检查显式笛卡尔边界的单位，冻结投影参数前检查掩码。
历史归档无法恢复已丢失的边界单位，受影响的测量需要更正输入后重算。
