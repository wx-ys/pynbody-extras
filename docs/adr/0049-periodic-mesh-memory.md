# ADR-049 · Compact periodic geometry and exact natural neighbors

Original proposal / 原提案 · [FEAT-0060](../work/FEAT-0060/en.md) · Implementation merged / 实现已合并 · [PR #102](https://github.com/wx-ys/pynbody-extras/pull/102)

Extends [ADR-048](0048-conservative-mesh-interpolation.md).

Keep SciPy as the tessellator. Bound its input by subdividing large periodic data and completing the vertex stars with periodic neighbors. Encode a translated tetrahedron by its four generator indices and relative image offsets. Check the contributions from all four central corners before accepting the keys. Compute the integral once per canonical tetrahedron. Only the lookup tree needs references to translated cells.

The optional C++ locator owns positions and packed corner codes. Reconstruct the corners for a query in a candidate leaf. This exchanges some query arithmetic for lower retained memory. Never store lower precision coordinates for geometry. Keep the NumPy implementation available when bindings are absent. The numerical implementations share the same units and conservation semantics.

Compute Sibson weights by clipped overlap. For small neighborhoods, clip the inserted cell by the old bisectors and reuse temporary storage. For a high face count, intersect each contributing original cell with the query bisector and the query image's half-period walls. Sum image contributions by source ID and check the partition against the inserted volume. This also works off axis and for nearly collinear data, without perturbing the sites.

When exactly one coordinate varies, each old Voronoi cell is a slab between adjacent bisectors. Clip each slab in three dimensions against the query's self-image walls and bisector. Their disjoint contributions give the volume of the inserted cell. In a periodic box, consecutive generators and their transverse copies also define rectangular prisms with an empty circumsphere. Split each prism along the six monotone corner paths. The diagonals then agree on opposite faces, and each endpoint receives half of that prism's volume. This construction requires transverse periods. Finite collinear inputs still have no three-dimensional DTFE hull.

Keep these choices internal to the sampler. Calculator signatures, scientific fields, per-site mass normalization, storage and projection rules stay unchanged.

## 中文摘要

周期 DTFE 按块构网并补全顶点邻域，使用生成元编号与相对周期偏移编码四面体。验证四个角点的贡献，只对每个四面体积分一次。可选 C++ 定位树按需重建角点，以查询时的计算换取常驻内存下降。自然邻居以三维体积重叠计算。面少时裁切新单元并复用临时空间，面多时用查询平分面与半周期边界裁切各原单元。合并同一源的镜像贡献并核对总体积。

只有一个坐标变化时，沿轴排列的生成元对应平行条带。通过三维裁切直接计算新单元与各条带的交叠体积。周期 DTFE 将相邻两点和横向镜像组成的长方体按六条单调路径剖分，两端各得一半体积。有限共线点仍无法构成三维 DTFE 凸包。沿用现有单位、质量守恒、投影和存储约定。
