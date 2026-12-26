# ADR-050 · Shared mesh geometry, field batches and disk grids

Original proposal / 原提案 · [FEAT-0061](../work/FEAT-0061/en.md) · Implementation merged / 实现已合并 · [PR #103](https://github.com/wx-ys/pynbody-extras/pull/103)

Extends [ADR-048](0048-conservative-mesh-interpolation.md) and [ADR-049](0049-periodic-mesh-memory.md).

## Decision

For dense periodic zooms, translate and isotropically scale refined blocks before tessellation. An open star can often be closed using the real sites nearest the corners of a surrounding cube. Add distant periodic anchors only if the local star cannot be closed. Subdivide difficult large blocks before falling back to the global halo bound. Retain physical sphere checks, four-corner matching and the integrated volume test. Optional parallel workers process independent blocks and return them in the original order. One worker is the default to bound simultaneous allocations.

A measured Voronoi volume owns its spatial index and can retain its DTFE mesh. A prepared mesh binds named snapshots of columns in the original generator order. Reuse ends with the owning object. No global cache, snapshot identity heuristic or geometry serialization is involved. Each new geometry requires a new volume. Use one sparse stencil per query batch for all scalar values and mass-derived densities. Share the site volume calculation while keeping units and missing values local to each column.

Keep the one-column Post unchanged. A separate registered multi-column Post freezes input and output names, domain, grid and conservation policy. Both return the normal VolumeData through VolumePlan. Explicit file output accepts measured inputs. Never create files during signature construction or store mutable runtime indexes in the Database.

For a conservative target, accumulate one global volume-weighted support per generator across **all** blocks. Use a separate amplitude per mass column. Assign an unresolved source to its containing voxel once. Scalar fields retain point-sample semantics even in a mixed grid. Check each integrated mass before publishing the file. A shifted periodic grid must cover exactly one period in every direction. Partial reads inherit the existing finite crop rules.

Use bounded query batches and output blocks. During the first pass, sparse rows may be written to a temporary binary stream for reuse during the second pass. Recomputing rows saves scratch space. The final file uses the existing Cartesian HDF5 field layout. The source mesh, field columns, grid axes and per-site accumulators still occupy memory. This decision allows an output larger than RAM and makes no claim of out-of-core Delaunay construction.

## 中文摘要

对周期放大模拟的密集区，先对细化块做平移和等比例缩放。局部邻域未闭合时，优先补入外包立方体各角点附近的真实生成元，仍失败才补入远处周期镜像。困难的大块先细分，再回退到全局邻域上界。保留物理空球、四角匹配和总体积检查。允许多线程并行构造独立分块并按原序归并，默认单线程以限制同时分配的内存。

实测 Voronoi 体持有空间索引，可保留 DTFE 剖分。各列按生成元顺序独立快照，每批查询共用一套稀疏权重。索引随对象释放，不进入签名与数据库。保留单列 Post，多列用独立注册的配方，统一返回 VolumeData。显式写文件只接收已测量输入。

守恒网格先在全域逐源累积支撑，再逐列计算质量密度。无支撑源点只落入所属体素一次，标量列仍取中心点值。完整周期、平移和裁切规则保持不变。两遍之间可以用临时文件复用权重或重算。最终产物沿用已有 HDF5 网格格式。输出可以超过内存，源网格、物理列、坐标轴和逐源累积量仍驻留内存。
