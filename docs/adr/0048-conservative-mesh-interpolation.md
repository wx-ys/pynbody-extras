# ADR-048 · Natural-neighbor and Delaunay reconstruction

Original proposal / 原提案 · [FEAT-0059](../work/FEAT-0059/en.md) · Implementation merged / 实现已合并 · [PR #101](https://github.com/wx-ys/pynbody-extras/pull/101)

A measured Voronoi source supplies distinct physical sites, optional periods and scalar fields. Keep geometry, spatial indexes and scratch buffers outside saved payloads. Sample Sibson weights from volumes transferred to an inserted Voronoi cell. Finite cells need an explicit clipping box and periodic cells use the declared orthogonal box. Linear interpolation uses Delaunay tetrahedra, with no finite extrapolation beyond the convex hull.

Interpret a mass field as one nonnegative mass per distinct site. Convert to density using the clipped or periodic Voronoi volume for natural neighbors and one quarter of the incident tetrahedral volumes for DTFE. The linear density integral on a tetrahedron is its volume multiplied by the mean of its four vertex densities. This gives the DTFE integral an exact mass budget. Sibson point samples have no corresponding guarantee.

For conservative Cartesian output distribute each site's mass with the interpolation weights at voxel centers multiplied by voxel volume, normalized independently per site. Deposit an unresolved site in the voxel containing it. Require the complete source domain. This is a conservative discrete remap with discretization error. It is distinct from exact overlap integration and ordinary point sampling. Do not use a global correction, invent mass for missing values, or treat a cropped field as a full periodic box.

Compute geometry and weight reductions in optional C++ with reference fallbacks. Keep adapters in viz and numerical operations in plot.volume. Bind the same remap as a registered Post returning VolumePlan for Calculator sources. Its static settings identify the method, source field, domain, grid and conservation policy. Existing views, tiles, posts, timelines and storage consume ordinary VolumeData without changes to their physical integrators.

## 中文摘要

在显式裁切盒或周期盒中按新单元占用的原单元体积计算 Sibson 自然邻居权重。DTFE 使用 Delaunay 四面体和每个顶点所连四面体总体积的四分之一，把逐点质量换算为顶点密度。有限剖分不向凸包外外推。守恒网格按各源点在所有体素中的加权支撑独立分配质量。没有采样支撑的源点落入所在体素。点值、连续积分和离散守恒重映射各有不同的数值含义。沿用已有 VolumePlan、VolumeData、观测、后处理和存储边界。
