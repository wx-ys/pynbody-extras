# ADR-034 · Native particle measurements

Original proposal / 原提案 · [FEAT-0045](../work/FEAT-0045/en.md) · Implementation merged / 实现已合并 · [PR #85](https://github.com/wx-ys/pynbody-extras/pull/85)

## Decision

Keep particle selection, physical units, transforms, query caches and recipe
identity in Python. Restrict native work to numerical operations on the selected
arrays. Keep the [ADR-033](0033-bin-measurements-and-posts.md) extension contract.
An implementation choice must not change an existing measurement's definition.

- Built-in ordinary percentiles and medians use the CSR offsets of the existing
  grid. Partition unweighted values and use stable value ordering and independent
  cumulative weights per bin for weighted interpolation. Keep transformed
  field preparation and output wrapping in the query pipeline. Custom statistics
  retain their own dispatch and SPH retains its kernel weights.
- For velocity structure functions, use pynbody's public `KDTree.pair_blocks`
  on a private tree. A constant smoothing length selects candidates and does
  not affect the snapshot's SPH state. Consume each borrowed block before
  requesting the next one. The original minimum-image convention and half-open
  separation bins determine the accepted pairs. A single walk keeps the memory
  bound and reduction order independent of the host's thread count.
- Fuse coordinate rotation, scaling and shell selection. Return ascending indices
  so the original weighted thin SVD receives the same ordered particle rows.
  Re-evaluate the complete iteration in NumPy for ambiguous edges, very thin
  ellipsoids and unsafe numeric ranges. Preserve both radius conventions, the
  convergence test, unresolved axes and the iteration limit.

## Ownership and fallback

Extend the existing optional pybind11 module. The kernels borrow aligned arrays
with explicit strides for the duration of a call. They own their temporary
storage and return NumPy-owned output. Validate shapes and CSR bounds, retain
references while the GIL is released, and never modify a snapshot column.
Callers must not mutate inputs concurrently. Only read-only consumers opt in
to shared unscaled double columns.

Missing or older local extensions keep the original NumPy implementations.
For extreme search radii retain the existing SciPy tree. No new dependency,
persisted field, calculator parameter or signature version is introduced.
Changing pair order can affect the last bits of floating-point sums. Compare
counts exactly and use explicit tolerances for the moments.

## 中文摘要

粒子选择、单位、变换、查询缓存和配方身份仍由 Python 管理。普通分位数直接读取已有
分箱偏移，加权累计量逐箱重置。速度结构函数用独立的 pynbody 树分块枚举邻对，
保留原有最小镜像和半开边界。椭球拟合只下沉选壳步骤，保持成员顺序和加权薄 SVD。
原生内核在调用期间借用输入，输出由 NumPy 持有。数值边界不明确或扩展不可用时
回退到原路径。
