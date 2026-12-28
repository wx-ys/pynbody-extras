# ADR-038 · Ownership of arrays at the pybind11 boundary

Original proposal / 原提案 · FEAT-0049 · Implementation merged / 实现已合并 · [PR #89](https://github.com/wx-ys/pynbody-extras/pull/89)

Extends [ADR-034](0034-particle-measurement-kernels.md) through
[ADR-037](0037-bin-assignment-and-direct-gravity.md).

## Decision

Keep the C++17 and pybind11 extension. Python owns selection, units and
measurement definitions. Borrow numerical buffers for synchronous work
when their precision, shape, byte order and layout permit it. Retain their
owners until all workers have returned. The caller must keep input storage
stable and must not mutate it during the call. Releasing the GIL does not
protect NumPy data from other writers.

A fresh NumPy output or a disjoint slice of a calculation's own output is
the destination wherever its size is known. Keep the existing fallback for
an unavailable measurement binding or an unsafe numerical case. The
implementation introduces no new recipe setting, persisted field or package.

## Boundary audit

| Operation | Borrowed or written directly | Storage retained deliberately |
| --- | --- | --- |
| Direct gravity, self and external targets | Read aligned native float32/64 xyz, masses and softenings with signed strides. A scalar snapshot softening has stride zero. Missing masses read as one. Write potentials or interleaved accelerations into a fresh double array. | Convert incompatible dtypes and repair alignment. The small symmetric solver keeps accumulators. Packed single-precision Newtonian queries reuse each promoted source for two targets, preserving each sum's order. |
| Reusable Gravity and Octree | Borrow targets. Write all four traversal results directly. A snapshot call avoids the intermediate Python source copies. Convert units in place on fresh results only. | A reusable solver owns its inputs. A cached tree owns source data, permutations and payloads independently. Changing caller-owned softening lengths after construction used to change only direct results. Construct a new solver to change the sources. |
| SPH pair scatter | Strided float32/64 coordinates, kernel samples, values and weights. Slice ordered consecutive rows and broadcast constant weights. Reuse each column across slabs. | The shared geometry for upstream rendering stays double precision. Gaps and periodic shifts require private selected coordinates. Ranges, offsets and the emitted particle-cell pairs are new data. |
| Ordinary built-in percentiles | Follow existing CSR row indices into compatible particle columns. Wrap the new result without a second copy. | Partition and stable sorting use per-bin scratch. Transformations, custom statistics, unsupported layouts and exceptional values keep the established path. Explicit array weights still require a content-based cache key. |
| SPH deposition | Borrow compatible scalar and vector fields, smoothing lengths, weights and position components. Promote operands before arithmetic. | Allocate sums and normalizations. Unresolved particles need an index list and double precision CIC replay. |
| PPV | Read velocity and weight columns in either precision and deposit into the final cube. | Systemic shifts and thermal widths require computation. Broad lines reuse the bounded CDF buffer. |
| Cartesian rays | Write all nine maps in disjoint batch slices after checking shape, alignment, writeability and overlap. | Keep chord scratch, rare replay indices and the ordered fallback. Older extensions may return separate batches. |
| Chunk moments | Borrow columns, update per-calculation accumulators. Share the same checked column reader with deposition and PPV. | Row membership, origins and moment scratch are local to the reduction. |
| Particle clumps | Existing borrowed double coordinates, order and mask. NumPy owns membership and offsets. | Double precision distance comparisons, the tree permutation, bounds and visitation state are needed. |
| Ellipsoid shells | Existing borrowed double coordinates and frame. Return an ascending slice of the NumPy index array. | The fit retains its double precision workspace, selected rows for the weighted SVD and ambiguous-edge replay. |

## Safety and compatibility

The raw coordinate view reads three elements into a value. It never aliases
a NumPy buffer as constructed C++ objects. Negative and broadcast strides
are valid. Scalar source columns must be one-dimensional and match the
position count. A malformed extra dimension previously slipped through the
private binding. Cached tree updates take an exclusive lock. Traversals
share a read lock and release it before reacquiring the GIL.

A single blanket no-copy policy would expose stale tree data, mutate snapshots
during unit conversion or change rounding at cell boundaries. Keep those
copies that isolate a persistent object or are required by the estimator.
For reproduction and measured tradeoffs see the [handoff](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0049/handoff.md).

## 中文摘要

保留 pybind11。单次计算在调用期间借用输入，并将结果直接写进 NumPy 数组。
调用结束前，调用方不能并发写入或重新分配底层存储。长期持有的求解器和八叉树
各自拥有源数据。可复用求解器现在也会复制传入的软化数组，避免直接求和与已缓存
的树看到不同的数据。需要更换源粒子或软化长度时请重建求解器。
保留物理单位换算、非连续选择、周期平移、排序和数值回退所需的存储。
