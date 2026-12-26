# ADR-058 · Stable slab indexing and fused reductions for centre-sampled SPH

[简体中文](0058-centre-sampled-sph.zh-CN.md) · [SPIKE-0008](../work/SPIKE-0008/en.md) · [Issue #127](https://github.com/wx-ys/pynbody-extras/issues/127)

**Approved by the maintainer on 2026-12-23.** Implement and verify P4 and P5 in stages.
The reference is the existing 2-D `sampling="center"` calculation on a fixed grid.
Keep 3-D grids, explicit
`sampling="pynbody"` and upstream image pipelines on their existing paths.

[PR #131](https://github.com/wx-ys/pynbody-extras/pull/131) implemented P4 and the additive part of P5.
Normalized statistics retain ordered pairs. The prototype numbers below predate implementation.
See the [benchmarks](../../benchmarks/README.md) for measurements of the merged paths.

## Problem and evidence

[SphRender](../../pynbodyext/calculate/bins/sph_render.py) shares geometry
across fields in one slab. The [native builder](../../cpp/image/scatter.cpp)
scans every periodic image of a particle on each slab, allocates ranges and
offsets, then writes a cell index and two doubles per candidate pair. Python
filters and reduces these arrays. There are two distinct costs.

At `7b327a9` one local 1000 × 1000 gas projection used 1,000 slabs and
12,010,469 particle images after periodic expansion. The current loop
examines 12,010,469,000 image–slab combinations. Only 64,294,939 intersect
along the first axis. The slab planner estimated 1.394 billion candidate
particle–cell pairs, each requiring 24 bytes of output before filtering.
This is cumulative traffic across slabs. Peak memory depends on the
largest slab and concurrent scratch space.

| Local prototype | Observed result | Limit |
|---|---|---|
| Precompute clipped row intervals, then filter the complete particle set on rows 0, 127, 250, 500, 750 and 999 | Median pair construction fell from 317 ms to 35 ms including filtering and gathering. The one-time interval setup took 283 ms. Cell indices, particle IDs and weights agreed exactly. | Six individual rows, including the busiest. The prototype still scanned interval arrays. |
| Three complete maps using 186,465 sampled gas particles and their original smoothing lengths | Median of three runs fell from 2.264 s to 2.130 s across 32 slabs. All pixels and NaN masks agreed. | The reductions alone took about 1.31 s. Full-population end-to-end performance and P5 remain unmeasured. |

## P4 · Select intersecting particle images in stable order

1. Keep [geometry](../../pynbodyext/calculate/bins/_sph/geometry.py), units,
   smoothing floor, axis permutation, periodic shifts and slab boundaries
   unchanged. Identify each shifted image by its ordinal in the current
   expanded sequence. Retain its original particle ID separately. Two
   periodic copies of one source may both contribute.
2. Compute each image's first-axis interval with the existing range arithmetic.
   For coordinate `x`, origin `x0`, cell width `dx` and support `r = 2h`,
   use `floor((x-r-x0)/dx)` and `ceil((x+r-x0)/dx)`. Clip both bounds to
   `[0, rows]` **before** integer conversion. Ignore empty intervals.
   A slab `[lo, hi)` admits an interval `[first, stop)` exactly when
   `first < hi and stop > lo`. Keep the transverse tests and kernel lookup
   in the existing builder with the full grid origin and strides.
3. Map each interval to its first and last occupied slab. Bucket entry
   and exit events by slab, removing expired images before adding new
   ones. Enumerate active image ordinals in ascending order via a bitset.
   Keep the existing within-image cell order. A contiguous selection can
   borrow a slice. Other selections need checked indices or a private gather.
4. Bound persistent scratch for one batch by the number of images plus
   slabs, with two events per image. Release it at the end of the batch.
   Check products, offsets, index widths and peak workspace before allocation.
   Keep the current scan for small or dense batches, unsafe bounds or
   unavailable bindings. Calibrate dispatch from measured time and peak
   memory, including event construction and bitset scans.

## P5 · Accumulate selected fields in the native loop

Start with batches of built-in count and sum queries, including density
numerators. Assign each output cell to one worker. Compute the shared kernel
weight once per contribution and update independent double accumulators.
Keep per-cell addition order, operand order and rounding. Preserve signed
sums, zero totals on empty support and the existing Python density conversion.
Do not split an individual cell across workers or combine unordered partial sums.

Gate normalized statistics separately. The [moment reducer](../../pynbodyext/calculate/bins/builtins/reductions.py)
uses per-cell weight maxima, power-of-two value scaling, a reference sample
and centred residuals. Reproduce its ordered passes before enabling a mean,
RMS or dispersion. A raw second moment minus the squared mean can lose
small dispersions. Apply each field's finite mask before scaling. Reject
negative normalized weights, exclude zero weights and return NaN for
undefined normalized values. Share a denominator only for identical
effective samples and weights.

Keep the [general pair path](../../pynbodyext/calculate/bins/_sph/scatter.py)
for percentiles, extensions, extreme weights, unsupported statistics and
mixed batches until each case has its own equivalence evidence. Keep scratch
proportional to the number of fields and cells in active slabs. Limit
concurrency by the combined scratch requirement. Retain owners of borrowed
buffers through worker completion under [ADR-038](0038-native-array-ownership.md).

## Verification and rollback

- Compare P4 against the original builder in order, including cell numbers,
  source IDs, values and weights. Exercise [wide support and overflow](../../tests/test_scatter_support.py),
  [strided views](../../tests/test_scatter_views.py), periodic seams, exact
  edges, narrow kernels, empty slabs, non-square grids and permuted axes.
- Compare P5 against the unfused calculation on the same build. Require
  identical finite values and masks, units, edges, field names, query order
  and saved identities across repeated serial and threaded runs. Include
  [independent masks](../../tests/test_sph_multifield.py), [extreme weights](../../tests/test_sph_joint_statistics.py)
  and [dispersion](../../tests/test_sph_dispersion.py). Retain the NumPy fallback
  and [weighted query contract](0054-weighted-query-contract.md).
- Time preparation, pair construction, reduction, total wall time and peak
  memory separately for small, dense, sparse and wide-kernel inputs. Include
  [the synthetic comparison](../../benchmarks/compare/sph_fields.py) and a
  full local snapshot. Report setup costs and repetitions. Withhold either
  phase if equivalence fails or its target workload shows no end-to-end gain.
  P5 can revert to ordered P4 pairs. P4 can revert to the full scan. Neither
  changes the scientific recipe or persistent cache identity.

## Implementation decisions

1. Use event buckets and an ordered bitset for P4. Retain the original scan for comparisons and fallback.
2. Bound index workspace per batch. Select dispatch thresholds from measurements including construction and peak memory. Bypass the index above its limit.
3. Start P5 with built-in counts, sums and density numerators. Require separate equivalence evidence and review for normalized statistics.
