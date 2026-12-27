# ADR-037 · Bin membership and scheduling direct gravity at target points

Original proposal / 原提案 · FEAT-0048 · Implementation merged / 实现已合并 · [PR #88](https://github.com/wx-ys/pynbody-extras/pull/88)

## Decision

### Ordinary particle bins

Keep binning in NumPy. For floating coordinates and contiguous floating
bounds of a common edge dtype, test the two outer bounds and search the
interior upper edges with `side="right"`. Compare against slices to preserve
the precision of the edges. Keep the full interval tests for gaps, integer
coordinates and other edge types. Unit resolution stays upstream.

Reuse the one-dimensional bin numbers or flatten the original axis indices
in C order. Clipping supplies temporary in-range indices for excluded rows.
Restore their -1 sentinel before gathering valid rows. When all particles
are included, use the stable sort permutation directly. This preserves the
input order within each bin and the four arrays consumed by existing
measurements. The tradeoff is flattening even the rejected rows when only
a few particles are in range. The empty selection still returns early.

### Direct gravity at independent points

Keep the existing C++ source loop, softening, accumulators and result layout.
Distribute whole targets across OpenMP workers. The previous cutoff of 512
targets kept even millions of interactions serial in typical midplane
rotation curves, which evaluate four targets per radius.

Keep queries below 32 targets serial and retain the previous OpenMP limit
from 512 targets up. Between these sizes request parallelism from 2²⁰
source-target pairs, using at most four workers and respecting any lower
OpenMP limit. Compare the source count to a rounded-up threshold to avoid
overflow. The cutoffs are scheduling heuristics. A larger team slowed
mixed sequences of medium and small queries on the test machine.
The cap may leave throughput unused on larger systems.
Single-threaded builds run the same loop. Self-gravity and tree evaluation
are unchanged.

## Alternatives and costs

A second native bin implementation would duplicate interval and dtype rules.
The existing compiled NumPy operations suffice once redundant indexing is
removed. SPH weighted percentiles would require grouping scattered samples
before using the ordinary percentile kernel. On the Gadget test the grouping
and reduction together were slower and one pixel exceeded the comparison
tolerance. Keep the existing bucketed estimator.

Building a gravity tree can dominate short queries. Reusing one across
mutable snapshots requires a reliable invalidation contract. Defer this
until a workload justifies the additional state. OpenMP overhead and CPU
contention can affect nearby calls. See the [measurements](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0048/handoff.md)
for threaded controls and limits.
