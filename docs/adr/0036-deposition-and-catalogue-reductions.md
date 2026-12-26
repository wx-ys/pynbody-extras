# ADR-036 · Conservative deposition, connected groups and catalogue reductions

Original proposal / 原提案 · [FEAT-0047](../work/FEAT-0047/en.md) · Implementation merged / 实现已合并 · [PR #87](https://github.com/wx-ys/pynbody-extras/pull/87)

## Decision

Use the optional measurement bindings introduced in [ADR-034](0034-particle-measurement-kernels.md).
Leave field selection, unit conversion, axes, recipe identity, binding energies
and presentation in Python. Pass typed arrays and strides across the boundary.
The native numerical loops release the GIL and keep the Python owners alive
until the call finishes. An installation without these bindings retains the
original numerical paths.

### SPH deposition

Pynbody's SPH renderer has a different normalization from conservative field
deposition. Reuse the upstream projected cubic-spline samples for two axes.
For three axes evaluate the cubic spline inside its support of two smoothing
lengths. Search rectilinear cell centres along each axis, splitting intervals
at periodic seams and visiting each cell at most once. A first pass integrates
the sampled kernel times cell measure. A second pass distributes each source
with this normalization. This removes the tree of grid centres and the arrays
of all particle to cell associations. The working set includes one-dimensional
centre lists, the output fields and indices for unresolved kernels.

Apply the existing CIC rule to unresolved particles after all resolved sources.
Keep the reference implementation for unsupported layouts, unsafe scales and
severe cancellation in signed three-dimensional fields. These guards cover
known sensitive cases. The two evaluations of the analytic cubic can still
differ by rounding in the last digits.

### Particle clumps

Use the particle permutation exposed by a private pynbody KDTree's
`serialize()` method. Retain the NumPy array independently of the tree.
Build bounds for the active particles over contiguous ranges of that
permutation and search unseen members only. The same permutation serves every
density level. A full pair list could grow quadratically in a single clump.
Pynbody's `pair_blocks` omits coincident particles, which are connected under
the friends-of-friends definition used here.

Preserve input-order seeds, global IDs, threshold membership and parent links.
Use the original SciPy traversal for ambiguous distances at the inclusive link
boundary or unavailable tree serialization. Members can be visited in a
different order inside a group, so floating-point mass summation can differ
slightly. Binding energy still receives the sorted membership.

### Chunked profiles

Borrow native float32 and float64 rows when units permit. Assign each finite
coordinate to the fixed intervals, accumulate counts and weight and retain the
last maximum-weight row of each occupied bin as the block origin. Reuse those
indices across all scalar and vector fields. Include zero-weight members in
the count and unweighted sum. Accumulate centered second moments in particle
order and keep the existing merge around the heavier block's origin. Round
products separately before addition. A temporary row index per particle and
per-bin scratch are sufficient for a single pass over a stream of chunks.
The mutable accumulators belong to the current calculation.

### Catalogue pairs and spatial jackknife

Use SciPy's compiled periodic tree and the existing BinAxis assignment on
batches of whole primary rows. Target 8,192 candidate pairs per batch, allowing
one oversized row. Keep coincident distinct objects and identity exclusions.
For unit weights each pair is missing from exactly the replicates that omit
one of its distinct endpoint regions. For explicit weights, accumulate
the retained primary histograms in catalogue order to avoid cancellation
when removing a dominant region. This trades more temporary storage per
batch for fewer Python calls. No new native binding is needed here.
