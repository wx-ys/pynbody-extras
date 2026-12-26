# BUG-0023 · Refresh octree softening bounds and clip extreme SPH support before indexing

[中文](zh-CN.md) · [Verification](handoff.md) · [Original report](../FEAT-0049/handoff.md)

## Failure

Calling `Octree.set_softenings` replaced the particle lengths but left the previous
node maxima in the opening criterion. A distant node could be approximated even
when the updated lengths required visiting its sources. Clearing or decreasing the
lengths could leave unnecessarily strict bounds.

The native SPH pair builder converted an unbounded floating cell coordinate to
`long` before clipping it. With a very broad kernel the entire grid could appear
empty. Even a narrow kernel could return incorrect local cell numbers on a large
grid because two intermediate products used the platform long type.

## Decision and acceptance

- [x] Calculate candidate maximum lengths before changing the tree. Install both
  together under the existing binding lock. Retain masses and multipoles. Compare
  self and target queries with a fresh tree after adding, replacing or clearing
  softenings. A failed update must preserve the old state.
- [x] Compare floating endpoints with the slab or grid before converting an
  interior index. Preserve integer endpoints, cell order and the kernel lookup.
  Check pair counts and flattened indices before allocation and parallel filling.
- [x] Compare analytic gravity and uniform dispersion, the NumPy fallback,
  independent per-cell checks and the previous ordinary-input results.

The correction applies to the native tree setter and the SPH pair builder.
A reusable Python Gravity still represents the source data it owns.

## Outcome

Octree updates refresh softening bounds. The SPH path clips extreme support before converting to indices.

[PR #90](https://github.com/wx-ys/pynbody-extras/pull/90) merged on 2026-12-21 (`61a7cbe`). [Verification](handoff.md)
