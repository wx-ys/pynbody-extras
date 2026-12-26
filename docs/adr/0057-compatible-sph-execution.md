# ADR-057 · Compatible SPH execution and smoothing-length reuse

[简体中文](0057-compatible-sph-execution.zh-CN.md) · [FEAT-0072](../work/FEAT-0072/en.md) · [Weighted queries](0054-weighted-query-contract.md)

**Scope approved by the maintainer on 2026-12-23. Implementation merged in [PR #129](https://github.com/wx-ys/pynbody-extras/pull/129).**

## Decision

The sampler determines support and arithmetic. Execution options belong to the live view. Preserve scientific labels and signatures. Keep centre sampling as the default. Only the existing upstream adapter calls private pynbody loops.

- P0 measures cold setup and repeated projections separately. Compare outputs to independent fields with the same sampling, particle set, units, grid, masks, kernel, thread partition and periodic order. Wall time is evidence for a given machine, never a test threshold.
- P1 shares a denominator only across compatible normalized queries with identical effective weights and support in one batch. Preserve sum scaling independently. Prepare snapshot inputs before dispatch. Use independent output buffers, limit concurrency and publish only complete batches in request order. A serial execution option retains identical per-image arithmetic. No particle-level reassociation.
- P2 prepares lengths for an exact particle set. Prefer a supplied snapshot field when requested. Cache on disk only by explicit request, with input and payload checks and atomic publication. Validate identity before using a prepared set with a grid. Do not forward parent lengths to a different family or selection. Rebuild views after mutating a snapshot.
- P3 separates depth selection from projection resolution. Use full-resolution kernels for scientific zoom images and keep an explicit approximate recipe for earlier figures. Limit indexed-array reuse to a single selection and transformation. Record the choice in the example bundle.

## Consequences

Concurrent tasks require separate buffers. Start with bounded field-level concurrency and a serial path for custom kernels. Local caches trade hashing and storage for repeated neighbour searches. Changing the zoom default can change local values and colours. Preserve historical bundles unchanged and report differences against full resolution. Native slab indexing and fused reductions require their own review.
