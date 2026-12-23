# FEAT-0073 · Index SPH slabs in stable order and fuse centre-sampled additive reductions

[简体中文](zh-CN.md) · [Issue #130](https://github.com/wx-ys/pynbody-extras/issues/130) · [ADR-058](../../adr/0058-centre-sampled-sph.md)

## Scope

Accelerate two-dimensional cell-centred sampling. Retain the existing query interface, units, measurement identities, periodic order, support and all other samplers. Audit reuse of smoothing lengths and neighbour trees.

## Acceptance criteria

- [x] P4. Build a bounded event index and enumerate active particle images in original order. Retain the full scan for small or dense workloads, excessive scratch and unavailable bindings.
- [x] P5. Fuse built-in additive batches, with a single ordered producer per cell. Keep mixed and normalized statistics, extensions and extreme weights on the pair path.
- [x] Preserve supplied lengths, reuse pynbody's snapshot fields and trees where applicable and isolate explicit selected-sample searches from subsequent density derivation.
- [x] Compare exact maps, masks, units, ordering, axes and identities. Measure setup, pairs, reductions, wall time and peak memory on synthetic inputs and a complete local snapshot.

## Verification

Check strided and periodic inputs, extreme support, repeated serial and threaded execution and fallback. Run packaging, typing, documentation and the full test suite. See [handoff](handoff.md).

## Outcome

[PR #131](https://github.com/wx-ys/pynbody-extras/pull/131) implements [ADR-058](../../adr/0058-centre-sampled-sph.md). See the [benchmark](../../../benchmarks/README.md) and [native guide](../../../cpp/README.md).
