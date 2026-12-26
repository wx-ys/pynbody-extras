# FEAT-0049 · Borrow numerical arrays and write gravity results directly into NumPy

[中文](zh-CN.md) · [Ownership audit](../../adr/0038-native-array-ownership.md) · [Results](handoff.md)

## Goal

Keep pybind11 and remove avoidable full-column copies at the native boundary.
A snapshot query should be able to read the source arrays until it returns.
Long-lived objects must remain internally consistent when callers change
the original particles.

## Acceptance criteria

- [x] Inventory all bindings, including retained allocations and compatibility paths.
- [x] Cover direct and tree gravity, self and target queries, signed strides,
  default masses, scalar softening, single precision, empty queries and unit conversion.
- [x] Keep solver and tree source data independent. Reject malformed scalar
  columns and overlapping or incompatible output maps.
- [x] Verify borrowed inputs and output storage on scatter, ordinary
  percentiles, SPH deposition, PPV and multi-batch Cartesian projection.
- [x] Compare both revisions on the same real and synthetic data under one
  and four OpenMP threads. Report slowdowns, memory scope and numerical identity.

## Scope

No Cython migration or new dependency. [ADR-038](../../adr/0038-native-array-ownership.md)
records the lifetime rules. Reconstruct a reusable Gravity
after changing its input arrays, including softening lengths.

## Outcome

The native paths borrow eligible arrays and fill NumPy gravity outputs directly. The benchmarks record both improvements and regressions.

[PR #89](https://github.com/wx-ys/pynbody-extras/pull/89) merged on 2026-12-21 (`039c72d`). [Verification](handoff.md)
