# FEAT-0045: Accelerate bin percentiles, velocity pairs and ellipsoidal shell fits

[中文](zh-CN.md) · [ADR-034](../../adr/0034-particle-measurement-kernels.md) · [Verification](handoff.md)

## Goal

Reduce particle analysis time and memory traffic while preserving physical
units, recipe identities, selection boundaries and the existing estimators.

## Acceptance criteria

- [x] Reduce built-in ordinary medians and percentiles in one native call on
  CSR-ordered data. Check decimal percentiles, signed zero, ties, empty bins,
  weights of different magnitudes, transformed fields, units and custom statistics.
- [x] Stream unordered velocity pairs through pynbody's C++ tree. Match direct
  pair counts and all three moments in periodic and isolated samples. Keep the
  existing SPH state, minimum-image tie rule and half-open separation bins.
- [x] Select members of both ellipsoid shell definitions in input order. Preserve
  weighted thin SVD, iteration counts, convergence flags and unresolved axes.
  Recheck numerically ambiguous membership with the original NumPy operation.
- [x] Reuse compatible particle columns without modifying them. Keep reference
  implementations available for missing local kernels and unsafe numeric ranges.
- [x] Compare both source revisions in one environment. Report numerical agreement,
  timings and limitations in the [handoff](handoff.md).

## Reproduction

With the project environment active, build the current optional extension and
run these commands from the repository root. Use a fresh local path for the
baseline checkout. The old revision needs no local kernels for these workloads.

```sh
git worktree add --detach .cache/particle-baseline 0fd87a8
python -X utf8 benchmarks/compare/particle_kernels.py --source .cache/particle-baseline --save .cache/before.npz
python -X utf8 benchmarks/compare/particle_kernels.py --compare .cache/before.npz --save .cache/after.npz
```

Use the same Gadget test snapshot for both runs. Check the two binding names
printed at startup. The benchmark excludes loading, uses fresh grids to avoid
query cache hits and checks outputs before reporting speedups. SPH percentiles,
FoF grouping, the gravity solver and the definition of each observable remain unchanged.

## Outcome

Native paths cover percentile, velocity-pair and shell-fit measurements. The comparison includes the Python fallback.

[PR #85](https://github.com/wx-ys/pynbody-extras/pull/85) merged on 2026-12-20 (`1f677a5`). [Verification](handoff.md)
