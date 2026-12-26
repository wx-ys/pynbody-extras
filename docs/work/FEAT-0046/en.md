# FEAT-0046 · Accelerate off-axis grid projections and velocity channel integration

[中文](zh-CN.md) · [ADR-035](../../adr/0035-projection-kernels.md) · [Verification](handoff.md)

## Goal

Reduce time and temporary allocations for finite rays through rectilinear
grids and integrated PPV channel weights. Keep public recipes and units
unchanged. Preserve the original tracer for ordered segments and adaptive grids.

## Acceptance criteria

- [x] Compare all nine maps with ordered rays for nonuniform edges, periodic
  tiles, permuted axes, missing values, peak ties and optional weights.
- [x] Compare regular light-cone projections to detailed segment tracing for
  comoving and proper paths. Test missing frames, uncovered shells and unit conversions.
- [x] Match sharp channel boundaries, mixed line widths, finite windows,
  both Gaussian tails and the original per-pixel order of accumulation.
- [x] Borrow compatible strided inputs, avoid full-grid and full-cube copies
  and bound temporary storage. Verify the reference path without the bindings.
- [x] Compare the public calls against the phase-one revision on identical inputs.

## Reproduction

Build the optional extension and use the project environment with the Gadget
test snapshot. From the repository root, use a fresh baseline directory.

```sh
git worktree add --detach .cache/projection-baseline 1f677a5
python -X utf8 benchmarks/compare/projections.py --source .cache/projection-baseline --save .cache/projection-before.npz
python -X utf8 benchmarks/compare/projections.py --compare .cache/projection-before.npz --save .cache/projection-after.npz
```

Check the binding names at startup. The script times calls after warm-up and
checks numeric maps, NaNs, units and exact cube values. A separate call measures
the peak bytes visible to Python's allocation tracer. See the [handoff](handoff.md)
for the machine, results, limitations and verification commands.

## Outcome

The projection and velocity channel kernels retain numerical fallbacks for sensitive inputs.

[PR #86](https://github.com/wx-ys/pynbody-extras/pull/86) merged on 2026-12-20 (`127a3ad`). [Verification](handoff.md)
