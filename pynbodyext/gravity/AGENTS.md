# Maintaining gravity solvers

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guidelines](../AGENTS.md) · [Usage](README.md)

- Start with the [solver contract](README.md) and [ADR-088](../../docs/adr/0088-gravity-solvers.md).
  A new method belongs in the [vocabulary](../kernels/gravity_options.py)
  and [prepared-field dispatcher](_solver.py). Keep [shared records](_contract.py)
  independent of backends and the particle owner. Return potential, force
  and the acceleration Jacobian in that order. Keep batch diagnostics
  additive. Exclude only the matched central row. Carry finite image terms
  through self queries. Never infer a periodic boundary from a catalogue.
- Work in the smallest numerical owner. [Hierarchy](_hierarchy.py) wraps
  the existing octree. [Coordinates](_coordinates.py) shares periodic
  charts with [Ewald](_ewald.py) and local patches. Compensated phases
  and torque levers use [periodic_offset](../kernels/neighbourhood.py).
  [Screening](_screening.py) shares radial coefficients, means and short
  pairs between levels. [Mesh](_mesh.py) owns transfer
  functions and diagonal removal. [Splitting](_split.py) coordinates one
  long and one short contribution, with [local refinement](_refinement.py)
  only for P³M. The reference never samples a mesh.
- Share [`_prepare_gravity`](pyn_gravity.py) for snapshot and unit conversion. Keep tree options, caching and legacy native calls in [base.py](base.py). Single-call overrides must preserve the default tree configuration.
- [Dependency checks](../util/deps.py) distinguish a missing extension from one that fails to load. Use `require_native_symbol` to resolve new bindings on demand. Preserve the warning and reason in both cases. Check [native availability](../../tests/test_native_availability.py).
- Compare numerical changes with [periodic references](../../tests/test_gravity_ewald.py),
  [Fourier modes](../../tests/test_gravity_mesh.py), [potential derivatives](../../tests/test_gravity_derivatives.py),
  [short pairs](../../tests/test_gravity_split.py),
  [tree walks](../../tests/test_gravity_walk.py), [local translations](../../tests/test_gravity_fmm.py)
  and [callers](../../tests/test_gravity_analysis.py). Check [prepared snapshot fields](../../tests/test_gravity_snapshot_field.py)
  when ownership or unit scaling changes. Re-run [benchmarks](../../benchmarks/README.md)
  at matched physical settings before changing defaults.
- Verify units and softening with [point masses](../../tests/test_pyn_gravity.py), compare tree and direct results in [solver tests](../../tests/test_gravity.py), and exercise [array ownership](../../tests/test_gravity_views.py). For [C++ solver](../../cpp/gravity/) changes follow the repository review and decision rules and run `make cpp-test`.
