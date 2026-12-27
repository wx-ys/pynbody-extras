# Gravitational potential and acceleration

[中文](README.zh-CN.md) · [Package map](../README.md) · [Maintenance](AGENTS.md)

For a reusable expansion or a physical direct-summation reference with the same
test-particle interface, see [potential fits and orbits](../../docs/orbits.md).

With the optional `pynbodyext._native` extension built, evaluate the tree
solver on a snapshot `sim` with units on `pos` and `mass`.

```python
from pynbodyext.gravity import calculate_acceleration, calculate_potential

phi = calculate_potential(sim, method="tree", theta=0.7)
acc = calculate_acceleration(sim, method="tree", theta=0.7)
```

The default targets are the source particles. Pass an `(M, 3)` array through
`positions=` to evaluate other points. The [snapshot adapter](pyn_gravity.py)
converts unit-bearing target positions and softening lengths to the source
position unit. It returns potential in km²/s² and acceleration in km/s².
Check a small sample with `method="direct"`.

For comoving coordinates, the source snapshot supplies the scale factor
and Hubble parameter for length conversions. You can pass physical values
such as `SimArray([[3., 0., 0.]], "kpc")` without attaching the snapshot.
The optional tree settings are `theta`, `leaf_capacity` and `multipole_order`.
An unknown option raises `TypeError` and names the offending key.

To reuse a tree, construct [Gravity](base.py). It copies source positions,
masses and softening lengths. Rebuild the solver to use changes to the
original arrays. A single snapshot calculation or target query can borrow
arrays, so avoid modifying or reallocating them from another thread until
the call returns. See [ADR-038](../../docs/adr/0038-native-array-ownership.md)
for precision, strides and caching.

For overlapping particle groups use the [torque guide](../../docs/torque.md).
At the lower level, both `Gravity.direct_accelerations` and
`Gravity.tree_accelerations` accept explicit target positions with optional
`source_indices` and `target_softening` arrays. An index of −1 denotes an
external point. A matched row must have identical coordinates. Only that
row is skipped. Supply target lengths as well as the source lengths to
apply their pairwise maximum. The direct solver also accepts `box_size` for
nearest-image separations. All lengths here use the same numerical units.
These low-level routines omit the gravitational constant.

The tree opens a node if the target is within 0.6 node widths of its
geometric centre along every axis. A distant centre of mass can otherwise
hide a near neighbour. An accepted spline node must clear the entire support
at the near side. Plummer derivatives retain the softening length. A separate
test bounds the spread of mixed pair lengths. These changes affect existing
wide-angle and softened forces and potentials, including point queries.
Recompute affected results from original inputs. See [ADR-075](../../docs/adr/0075-angular-momentum.md).

On `NativeExtensionWarning`, check `GRAVITY_NATIVE_AVAILABLE` and the
[build instructions](../../README.md#installation).
