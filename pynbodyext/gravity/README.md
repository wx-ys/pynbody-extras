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

On `NativeExtensionWarning`, check `GRAVITY_NATIVE_AVAILABLE` and the
[build instructions](../../README.md#installation).
