# Changing the particle frame

[中文](README.zh-CN.md) · [Package map](../README.md) · [Maintenance](AGENTS.md)

For a snapshot `sim` with position, velocity and mass units, measure inertia
and angular momentum in the same centre-of-mass frame. This example requires
nonzero angular momentum in that frame because `AngMomVec` checks that an
orientation exists.

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import AngMomVec, InertiaTensor
from pynbodyext.transforms import ShiftPosTo, ShiftVelTo

frame = ShiftPosTo("com").then(ShiftVelTo("com"))
measure = Pipeline({"I": InertiaTensor(), "L": AngMomVec()}).transform(frame)
values = measure(sim)
```

`then` applies the steps in order. [Shifts](shift.py) accept a calculated centre
or an explicit vector. For particles spanning a periodic boundary, start with
[WrapBox](wrap.py). Use [AlignVec](rotate.py) to align a nonzero vector with the
z-axis.

`AlignVec` rotates `pos`, `vel`, `acc`, `B`, `Acceleration`, `MagneticField` and
`CenterOfMass` when present. Declare additional spatial vectors with
`AlignVec(direction, extra_vectors=("flow",))`. The same names apply to lazy
loads and saved selections. Element channels and ID columns keep their order.
See [ADR-096](../../docs/adr/0096-measurement-boundaries.md).

By default, each measurement restores reversible transformations on exit.
Use `revert=False` to keep a bound change. Temporary shifts and rotations
save affected rows so inverse rounding cannot erase particle separations.
See [frame ownership and memory use](../../docs/adr/0093-measurement-frames.md).
To rotate
only one output, attach the transformation to that output. A standalone
`handle = WrapBox()(sim)` keeps the transformation active. Call
`handle.revert()` when finished.
