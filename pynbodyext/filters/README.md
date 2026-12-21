# Selecting particles

[中文](README.zh-CN.md) · [Package map](../README.md) · [Maintenance](AGENTS.md)

For a centred snapshot `sim`, use the same filter to inspect a mask and measure
the total stellar mass within 30 kpc.

```python
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import ParamSum

stars = FamilyFilter("star") & Sphere("30 kpc")
mask = stars(sim)
mass = ParamSum("mass").filter(stars)(sim)
```

Combine predicates with `&`, `|` and `~`. Both sides of `&` evaluate on the
same input. Chaining `.filter(a).filter(b)` also forms an intersection.
If the radius itself depends on the stars, pass `sim.star` to the measurement
or put the family filter on an outer `Pipeline` and the sphere on its child.

[Geometric and field filters](filt.py) include discs, annuli, cuboids and
thresholds. `Ellipsoid(a, b, c, axes=frame)` takes three semiaxes and an
orthonormal matrix with directions in its columns. You can also supply a
[`PrincipalAxes` calculator](../../docs/environments_and_spectra.md).
See [transformations](../transforms/README.md) to change the frame.
