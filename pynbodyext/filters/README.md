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

`&` and `|` evaluate the left predicate first. If it keeps a transform with
`revert=False`, the right predicate reads the changed coordinates. Recipes
keep this order. Simple read-only predicates with literal arguments, such as
the example above, can still share a result when reversed. Older recipes
may have lost the original order. Rebuilding an ambiguous recipe warns, and
the old pinned value remains available under its original key.

[Geometric and field filters](filt.py) include discs, annuli, cuboids and
thresholds. `Ellipsoid(a, b, c, axes=frame)` takes three semiaxes and an
orthonormal matrix with directions in its columns. You can also supply a
[`PrincipalAxes` calculator](../../docs/environments_and_spectra.md).
See [transformations](../transforms/README.md) to change the frame.

## Cuboid bounds and volume

`Cuboid(x1, y1, z1, x2, y2, z2)` uses opposite corners. Omitted `y1` and
`z1` take the value of `x1`. Each omitted upper coordinate is the negative
of its lower coordinate. Start with negative coordinates for a centred box.

```python
from pynbodyext.filters import Cuboid

box = Cuboid("-1 kpc", "-2000 pc", "-3 kpc")
volume_kpc3 = box.volume().in_units("kpc^3")  # 2 × 4 × 6 = 48
mask = box(sim)
volume = box.volume(sim)  # numerical value in cubed position units
```

Without a snapshot, `Cuboid(-1).volume()` returns 8. Each axis keeps its own
cosmological factors. For example, `Cuboid("-1 kpc", "-2 kpc a", "-3 kpc h^-1")`
has volume `48 kpc^3 a h^-1`. Pass `sim` if the endpoints of one axis use
different factors, if you mix nonzero bare numbers with lengths, or if a
coordinate comes from a calculator or callable.

If an upper coordinate is below its lower coordinate, the interval crosses
a periodic seam. For a 10 kpc box, `Cuboid("8 kpc", "-1 kpc", "-1 kpc", "2 kpc")`
spans 4 kpc along x. `volume(sim)` adds one box length on each reversed axis
and raises `ValueError` if the period is missing or insufficient.
The result is the geometric volume. For a selection wider than the box,
it includes repeated regions of the periodic domain.

## Select measured stars

Use `StellarComponent("cold_disk", source=plan)` with a [decomposition](../../docs/stellar_decomposition.md)
computed on the mass selection. A positive `probability` threshold selects by the specified
membership column. Leave the threshold unset for hard assignments.
