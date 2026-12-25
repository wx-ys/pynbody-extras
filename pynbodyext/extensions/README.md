# Adding a scientific calculation

[简体中文](README.zh-CN.md) · [Maintenance](AGENTS.md) · [Package map](../README.md)

Choose the interface that receives the data. The six families below have a host lookup. Add a public Python file directly in the directory. A new process discovers it when that family is requested. A file may contain several declarations. Prefix private helper files with an underscore. No domain classification is required.

| Folder | Declaration | Example access |
| --- | --- | --- |
| [bin_derived](bin_derived/) | `@derived`, `@query_factory` | `grid[key]`, `plan.queries` |
| [profile_posts](profile_posts/) | `ProfilePost` | `grid.profile.post` |
| [image_posts](image_posts/) | `ImagePost`, `ImageTransform` | `image.post` |
| [volume_posts](volume_posts/) | `VolumePost`, `VolumeTransform` | `volume.post` |
| [field_posts](field_posts/) | `Post`, `family = "field"` | `field.post` |
| [posts](posts/) | `Post` | `Post.for_family("value")`, `op.apply(value)` |

## Import independent calculators explicitly

[Particle measurements](properties/) inherit `PropertyBase`. [Single-source reductions](postprocessors/) inherit `PostprocessorBase`. Import the specific module to register its recipe types. Neither directory is scanned. The [public measurement index](../properties/README.md) lists the names selected for lazy access from `pynbodyext.properties`.

```python
from pynbodyext.extensions.properties.inertia import InertiaTensor
from pynbodyext.extensions.postprocessors.inertia import PrincipalAxes

axes = PrincipalAxes(source=InertiaTensor())
```

## Choosing an owner for shared code

Use [kernels](../kernels/README.md) for numerical routines that accept arrays and measured values. For example, [profile bars](profile_posts/bars.py) and [bar postprocessing](postprocessors/bars.py) both call [the bar detector](../kernels/bars.py). Each host prepares its own inputs.

Keep particle membership and live geometry in [bin measurements](../calculate/bins/_measurements/). Use [adapters](../calculate/bins/_adapters/) for column identities and conversions. Keep shared calculator parameter handling and source checks in [_shared](_shared/). These directories have no automatic discovery.

## A column and its optional shortcut

The following file is sufficient. In a fresh session use a snapshot `sim` with positions in kpc.

```python
# pynbodyext/extensions/bin_derived/population.py
"""Flag occupied bins in a particle sample."""

from pynbodyext.calculate.bins.arrays import BinsArray
from pynbodyext.calculate.bins.extensions import BinQuery, derived
from pynbodyext.calculate.bins.science import query_factory


@derived(name="demo_populated", version=1, requires=("count",))
def populated(grid, *, minimum=1):
    """Flag bins containing at least the requested number of particles."""
    return grid["count"] >= minimum


@query_factory
def population(*, minimum: int = 1) -> BinQuery[BinsArray]:
    """Select bins by a minimum particle count."""
    return populated(minimum=minimum)
```

```python
from pynbodyext.calculate import Bin1D

x = Bin1D("x", edges=[0, 1, 2, 3])
grid = x(sim)
flags = grid["demo_populated"]
pairs = grid[x.queries.population(minimum=2)]
```

The decorator supplies a versioned column. The optional factory exposes a named shortcut on plans and measured grids. Declare the columns you read with `requires`. A provider with several related columns can define a local `register()` function. The loader calls it once. Statistics, axis properties and the query grammar live in [bins](../calculate/bins/README.md).

## Other hosts

- Start with [a value operation](posts/ppv.py) or [a profile operation](profile_posts/bars.py). A frozen dataclass declares settings. Give the operation a name and positive version. Profile dependencies identify data available on a saved profile. The provider never needs to import the code that produced the columns.
- See [InertiaTensor](properties/inertia.py) and [PrincipalAxes](postprocessors/inertia.py) for a measurement and its independent reduction. The latter accepts `source=`. Give portable calculators a stable `signature_name`.
- Use `ImagePost.available()` or `VolumePost.available()` for family-specific names. `Post.qualified()` exposes both `image.smooth` and `volume.smooth`. `Post.available()` qualifies only names shared by several families.

Only trusted package code is discovered. Fix an import error or duplicate name at its reported source and restart. Existing processes do not rescan. For packaged users, ship the new file in a new build. The [release checks](AGENTS.md) regenerate static completion and the offline catalogue.

### Choosing a helper module

Place a helper used by one family in a private module with a leading underscore in that family. Use [_shared](_shared/) for input and parameter conventions consumed by multiple families. Extract values and units before invoking a numerical kernel. Both particle measurement paths borrow membership and geometry through [ParticleInputs](../calculate/bins/_particle_inputs.py). Bin adapters still read saved columns.

Use identifiers for derived fields. Dots belong to statistical queries. Use `Post.qualified()` or `Post.for_family()` to distinguish operations with the same name. Convert a three-dimensional field through its `.volume` property.
