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

[Particle measurements](properties/) inherit `PropertyBase`. [Single-source reductions](postprocessors/) inherit `PostprocessorBase`. Import the specific module to register its recipe types. Runtime imports skip unrelated providers. The release build discovers public classes defined in these directories by role. Each entry can use its definition path. The [public measurement index](../properties/README.md) lists the separate selection of names available from `pynbodyext.properties`.

```python
from pynbodyext.extensions.properties.inertia import InertiaTensor
from pynbodyext.extensions.postprocessors.inertia import PrincipalAxes

axes = PrincipalAxes(source=InertiaTensor())
```

## Choosing an owner for shared code

Use [kernels](../kernels/README.md) for numerical routines that accept arrays and measured values. For example, [profile bars](profile_posts/bars.py) and [bar postprocessing](postprocessors/bars.py) both call [the bar detector](../kernels/bars.py). Each host prepares its own inputs.

Import the [measurement contracts](../calculate/bins/measurements/) for live inputs, pixel geometry and shared science. Both query and Property providers can call the same measurement. Keep cache keys tied to the physical configuration. Copy mutable outputs before returning a Property result. Use the axis materializer alone when a fit reselects particles. See [ADR-081](../../docs/adr/0081-composable-grid-measurements.md).

Keep particle membership and live geometry in [bin measurements](../calculate/bins/_measurements/). Use [adapters](../calculate/bins/_adapters/) for column identities and conversions. Keep shared calculator parameter handling and source checks in [_shared](_shared/). These directories have no automatic discovery.

## A column and its optional shortcut

Place the following file directly under `bin_derived`. The example creates its own three-particle snapshot.

```python
# pynbodyext/extensions/bin_derived/population.py
"""Flag occupied bins in a particle sample."""

from pynbodyext.calculate.bins.extensions import derived
from pynbodyext.calculate.bins.science import query_factory


@query_factory
@derived(name="demo_populated", version=1, requires=("count",))
def population(columns, *, minimum: int = 1):
    """Flag bins containing at least the requested number of particles.

    Parameters
    ----------
    minimum : int, default 1
        Inclusive lower limit on the number of particles per bin.

    Returns
    -------
    BinsArray
        A dimensionless Boolean in each cell, in bin axis order.

    Notes
    -----
    Compare each unweighted count with the limit. Empty cells fail any
    positive threshold. Only particles in the active selection contribute.

    Examples
    --------
    >>> import pynbody
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["x"] = SimArray([0.25, 0.75, 1.25], "kpc")
    >>> x = Bin1D("x", edges=[0, 1, 2, 3])
    >>> grid = x(sim)
    >>> assert grid["demo_populated"].tolist() == [True, True, False]
    >>> pairs = x.queries.population(minimum=2)
    >>> assert grid[pairs].tolist() == [True, False, False]
    """
    return columns["count"] >= minimum
```

`@derived` registers the versioned column and its `requires` dependencies. Adding `@query_factory` above it exposes the same query on plans and measured grids. Document only the public setting `minimum` in Parameters. The host supplies `columns`. The two access paths share one description.

A module with related columns can define a local `register()` function. The loader calls it once. See [the Jeans provider](bin_derived/jeans.py) for a multi-output query with one description per result field. Statistics, axis properties and query grammar live in [bins](../calculate/bins/README.md).

## Find a published tool

```python
from pynbodyext import disclose

profiles = disclose(kind="post", system="profile")
rings = disclose(kind="derived", axes=("rxy",))
details = disclose("binnd/derived/A2", level=2)
assert "post/profile.bar" in profiles and "binnd/derived/A2" in rings
assert details["details"]["factory"] == "fourier"
```

The [installed catalogue](../../docs/adr/0069-flat-disclosure.md) reads the release snapshot. Filtering by axes checks declared geometry. For a measured grid, check `grid.queries.names()` for live conditions as well. To publish a new tool, run `python scripts/build_disclosure.py --audit-docs`, fix the reported sections, then run `python scripts/refresh_disclosure.py` and repeat with `--check`.

## Other hosts

- Start with [a value operation](posts/ppv.py) or [a profile operation](profile_posts/bars.py). A frozen dataclass declares settings. Give the operation a name and positive version. Profile dependencies identify data available on a saved profile. The provider never needs to import the code that produced the columns.
- See [InertiaTensor](properties/inertia.py) and [PrincipalAxes](postprocessors/inertia.py) for a measurement and its independent reduction. The latter accepts `source=`. Give portable calculators a stable `signature_name`.
- Use `ImagePost.available()` or `VolumePost.available()` for family-specific names. `Post.qualified()` exposes both `image.smooth` and `volume.smooth`. `Post.available()` qualifies only names shared by several families.

Only trusted package code is discovered. Fix an import error or duplicate name at its reported source and restart. Existing processes do not rescan. For packaged users, ship the new file in a new build. The [release checks](AGENTS.md) regenerate static completion and the offline catalogue.

### Choosing a helper module

Place a helper used by one family in a private module with a leading underscore in that family. Use [_shared](_shared/) for input and parameter conventions consumed by multiple families. Extract values and units before invoking a numerical kernel. Both particle measurement paths borrow membership and geometry through [ParticleInputs](../calculate/bins/_particle_inputs.py). Bin adapters still read saved columns.

Use identifiers for derived fields. Dots belong to statistical queries. Use `Post.qualified()` or `Post.for_family()` to distinguish operations with the same name. Convert a three-dimensional field through its `.volume` property.
