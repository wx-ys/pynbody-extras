# Preview particles and measure several SPH maps

[简体中文](particle_previews.zh-CN.md) · [Visualization](../pynbodyext/viz/README.md) · [Weighted particle queries](../pynbodyext/calculate/bins/README.md#compare-weighted-distributions)

Use `viz.SpatialIndex` to get source rows for a responsive particle display.
Run `bins.sph_render.query` on the full science selection when measuring maps.
The two operations work independently.

## Refine a preview

This example uses a periodic 10 kpc cube. It keeps the original row order
in the snapshot and builds a separate display order.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext import viz

rng = np.random.default_rng(105)
gas = pynbody.new(gas=1000)
gas["pos"] = SimArray(rng.uniform(0, 10, (len(gas), 3)), "kpc")
gas["smooth"] = SimArray(np.full(len(gas), 250.0), "pc")
gas["mass"] = SimArray(rng.lognormal(size=len(gas)), "Msol")
gas["temp"] = SimArray(rng.uniform(100, 8000, len(gas)), "K")
gas["vel"] = SimArray(rng.normal(0, 40, (len(gas), 3)), "km s^-1")
gas.properties["boxsize"] = SimArray(10.0, "kpc")

index = viz.SpatialIndex(
    gas["pos"], cells=8, seed=42,
    boxsize=gas.properties["boxsize"], support=2 * gas["smooth"],
)
first = index.sample(0.05)
more = index.sample(0.25)
np.testing.assert_array_equal(first, more[:len(first)])
extra_positions = gas["pos"][more[len(first):]]
local_rows = index.sphere([0, 5, 5], "1 kpc", fraction=0.5)

cam = viz.Camera((5, 5, 5), (0, 0, 1), 8, 8, 96)

def preview(rows):
    return viz.particle_preview(
        cam, gas["pos"][rows], gas["mass"][rows], smooth=gas["smooth"][rows]
    )

partial = preview(first)
partial += preview(more[len(first):])
np.testing.assert_allclose(partial, preview(more), rtol=1e-12)
```

- Supply an `(N, 3)` position array. Bare lengths are kpc. Set `boxsize` to one length or three periods for nearest-image distances. Omit it for open boundaries. Set `support` to a scalar radius or an array of N radii. The default of zero selects point centres. For a kernel extending to twice its smoothing length, pass twice the effective length including any smoothing floor.
- Each row belongs to a cell on a regular grid with `cells` divisions per axis. Only occupied cells need storage. The index shuffles each cell with a private seeded generator and interleaves rows by fractional progress through the cell. Identical input order, geometry, settings and seed give repeatable samples. The index copies the geometry. Rebuild it if positions, support, membership or order change.
- Fractions range from zero to one. Each sample returns the first `ceil(fraction * N)` original row indices in display order. Increasing the fraction appends rows. A small sample can miss rare structures and does not preserve mass or velocity distributions.
- A sphere first tests occupied bounds with each cell's maximum support. It then keeps rows whose distance to the centre is at most the query radius plus their own support radius. A periodic row appears once, including across a seam. Duplicate positions retain distinct row numbers. The fraction applies to these matches, with a new order for each selection. Rendering periodic images remains the renderer's responsibility.
- `particle_preview` clips to the camera depth and draws the coordinates supplied, without periodic replicas. The camera here stays inside the box. Add only the new rows for an unchanged camera and an additive quantity such as projected mass. Start again when the camera changes. Apply colour scaling after accumulation.

## Measure on the full selection

Continue with the same `gas` object. The projected plane spans the full box.
The velocity component refers to the simulation z axis.

```python
from pynbodyext.calculate import Bin1D

x = Bin1D("x", "0 kpc", "10 kpc", 96)
y = Bin1D("y", "0 kpc", "10 kpc", 64)
bins = (x @ y)(gas)
maps = bins.sph_render.query(
    "mass.density", "temp.mean@mass", "vz.mean@mass", "vz.disp@mass", "vz.icdf50@mass"
)
temperature = maps["temp.mean@mass"].image
assert temperature.data.shape == (64, 96)
```

With the default centre sampler, one traversal per slab supplies cell indices,
source rows and kernel contributions for all requested scalar fields, including
density numerators. Each field filters its own finite values and effective
weights. A missing temperature leaves the velocity mean unchanged. Normalized
statistics reject negative weights and yield NaN without support. Empty sums
are zero. Sampling the kernel at cell centres can miss unresolved kernels.
Check convergence with grid spacing before interpreting projected masses.

The calculation releases pair arrays between slabs. Peak memory also includes
transformed columns, output maps and any one crowded row. Request fewer fields
at once if needed. Custom derived callbacks can trigger extra queries.
The explicit `sampling="pynbody"` comparison keeps its own assignments and limits.

## Check speed and numerical agreement

Run the [synthetic benchmark](../benchmarks/compare/sph_fields.py) from the
repository root. It verifies each map, missing pixel and unit against separate
requests before reporting median elapsed time and peak allocations traced by
Python. These peaks can omit native allocations. The index check also compares
the sphere with a direct distance calculation.

```sh
uv run --no-sync python benchmarks/compare/sph_fields.py
uv run --no-sync python benchmarks/compare/sph_fields.py --numpy --size 4096 --repeats 3
```

One Windows run using Python 3.11.15, NumPy 2.3.5 and pynbody 2.8.0 measured
five fields on a 192 × 192 grid with one CPU thread. Both runs produced identical
values, missing pixels and units. Each reduced the number of pair builds from 30 to 6.

| Pair builder | Particles | Repeats | Separate → batched median | Traced peak |
| --- | ---: | ---: | ---: | ---: |
| Native | 16,384 | 5 | 211.67 → 140.57 ms | 10.30 → 12.45 MiB |
| NumPy | 4,096 | 3 | 141.81 → 43.23 ms | 6.60 → 6.34 MiB |

Compare within each row. The inputs differ across rows. The native run spent
less time rebuilding geometry while keeping more field data in memory.
