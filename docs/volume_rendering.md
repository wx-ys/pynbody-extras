# From gas cells to projections and color images

[中文](volume_rendering.zh-CN.md) · [Bins](../pynbodyext/calculate/bins/README.md) · [Grids](grids_and_lightcones.md) · [Example](../examples/render_volume.py)

## Compare two images of one galaxy

Run from the repository root with the pynbody AREPO test snapshot in place.
The example reads the snapshot locally and creates a new PNG. Use a fresh
output path for each comparison.

```sh
uv run --no-sync python examples/render_volume.py --output agora-volume.png
uv run --no-sync python examples/render_volume.py --tau10 0 --output agora-transparent.png
uv run --no-sync python examples/render_volume.py --inclination 83 --output agora-edge.png
```

The [example](../examples/render_volume.py) centers on the minimum gas potential,
subtracts the mass-weighted bulk velocity within 10 kpc and rotates positions and
velocities together. It selects centers in a 36 × 24 × 36 kpc box and deposits
mass and mass-weighted velocity onto 240 × 160 × 48 cells by cloud-in-cell (CIC).
It leaves the source snapshot unchanged. The default tilt from the simulation
z axis is 57 degrees. This approximates the gas on a Cartesian grid. It does
not recover original AREPO Voronoi faces.

```python
from pathlib import Path
from examples.render_volume import build_scene, velocity_transfer
from pynbodyext.plot.volume import Camera

scene, camera, mass = build_scene(Path("testdata/arepo/agora_100.hdf5"))
surface = scene.project(camera, field="density")
frame = scene.render(camera, velocity_transfer(0.45))
print(surface.units, frame.rgb.shape, frame.coverage.min())
frame.draw(white=5, softening=0.03)
```

The left panel integrates density along the grid z axis. In this specific
alignment with one pixel per cell face, summing surface density times pixel
area recovers the selected gas mass. Oblique pixel-center samples need a
separate resolution check. The right panel uses three Gaussian windows
centered at −160, 0 and +160 km/s, each with a width of 82 km/s. Positive
velocity is receding. The example assigns a visual optical depth of 0.45
at 10 solar masses per square parsec. The windows use a single mean velocity
per cell. Use PPVCube for a spectrum with resolved velocity channels.

## Start from a measured field or recipe

Assume a centered gas selection with velocities in the galaxy rest frame.
Use the remaining positive z direction for the receding velocity in this view.

```python
from pynbodyext.calculate import Bin1D, VolumeData
from pynbodyext.plot.volume import Camera, TransferFunction

x, y, z = [Bin1D(k, "-12 kpc", "12 kpc", 64) for k in "xyz"]
cube = x @ y @ z
rho = cube.queries.deposit("mass", method="cic").density
vz = cube.queries.deposit("vz", method="cic", weight_field="mass").values

single = cube[rho].volume(gas)
view = Camera([0, 0, 0], [0, 0, 1], 24, 24, 64)
column = single.project(view)
measured = cube(gas)
named = VolumeData.from_fields(density=measured[rho], vz=measured[vz])
mean = named.project(view, field="vz", statistic="mean", weight_field="density")

layer = TransferFunction().gaussian(
    "vz", center="-160 km s^-1", sigma="82 km s^-1", color="royalblue",
    weight_field="density", reference="1e7 Msol kpc^-3",
)
transfer = layer.opacity("density", reference="1e7 Msol kpc^-3", strength=0.45)
blue = named.render(view, transfer, batch_size=512)
```

`measured[rho].volume` and `cube[rho].volume(gas)` both return a detached
VolumeData with the primary field under `["values"]`. The second form binds a
replayable Post to the recipe. Its result can be stored with the portable
ValueCodec. Use `single.with_field("vz", measured[vz])` to add a field or
`VolumeData.from_fields` to name every input. Select and archive columns
before particle access ends. Reuse a volume across views only for fields
whose physical definition still applies. Reproject velocities onto a new line
of sight before using a line-of-sight velocity window.

Volumes require complete, continuous Cartesian axes in any permutation and
matching physical edges and boundary flags. Fields retain their meaning.
A mass sum still has units of mass. Use a true density for a column density.
The default finite box clips rays. Choose `from_fields(periodic=True, ...)`
to repeat the volume explicitly. Periodic particle deposition and periodic
ray tracing are independent choices.

## Use the same camera for scalar and RGB products

`Camera` traces parallel finite segments. Center, width and depth are in kpc
unless given compatible units. Resolution is (horizontal, vertical).
North projects up. The observer is at the start of each ray. Perspective
pixels are uniformly spaced on a tangent plane. Near and depth are radial
lengths. The field of view gives full angles in degrees.

```python
from pynbodyext.properties import project_grid
from pynbodyext.calculate import ProjectionImage

camera = Camera.perspective(
    observer=[0, 0, -40], normal=[0, 0, 1], north=[0, 1, 0],
    fov=(30, 20), near="15 kpc", depth="50 kpc", resolution=(96, 64),
)
stats = project_grid(scene, camera, field="density")
column = ProjectionImage("integral").apply(stats)
print(stats["solid_angle"].units, column.shape)
```

`project_grid` accepts volume mappings and aligned ParticleDeposit results.
Its scalar outputs are in bin order. The existing OffAxisProjection recipe
also supports `.image("integral")`. A selected image and a rendered frame
both use (row y, column x) and the first row is at the lower edge. Perspective
edges are dimensionless. Read angular_edges and solid_angle for sky geometry.
The integral always sums value times path length. A positive weight changes
the mean and variance. Coverage measures the fraction of requested path with
finite data. A scalar integral without coverage is NaN.

## Reverse the traversal order

Hold the velocity colors fixed in the original camera coordinates. Change
only the near side of the same volume. Flipping the columns of the back
view restores the same sky positions. This isolates attenuation and does
not model a second observer's Doppler velocities. Total transmittance
agrees in both directions. The clear images agree up to roundoff, while
foreground absorption can change which velocity component is visible.

```python
from pathlib import Path
import numpy as np
from examples.render_volume import build_scene, velocity_transfer
from pynbodyext.plot.volume import Camera

disk, front, _ = build_scene(Path("testdata/arepo/agora_100.hdf5"), inclination=83)
back = Camera(front.center, -front.normal, (36, 24), front.depth, front.resolution)


def compare(tau10):
    tf = velocity_transfer(tau10)
    a = disk.render(front, tf)
    b = disk.render(back, tf)
    np.testing.assert_allclose(a.transmittance, b.transmittance[:, ::-1], atol=1e-13)
    return a.rgb, b.rgb[:, ::-1]


clear_a, clear_b = compare(0)
np.testing.assert_allclose(clear_a, clear_b, rtol=1e-12, atol=1e-13)
a, b = compare(0.45)
delta = np.abs(a - b).max(axis=-1)
print(delta.max(), np.count_nonzero(delta > 0.01))
```

## Choose visual coefficients

TransferFunction builders are immutable. Constant, Gaussian and half-open
top-hat layers add linear RGB emission per kpc. A weight field scales the
response by its ratio to a positive reference. A log Gaussian takes a physical
center and a width in dex. Opacity layers add inverse-kpc absorption, optionally
using log2(1 + field/reference). These coefficients are illustrative.
For calibrated, unit-bearing transport use the separate ray_transfer solver.

Each batch gathers fields once per traversed cell. A slab of thickness L
and optical depth τ contributes its emission rate times L times
(1 − exp(−τ))/τ, with limit one for the last factor at zero. All nearer
slabs attenuate this contribution. Missing inputs make a segment transparent
and remove it from coverage. A zero-weight window can have an undefined
velocity without losing coverage. Empty rays are black with transmittance
one and coverage zero. Inspect `frame.rgb` before display clipping.
`frame.to_rgb(white=5, softening=0.03)` applies an asinh stretch to the
peak channel. Use the same display limits when comparing frames.
