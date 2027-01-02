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
from pynbodyext.imaging.volume import Camera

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
from pynbodyext.imaging.volume import Camera, TransferFunction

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

## Connect Bin2D, Bin3D and ImagePost

Use a 2-D bin when the desired measurement is already a map. Use a 3-D
density when the viewing angle, depth or order of absorbing layers matters.
For example, take the same selection in a centered 24 kpc cube. This
orthographic view has one pixel per cell face and spans the full z range.

```python
from pynbodyext.calculate import Bin1D, Bin2D, Bin3D, CalculatorBase
from pynbodyext.properties import OffAxisProjection

x, y, z = (Bin1D(axis, "-12 kpc", "12 kpc", n)
           for axis, n in zip("xyz", (96, 64, 48), strict=True))
direct = Bin2D(x, y)["mass.sum.density"].image
volume = Bin3D(x, y, z)["mass.sum.density"].volume
projected = OffAxisProjection(
    center=(0, 0, 0), normal=(0, 0, 1), width=24, depth=24,
    resolution=(96, 64), source=volume,
).image("integral")
plan = projected.post.gini()
replay = CalculatorBase.from_key(plan.signature_key)
print(direct(gas).shape, projected(gas).shape, replay(gas))
```

Both plans produce an `ImageData` of shape (64, 96). Their surface densities
agree in common units for identical membership, matched edges and populated
columns. A 2-D bin includes all depths in its input. Apply the same depth
selection first. Camera coordinates are relative to its center, while direct
bins retain the input coordinates. Oblique rays, partial cells and a change
of deposition method can all change the map. Explicit Cartesian arrays for
`edges`, `lows` and `highs` must already use the position field's units.
Scalar range limits such as `"-12 kpc"` are converted automatically.
For portable `signature_key` replay of a uniform grid, specify the range and
bin count as above. The [signature encoder](../pynbodyext/calculate/result/signature.py)
inlines arrays up to 128 bytes by default. Larger explicit edge arrays
contribute a digest, which cannot reconstruct the edges. A measured volume
or image can still be saved with the portable value codec.

| Starting point | Result and reuse |
| --- | --- |
| `direct` or `projected` above | An image recipe. Chain `.psf(fwhm="1 kpc").post.gini()` before evaluation. |
| `volume(gas)` | A portable Cartesian `VolumeData`. Call `.project(camera)` on this value for an image or `.render(camera, transfer)` for a frame. |
| `VoronoiVolume.from_gas(gas, "rho")` | An in-memory generator index. Call `.project(camera, field="rho")` directly. Save the scalar image separately. |
| Either projected scalar image | After importing `pynbodyext.calculate`, use `image.post.gini()` or a registered `ImagePost`. Plot-only code can call `image.gini()`. |
| `RenderResult` | Linear RGB, gas transmission and coverage. Keep display stretching separate from scalar measurements. |

See the [integration tests](../tests/test_volume_bin_integration.py) for a
non-square grid, reordered axes, portable storage and both import orders.

## Chain physical measurements before display

Use the `volume` recipe from the previous section. A `VolumePlan` binds a
`VolumePost` to a Cartesian source. Smoothing and differentiation replace one
scalar column. A slice or projection produces an `ImagePlan`, just like
`Bin2D(...)[key].image`. The corresponding calls on measured data return
`VolumeData` or `ImageData` immediately.

```python
from pynbodyext.properties import Camera, VoronoiMeasurement
from pynbodyext.calculate import CalculatorBase, InMemoryResultStore
from pynbodyext.calculate.store.codec import ValueCodec

view = Camera((0, 0, 0), (0, 0, 1), 24, 24, (96, 64))
smoothed = volume.smooth("300 pc")
plane = smoothed.gradient("x").slice("z", 24)
metric = smoothed.project(view).psf(fwhm="1 kpc").post.gini()
score = CalculatorBase.from_key(metric.signature_key)(gas)
instant = volume(gas).post.smooth(sigma="300 pc").slice("z", 24)
```

- Bare Gaussian sigma is in kpc. Each axis needs uniform spacing, which
  may differ between axes. The 4σ filter normalizes over finite neighbours,
  preserves missing cells and wraps only on a periodic grid. The periodic
  radius is limited to 1,048,576 cells per axis to bound temporary storage.
  Filtering near holes or finite boundaries can change the integrated mass.
- `gradient("x")` uses physical cell centres, including nonuniform spacing.
  It uses a three-point stencil inside, one-sided slopes at finite edges
  and adjacent wrapped cells on a periodic grid. Missing samples propagate.
  The derivative has the field unit divided by kpc.
- `slice("z", -1)` selects the last z layer. The remaining grid axes become
  the horizontal and vertical coordinates in order. No path length is applied.
- Register a frozen dataclass derived from `VolumePost[T]` with a unique
  `name` and implement `process(self, value: VolumeData) -> T`. Use
  `VolumeTransform` when it returns a new grid. The input has read-only array
  views. Import the defining module before replaying custom operations.
- Build a volume recipe with the three-dimensional field's `.volume` property.
  The current key is `value.volume_plan`. Rebuild recipes that used the retired
  `value.as_volume` operation from their inputs.

### Keep gas generators for another view

Use an uncut gas selection that includes all generators influencing the camera.
Positions must be mesh generators. Specify `boxsize` only for a periodic box.
A numeric length is in kpc. A symbolic length such as `"1 Mpc a h^-1"`
uses the snapshot conversion context at evaluation.

```python
codec = ValueCodec(portable_only=True)
store = InMemoryResultStore(codec=codec)
mesh = VoronoiMeasurement(("rho",))
data = mesh(gas, store=store)
restored = mesh(gas, store=store, reuse=True)
column = mesh.project(view, field="rho").psf(fwhm="1 kpc")(gas)
voronoi = restored.scene()
another = voronoi.project(view, field="rho", statistic="coverage")
```

`VoronoiData` stores physical sites, requested scalar fields and any explicit
periods. It retains sites with missing samples. Storage scales with the gas
selection and the number of fields. Reuse `voronoi` for repeated projections,
gradient reconstruction and rendering to avoid rebuilding the index.
Filtering gas changes the tessellation. A smaller camera crop preserves it.

### Process linear channels

Here `frame` is the linear render from the opening example. For separately
measured bands, pass an ordered mapping of aligned `ImageData` values to
`MultibandImage`. Check the registration of the sky coordinates yourself.
The constructor checks axis labels, units, edges, shape and conversion context.

```python
bands = frame.multiband()
observed = bands.psf(fwhm="500 pc").expose({"R": 1.1, "G": 1.0, "B": 0.9})
noisy = observed.noise(sigma=0.001, seed=42)
restored = codec.decode(codec.encode(noisy))
ratio = restored.ratio("R", "G")
contrast = restored["G"].post.gini()
rgb = restored.to_rgb(white=5, softening=0.03)
```

`expose` applies a dimensionless gain. Gaussian noise is independent by
band name and repeatable across band reorderings. Storage preserves order
and per-band image histories. `color(a, b)` computes −2.5 log₁₀(a/b) on
positive fluxes in compatible units. Physical magnitudes require a common
zero point and calibrated inputs. The velocity colours in this example are
illustrative. Keep linear values for analysis and use `to_rgb` for display.

## Use the same camera for scalar and RGB products

Return to the Cartesian `scene` from the opening example.
An orthographic `Camera` traces parallel finite segments. Center, width and depth are in kpc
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
from pynbodyext.imaging.volume import Camera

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

## Trace the gas cells directly

Use `VoronoiVolume` when `gas["pos"]` stores the generators and each field is an
intensive scalar on those sites. Keep all potentially relevant sites, including
those outside the image. Removing sites changes the tessellation. The following
view uses all 119,065 gas cells in the AGORA snapshot.

```python
from pathlib import Path
import numpy as np
import pynbody
from pynbodyext.imaging.volume import Camera, TransferFunction, VoronoiVolume

source = Path("testdata/arepo/agora_100.hdf5")
sim = pynbody.load(str(source))
sim.physical_units()
gas = sim.gas
center = np.asarray(gas["pos"].in_units("kpc"))[np.argmin(gas["phi"])]
mesh = VoronoiVolume.from_gas(gas, "rho")
camera = Camera(center, [0, 0, 1], (36, 24), 36, (120, 80))
column = mesh.project(camera, field="rho")

indices, dl = mesh.chords(center - [0, 0, 18], center + [0, 0, 18])
print(len(indices), dl.sum(), column.units)
tf = TransferFunction().constant(
    color="orange", weight_field="rho", reference="1e7 Msol kpc^-3"
).opacity("rho", reference="1e7 Msol kpc^-3", strength=0.25)
frame = mesh.render(camera, tf)
frame.draw(white=4, softening=0.09)
```

The central ray has 64 positive-length segments. `indices` selects the original
gas rows. The integral sums density times path length with physical units.
The alternative `statistic="mean"` uses path lengths and optional positive
`weight_field` values. `statistic="coverage"` returns the fraction of the ray
with finite input. Missing samples are transparent. A ray with no finite samples
has zero coverage and a NaN scalar integral.

The index copies coordinates and selected fields. To name arbitrary arrays,
use `VoronoiVolume(positions, rho=density, speed=speed)`. Supply lengths in kpc
or compatible units and one scalar per site. The open tessellation extends
the nearest cell to each ray endpoint, even outside the convex hull.
For a periodic snapshot pass `boxsize=sim.properties["boxsize"]` explicitly
or supply three physical side lengths. Positions with a live conversion
context resolve the cosmological scale factor and Hubble parameter. Keep
positions, fields, camera center and box lengths in the same frame.

The tracer queries a k-d tree at the endpoints and at bisectors of competing
generators. It finds changes of nearest site without a fixed step. Periodic
images of the same site remain distinct during traversal. This reconstructs
the Euclidean tessellation of the supplied generators. Original simulation
faces and gradients are unavailable. Extremely long rays or batches with
millions of crossings may require splitting the path or reducing batch_size.
Use a resolution study for pixel-integrated masses. A pixel-center ray through
a cell does not measure the cell's full projected area.

## Stream an orbit

```python
from pynbodyext.imaging.volume import CameraPath

path = CameraPath.orbit(camera, frames=120, axis=(1, 0, 0))
first = next(path.render(mesh, tf))
rgb = first.to_rgb(white=4, softening=0.09)
print(rgb.shape, path[30].normal)
```

A positive sweep rotates the camera around the axis by the right-hand rule.
The default pivot is the slab center or the midpoint of the central perspective
ray. Give an explicit `pivot` to orbit a chosen point. The final angle is
excluded by default, avoiding a duplicate loop frame. Set `endpoint=True`
for an open arc. A custom `CameraPath([camera_a, camera_b])` accepts cameras
of equal resolution. `path.render` yields frames from Cartesian or Voronoi
volumes with either a fixed transfer function or a function of the camera.
When velocity colors depend on the sightline, recompute the projected field
for each camera. Changing just the transfer function leaves the field fixed.

The [movie example](../examples/animate_volume.py) rotates around the x axis
of a **single** snapshot. Blue, orange and cream windows peak at densities
of 10⁵, 5 × 10⁶ and 2 × 10⁸ Msol/kpc³. All use 0.76 dex Gaussian widths,
density weighting, fixed opacity and the same asinh display stretch.
The 44 × 24.75 kpc view has 36 kpc depth. The following command produces
a six-second loop with FFmpeg and its libx264 encoder on PATH.

```sh
uv run --no-sync python examples/animate_volume.py --width 320 --frames 144 --fps 24 --workers 5 --output agora-orbit.mp4
```

Use `--workers 1` to render one frame at a time. More workers retain additional
batches in memory. Use `movie_frames` to obtain top-down RGB bytes directly
without an encoder. Choose a fresh output filename. To access the new C++
kernels after updating a checkout, [rebuild the extension](../cpp/README.md).
They accelerate ordered crossings, gas transfer coefficients and stellar
attenuation on both grids. Reconstructed Voronoi fields also use native
midpoints, sampling and scalar moments. Older extensions use NumPy or
SciPy for missing kernels. The [AGORA comparison](../benchmarks/README.md)
checks each path on the same snapshot and camera.
Ambiguous Voronoi endpoint ties fall back to SciPy. See
[reconstruction, stars and time sequences](evolving_volumes.md) to add
gradients and stellar sources or follow a run with a fixed camera.

## Choose visual coefficients

TransferFunction builders are immutable. Constant, Gaussian and half-open
top-hat layers add linear RGB emission per kpc. A weight field scales the
response by its ratio to a positive reference. A log Gaussian takes a physical
center and a width in dex. Opacity layers add inverse-kpc absorption, optionally
using log2(1 + field/reference). These coefficients are illustrative.
For calibrated, unit-bearing transport use the separate ray_transfer solver.

A top-hat includes its lower bound and excludes its upper bound. For
example, a layer ending at `"100 pc"` excludes both 100 in a pc field and
0.1 in a kpc field. A resolved value just below that endpoint remains
inside the window. Changing the window leaves scalar integrals unchanged.

Each batch gathers fields once per traversed cell. A slab of thickness L
and optical depth τ contributes its emission rate times L times
(1 − exp(−τ))/τ, with limit one for the last factor at zero. All nearer
slabs attenuate this contribution. Missing inputs make a segment transparent
and remove it from coverage. A zero-weight window can have an undefined
velocity without losing coverage. Empty rays are black with transmittance
one and coverage zero. Inspect `frame.rgb` before display clipping.
`frame.to_rgb(white=5, softening=0.03)` applies an asinh stretch to the
peak channel. Use the same display limits when comparing frames.
