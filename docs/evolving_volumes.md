# Reconstruct gas, add stars and follow snapshots

[简体中文](evolving_volumes.zh-CN.md) · [Camera and transfer functions](volume_rendering.md) · [Runnable example](../examples/evolve_volume.py) · [Design](adr/0041-evolving-volume-scenes.md)

## One snapshot

Use the local pynbody AREPO test data. The example keeps the particles
in physical coordinates and moves the camera center to the stellar median.
Keep every relevant generator, since a generator outside the view can
still own part of a ray inside the view.

```python
from pathlib import Path
import numpy as np
import pynbody
from pynbodyext.imaging.volume import (
    Camera, JointScene, StellarLayer, TransferFunction, VoronoiVolume,
)

source = Path("testdata/arepo/agora_100.hdf5")
sim = pynbody.load(str(source))
sim.physical_units()
center = np.median(np.asarray(sim.s["pos"].in_units("kpc")), axis=0)
camera = Camera(center, [0, -0.72, 0.694], (26, 16.25), 18, (128, 80))

cells = VoronoiVolume.from_gas(sim.gas, "rho")
gas = cells.with_gradients("rho", neighbors=12)
column = gas.project(camera, field="rho")
stars = StellarLayer.from_stars(sim.s, reference="1e4 Msol", color="#ffca80")
tf = TransferFunction().constant(
    color="steelblue", weight_field="rho", reference="1e7 Msol kpc^-3"
).opacity("rho", reference="1e7 Msol kpc^-3", strength=0.12)
scene = JointScene(gas, stars)
frame = scene.render(camera, tf, batch_size=512)
frame.draw(white=13, softening=0.8)
```

The same operation is available as `gas.render(camera, tf, stars=stars)`.
Use JointScene to attach the sources for a CameraPath or VolumeSequence.
Cartesian VolumeData also accepts stellar sources. The original gas-only
calls and saved measurements are unchanged.

### Choosing a reconstruction

- `cells` retains the original piecewise constant field. Use it as a reference.
- `with_gradients("rho")` fits the differences to the nearest 16 neighbours
  by normalizing each equation by its baseline length. Unconstrained
  directions have zero derivative. No stored AREPO gradients are required.
- `with_gradients(gradients={"rho": grad}, reference_points=centroids)`
  uses supplied derivatives with shape (N, 3) in field units per physical
  kpc or convertible units. The reference points default to the generators.
  Supply the centroids if that is where the values are defined.
- Limiting is on by default. Supplied fields are clipped to local extrema.
  For fitted fields, a slope times the longest usable baseline cannot exceed
  the smaller of the two margins to a local extremum. The fitted field is
  also clipped to that symmetric range. This flattens extrema and reduces
  contamination of diffuse cells by very dense neighbours. `limit=False`
  permits unbounded extrapolation, including negative densities.
- `project` integrates the clipped linear profile piece by piece, including
  the cross term for a linear weight. For RGB the transfer can be nonlinear.
  `gas.render(camera, tf, stars=stars, samples_per_cell=8)` evaluates eight
  subsegment midpoints per chord. The default is four on reconstructed fields.
  Increase this number and check convergence for steep windows.

Neither a local fit nor center sampling guarantees conservation of the
original cell mass. Check the constant-field map, pixel resolution and
reference points separately. For the A1 comparison, limiting only to the
local extrema allowed dense clumps to dominate diffuse neighbours. See the
[numerical checks](https://github.com/wx-ys/pynbody-extras/blob/b06fdefa70d54fbc06ac57bb515a834eb210f6c8/docs/work/FEAT-0052/handoff.md) for the remaining difference.
For a bounded domain or a periodic mesh, [conservative reconstruction](conservative_starlight.md)
keeps each cell integral by centering the slope on the measured volume
centroid. The same guide covers stellar populations and three-band dust.

### Light and depth

`StellarLayer(positions, rgb)` accepts paired (N, 3) arrays with bare positions
in kpc and nonnegative linear detector intensities. The convenience constructor
uses the weight divided by a positive reference, multiplied by a color and
strength. A mass proxy is illustrative. There is no population synthesis,
scattering or automatic inverse-square dimming.

Each star deposits bilinear weights among adjacent pixel centers. The
signal from sources inside the detector is preserved at the edges. Each
pixel attenuates its share by the optical depth from the camera to the
source, including the partial gas segment at the stellar depth. Perspective
depth is radial. Unknown gas is transparent. Star light never changes the
gas coverage or transmittance. For periodic gas, include any stellar images
you want to see explicitly.

### Native geometry

[Rebuild the optional C++ extension](../cpp/README.md) for accelerated
Voronoi tracing. The index owns its generator data. It uses the public
spatial permutation of a SciPy k-d tree and traverses its own bounds.
Older installations and ambiguous endpoint ties use the SciPy fallback.
Local gradient fits use SciPy and NumPy. The physical ray outputs keep the
same generator IDs, traversal order and kpc units.

## Follow one simulation through time

Pass ordered paths from the same run. The example accepts single-file,
non-comoving AREPO HDF5 snapshots in a common coordinate frame. It reads
the simulation time as Header/Time times UnitLength_in_cm divided by
UnitVelocity_in_cm_per_s, then converts seconds to Myr. It rejects
cosmological runs. For those runs pass independently verified cosmic ages
to VolumeSequence. Do not pass scale factors as ages.

```python
from functools import partial
from pathlib import Path
from examples.evolve_volume import elapsed_time, fixed_camera, load_scene, transfer_function
from pynbodyext.imaging.volume import VolumeSequence

def snapshot_views(files: list[Path]):
    series = VolumeSequence((elapsed_time(p), partial(load_scene, p)) for p in files)
    camera = fixed_camera(files[0], width=416)
    for frame in series.render(camera, transfer_function(), batch_size=512):
        print(frame.time.in_units("Myr"), frame.source_indices, frame.is_snapshot)
        yield frame.to_rgb(white=13, softening=0.8)
```

Times must increase strictly. Bare numbers are Gyr. With a unit-bearing
vector use `VolumeSequence.from_times(times, loaders)` to preserve the time
unit before indexing. The zero-argument loaders release each scene after
rendering. Supplying already built scenes keeps them resident.

Replace the paths below with your local files. To output one PNG per input
epoch, omit `--dissolve-frames`. To compare constant values add `--constant`.
Use a fresh output directory. The movie option needs FFmpeg with libx264.

```sh
uv run --no-sync python examples/evolve_volume.py run/snapshot_005.hdf5 run/snapshot_006.hdf5 run/snapshot_007.hdf5 run/snapshot_008.hdf5 run/snapshot_009.hdf5 run/snapshot_010.hdf5 --width 416 --dissolve-frames 121 --fps 20 --output joint-movie
```

In movie mode, only epochs that coincide with an output time also get
snapshot PNGs. The example holds the camera and display stretch fixed.
Linear dissolves use the elapsed fraction of each interval before display
stretching. At most two adjacent rendered inputs are cached. `is_snapshot`
distinguishes single-source frames, `source_indices` names their zero-based
inputs and `fraction` gives the weight of the later image. A blend is a
presentation frame. Do not use it to measure a particle trajectory, mass
flux or a physical intermediate state.
