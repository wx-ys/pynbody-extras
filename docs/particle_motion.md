# Preview particle motion, camera rigs and resumable frames

[简体中文](particle_motion.zh-CN.md) · [Visualization](../pynbodyext/viz/README.md) · [Particle previews](particle_previews.md) · [Time sequences](evolving_volumes.md)

Use `viz.ParticleMotion` to draw a moving particle at a single intermediate
position. Use `viz.VolumeSequence` to blend rendered images. Reserve physical
measurements for the original simulation outputs.

## Match particles in physical time

In this example particle 7 moves to the right by 4 kpc over 1 Gyr. Particle
8 only appears in the first snapshot. At the midpoint particle 7 contributes
one central peak, while the display weight of particle 8 falls to one half.

```python
import numpy as np
from pynbodyext import viz

start = {"iord": [7, 8], "pos": [[-2, 0, 0], [-3, 0, 0]], "mass": [1, 2]}
stop = {"iord": [7], "pos": [[2, 0, 0]], "mass": [1]}
motion = viz.ParticleMotion(
    [(0, start), ("1000 Myr", stop)], fields={"mass": "Msol"}, missing="fade"
)
cam = viz.Camera((0, 0, 0), (0, 0, 1), (7, 1), 2, (7, 1))

def preview(state):
    layer = viz.particles(state, weight="motion_weight", color=(1, 0, 0))
    return layer.preview(cam, exposure=0.5)

middle = motion.at("500 Myr")
np.testing.assert_allclose(middle["pos"][:, 0], [0, -3])
np.testing.assert_allclose(middle["motion_weight"], [1, 0.5])
images = [preview(state) for state in motion.frames([0, 0.5, 1])]
np.testing.assert_allclose(images[1][0, [0, 3], 0], 1 - np.exp(-0.5))
```

- Supply a single particle family, a mapping, a
  [ParticleSample](../pynbodyext/extensions/properties/trajectories.py) result
  or a zero-argument loader at each time. Use unique integer IDs in a stable
  namespace. Set `id_field` for a custom source column. Output IDs use `iord`.
  A sampled result uses only its present rows. For changing gas cells, equal
  IDs alone cannot establish the identity of the same material.
- Use increasing physical times in Gyr. All positions must share an origin
  and orientation. Bare coordinates are kpc. Request scalar fields with
  explicit units such as `{"mass": "Msol", "smooth": "kpc"}`. For equal
  intensity without a mass column, pass `intensity=None` to `viz.particles`.
- `frames(times)` validates the schedule before loading. It keeps up to two
  prepared epochs and reuses each adjacent ID match. Loaders avoid holding
  every snapshot in memory. Output arrays are independent copies. At exact
  epochs the source row order is retained. Between epochs shared IDs use
  left-hand order. The default `missing="drop"` omits one-sided IDs. With
  `"fade"`, disappearing rows follow the shared rows, then appearing rows.
  Their coordinates stay fixed and only `motion_weight` fades. Pass this
  column as a weight explicitly.
- `method="linear"` uses the fractional time between adjacent snapshots.
  `method="hermite"` uses cubic positions with endpoint velocity constraints.
  Supply `vel` in km/s as the derivative of the same physical coordinates.
  Check the expansion, bulk motion and rotation of the chosen frame before
  using peculiar velocities. Cubics can overshoot. Scalars interpolate
  linearly in both modes. These display samples carry no conservation guarantee.
- `boxsize` specifies one constant physical length or three periods in kpc.
  The shortest periodic displacement assumes motion below half a period
  per axis. Ties take the negative direction. All positions wrap to
  `[0, boxsize)`. A camera spanning a seam needs suitably recentered points.

## Observe six faces or two eyes

Use the same measured scene for every camera. Each cubemap face is a 90°
perspective detector with the radial range of the input camera. The six
faces cover 4π sr. The top face points its upper edge towards the back,
and the bottom face points its upper edge towards the front.

```python
sky = viz.Camera.panorama([0, 0, 0], [0, 0, 1], 2, (64, 32), near=0.1)
faces = viz.cubemap(sky, resolution=16)
volume = viz.grid({"rho": np.ones((1, 1, 1))}, edges=([-4, 4],) * 3)
scene = viz.scene(volume)

def column(camera):
    request = viz.view(camera).integral("rho", name="column")
    return scene.observe(request).image("column").data

for face in faces.values():
    np.testing.assert_allclose(column(face), 2)
left, right = viz.stereo(faces["front"], baseline="100 pc")
np.testing.assert_allclose(right.center - left.center, 0.1 * sky.horizontal)
```

Stereo offsets two parallel perspective cameras along the detector's
horizontal direction. The symmetric optics give zero disparity at infinity.
If rounding changes the displacement vector by more than 1% of the
baseline, recenter the data and camera before calling `stereo` again.
These radial views work with scenes that accept perspective cameras. The
particle preview above uses an orthographic detector.

## Resume a frame sequence

Choose a new output directory for each sequence. Pass a camera path, a
camera timeline or a list of JSON settings. A timeline records the physical
time, source indices, interpolation fraction and camera for every sample.
The following example continues the particle workflow.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

frames = [{"time_gyr": time} for time in (0, 0.5, 1)]
recipe = {
    "source": "two-particles-v1",
    "camera": cam.to_dict(),
    "renderer": "red-fade-v1",
    "exposure": 0.5,
}

def draw(item):
    return preview(motion.at(item["time_gyr"]))

with TemporaryDirectory() as tmp:
    output = Path(tmp) / "motion-frames"
    files = viz.write_frames(output, frames, recipe=recipe, render=draw)
    np.testing.assert_allclose(np.load(files[1], allow_pickle=False), images[1])
    viz.write_frames(output, frames, recipe=recipe, render=draw, resume=True)
```

For a real sequence, replace the temporary directory with a persistent path.
After an interruption repeat the call with `resume=True`. Use a single
writer. The directory contains `frames.json`, one numeric `.npy` file per
frame and a SHA-256 digest per file. A changed schedule or recipe is rejected.
Missing or damaged frames are rendered again. Include every input version
and display setting in the recipe. The writer cannot detect changes in
source buffers or callback code. Use a measured Observation and its storage
adapter when you need units, provenance and scientific data.
