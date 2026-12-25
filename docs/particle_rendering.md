# Colour particles and explore a remote preview

[简体中文](particle_rendering.zh-CN.md) · [Worked example](../examples/particle_observations.py) · [Performance](particle_scaling.md) · [Finite SPH rays](sph_cameras.md) · [Motion and camera rigs](particle_motion.md)

Run `uv run --no-sync python -X utf8 examples/particle_observations.py --output .cache/particles.png` from the repository root. The synthetic disc needs no snapshot. The top row shows gas colours and a second stellar layer. The bottom row measures gas surface density and mass-weighted temperature. Grey indicates no sampled support in the lower maps.

## Choose the order of operations

Use `viz.bivariate` to colour two measured maps. For a mixture along the line of sight, choose each particle's colour first. In this example the blue and red particles overlap. Their mass ratio is two to one. The intermediate green colour contributes nothing.

```python
import numpy as np
from pynbodyext import viz

gas = {"pos": np.array([[0, 0, 0], [0, 0, 0]]), "mass": np.array([2., 1.]),
       "temp": np.array([1e4, 1e7]), "smooth": np.array([0.3, 0.3])}
cam = viz.Camera((0, 0, 0), (0, 0, 1), (4, 2), 2, (64, 32))
style = dict(smooth="smooth", color="temp", scale="log", limits=(1e4, 1e7),
             cmap=[[0, 0, 1], [0, 1, 0], [1, 0, 0]])
scene = viz.particles(gas, **style)
raw = scene.linear(cam)
np.testing.assert_allclose(raw[..., 2], 2 * raw[..., 0])
assert raw[..., 1].max() == 0
stars = {"pos": [[0.5, 0, 0]], "mass": [0.3]}
both = scene.add(stars, color=(1, .8, .5), brightness=.5)
rgb = both.image(cam, exposure=.1, min_radius_px=.8)
assert isinstance(rgb, viz.RGBImage) and rgb.shape == (32, 64)
```

Use one physical frame and supply periodic images explicitly. The preview borrows the source and reads it on each projection. Positions and smoothing lengths are in kpc, mass defaults to Msol. Choose `intensity=None` for a unit signal or name a nonnegative column. Multiply it by a dimensionless `weight` field and a layer brightness if needed. Convert columns with `intensity_unit` and `color_unit`. Set the same physical scales across inputs. Bare arrays already use the selected units.

- For `color`, supply a constant RGB triple, an array of triples, a named RGB field, or a scalar field name. RGB values are dimensionless in [0, 1]. A scalar uses a named map such as `"inferno"` or the linearly interpolated RGB table above. Logarithmic inputs must be positive. Limits are in the chosen colour unit. Omit limits on a single population to use its full range, with constant values at the midpoint.
- `linear` sums channel weights per square kpc in [y, x, RGB] order. `preview` applies `1 - exp(-exposure * linear)` once per channel. `image` retains the extent and returns registered pixels for `viz.panels`. Colours are display proxies. For stellar population luminosity and foreground extinction see [stellar photometry](conservative_starlight.md).
- Orthographic point assignment includes the lower and near boundaries. It excludes upper and far boundaries. A smoothed preview clips centres in depth and samples the entire projected cubic spline at pixel centres. With `min_radius_px=p`, use `hypot(h, p * max(dx, dy))` in place of h. A point uses h = 0 in this formula. Widening reduces flicker and changes local weights. Sampling gives no guarantee of discrete mass conservation. Use [finite SPH rays](sph_cameras.md) to clip a kernel at the near and far faces.

## Read blocks and combine ranks

Use a factory which returns a fresh iterator on every camera change. Supply per-particle arrays as named fields. Fix scalar colour limits across blocks. A filter keeps values in [low, high) in the original physical column scale before display unit conversions. It masks the signal after colour calibration. Multiple filters apply together to every layer.

```python
def blocks():
    for i in range(2):
        yield {key: value[i:i+1] for key, value in gas.items()}

stream = viz.particles(blocks, **style)
np.testing.assert_allclose(stream.linear(cam), raw)
cold = stream.preview(cam, cuts={"temp": (1e3, 1e5)})
assert cold[..., 0].max() == 0 and cold[..., 2].max() > 0
```

Use [iter_hdf5_particles](../pynbodyext/extensions/properties/particle_chunks.py) inside the factory for datasets on disk. Map the stored names to pos, mass and the fields selected in your style. With [iter_arepo_particles](../pynbodyext/products/arepo.py), rename the returned native columns and provide a valid smoothing length per particle. Retain kernels that reach in from beyond the field. Centre-based reader cuts may exclude those kernels. Input memory then scales with the supplied block. The full detector and reduction buffers remain resident.

If your application already owns an MPI communicator, call `stream.linear(cam, comm=comm)` on every rank. Partition the rows or files exactly once across ranks. Even a rank with no work must enter the same call with an empty iterator. Use identical layer settings, column scales, filters and camera. A small `allgather` reports local failures and compares settings before a float64 `Allreduce` sum. Every rank receives the complete image. `preview(..., comm=comm)` applies exposure locally after that sum. This collective supports additive signals only. The package does not start MPI or redistribute input shards. Test the worker configuration on your own interconnect.

For wide kernels try `multiresolution=True`. Compare NumPy and the optional WebGPU backend on the same camera with [the benchmark](particle_scaling.md). Small images and extra device dispatches can make a GPU slower.

## Move the camera from another process

This loopback example uses the same binary pipes as an SSH session. It requests the synthetic gas disc from a worker and applies a temperature filter. Remove the comment on the show call for a GUI session.

```python
import subprocess
import sys
from pynbodyext import viz

command = [sys.executable, "-X", "utf8", "examples/particle_observations.py", "--serve"]
with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
    client = viz.RemoteParticles(worker.stdout, worker.stdin)
    camera = viz.Camera((0, 0, 0), (0, .55, 1), 18, 12, 256)
    viewer = viz.explore_particles(client, camera, exposure=4e-7,
                                   preview_size=96, min_radius_px=.85)
    viewer.select(temp=(1e3, 1e5))
    viewer.rotate(15, 10)
    assert viewer.refine().shape == (256, 256, 3)
    viewer.select()
    # viewer.show(block=True)
    viewer.disconnect()
    worker.stdin.close()
    assert worker.wait(timeout=30) == 0
```

For a remote host, replace the command with `["ssh", "-T", "cluster", "python -X utf8 /path/to/worker.py"]` using your existing SSH profile and the interpreter from the remote project environment. A worker loads the chosen source and calls `viz.serve_particles(scene, filters=("temp",), max_side=2048, backend="auto")`. Keep stdout for the binary protocol and send logs to stderr. Use a private authenticated transport. The package opens no network listener and accepts no executable instructions or file paths. Filter names come from the worker's allowlist.

Drag to rotate, Shift-drag to pan, double click to centre in the image plane, scroll to zoom and press 0 to return home. Use `viewer.set_exposure(1e-6)` to change brightness. The idle timer requests the full display resolution. Requests are synchronous. The worker sends RGB8, so the local floats have 1/255 steps. Keep the worker alive until the last draw, then disconnect and close its input. After a broken stream create a new connection. For measured maps and replay use [the scientific explorer](interactive_observations.md).
