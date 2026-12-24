# Scale an orthographic particle preview

[简体中文](particle_scaling.zh-CN.md) · [Scalar particle previews](particle_previews.md) · [WebGPU](preview_effects.md) · [Visualisation](../pynbodyext/viz/README.md)

For a fixed camera, start with `scene.linear(camera)` on the full selection.
This produces a float64 array in `[row, column, RGB]` order. It sums linear
display weights per square kpc. Apply exposure after combining all layers
and input blocks. Use a scientific observation or an SPH bin query for
measurements.

## Select the visible particles

A centre-only cut can remove light along the frame. Here a particle at
x = 2.1 kpc contributes from outside the detector, which ends at x = 2 kpc.
The index returns original row numbers. Apply them to every input column.

```python
import numpy as np
from pynbodyext import viz

camera = viz.Camera([0, 0, 0], [0, 0, 1], (4, 2), 2, (128, 64))
source = {
    "pos": np.array([[2.1, 0, 0], [0, 0, 0], [0, 0, 1], [8, 0, 0]]),
    "mass": np.array([3., 1., 7., 9.]),
    "h": np.array([0.2, 0.04, 0.5, 0.2]),
    "rgb": np.array([[1., 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0]]),
}
index = viz.SpatialIndex(source["pos"], support=2 * source["h"], seed=17)
rows = index.camera(camera)
assert sorted(rows) == [0, 1]
np.testing.assert_array_equal(index.camera(camera, fraction=0.5), rows[:1])
selected = {key: field[rows] for key, field in source.items()}
scene = viz.particles(source, smooth="h", color="rgb")
visible = viz.particles(selected, smooth="h", color="rgb")
linear = scene.linear(camera)
np.testing.assert_allclose(visible.linear(camera), linear)
assert linear[:, -1, 0].max() > 0
```

The index first tests occupied cells against the world-axis bounds of the
rotated slab, expanded by the largest support in each cell. For individual
particles it uses the centre depth in `[-depth/2, depth/2)` and intersects
the projected disk with the detector rectangle. A point belongs to the
left and bottom edges and is excluded on the top and right. A disk can
intersect the frame while missing every pixel centre.

- For `min_radius_px=p`, use support `2 * np.hypot(h, p * max(dx, dy))`.
  Here `dx` and `dy` are the detector pixel sizes in kpc. For a broadened
  point, set `h=0`. Rebuild the index after changing the effective support,
  positions, order or membership.
- At a fixed pose, increasing `fraction` extends a seeded sample. Partial
  samples can miss rare colours and change the brightness. Avoid rescaling
  them by the inverse fraction for quantitative use. Pass the same explicit
  colour limits to the full and indexed views when mapping scalar values.
- For a periodic index, each source row refers to one nearest image along
  each simulation axis. The index returns no shifted coordinates. For
  example, with a 10 kpc box, shift the selected rows before projecting them.

```python
box = 10.0
xyz = np.array([[9.9, 0., 0.], [5., 0., 0.]])
rows = viz.SpatialIndex(xyz, boxsize=box).camera(camera)
delta = xyz[rows] - camera.center
shifted = camera.center + delta - box * np.floor(delta / box + 0.5)
np.testing.assert_allclose(shifted, [[-0.1, 0, 0]])
```

Offsets use the interval `[-L/2, L/2)` per axis. To display several copies
of a box, explicitly repeat and shift the coordinates and matching columns.
Leave `boxsize` unset when indexing the resulting rows.

## Choose a projection method

The NumPy point path finds one pixel for all three channels. The SPH path
groups up to 65,536 sources per block, rejects disks outside the detector
and shares one set of particle–pixel pairs and cubic spline weights across
all channels. Each batch targets 524,288 candidate pairs or one very broad
kernel's footprint, whichever is larger. Supplying an in-memory array
keeps the input resident. Use a fresh block iterator per projection to
bound the input reads as well.

With `backend="gpu"`, WebGPU finds point pixels and NumPy resolves
ambiguous edges. The SPH shader sums RGB together from the candidate list
of each 8 × 8 tile. Device arithmetic uses float32. The host accumulates
returned batches in float64. With `backend="auto"`, a failed device
dispatch warns and retries the affected input block in NumPy. The
default `backend="numpy"` needs no graphics driver.

Enable `multiresolution=True` for a display approximation when a few
kernels cover many pixels. Define `d = max(dx, dy)`. A kernel with
`h < 8*d` stays on the original grid. Wider kernels use the largest power
of two `f` for which `4*f*d <= h` and the shorter detector side contains
at least `4*f` pixels. Each kernel belongs to one level. Each coarser
grid is centred on the camera and has `ceil(n/f) + 2` samples per axis,
including one extra sample on each side. Bilinear interpolation at the
original physical pixel centres reconstructs each level before summation.
Interpolation can alter peaks and integrated brightness. Compare the same
scene without coarsening before choosing a display setting.

## Reproduce a timing comparison

```sh
uv run --no-sync python benchmarks/compare/particle_projection.py --gpu --repeats 5
```

Omit `--gpu` for a CPU-only run. Add `--smoke --repeats 1` for a short
check. The [benchmark](../benchmarks/compare/particle_projection.py)
starts with precomputed linear weights and times the projection, including
device transfers and readback. It compares each result with the three
separate NumPy scalar previews. Relative L1 is the sum of absolute
differences divided by the sum of the absolute reference values.

One Windows run used Python 3.11.15, pynbody 2.8.0, NumPy 2.3.5, two CPU
threads and Intel Iris Xe with Vulkan and wgpu 0.31.1. The 256 × 160
detector saw 4,916 of 16,384 input particles. Of the inputs, 256 had
smoothing lengths between 8 and 22 pixel widths. Index construction took
3.89 ms and is excluded from the indexed row. Querying and gathering rows
are included. Times are medians of five interleaved runs after warm-up.

| Projection | Time (ms) | Traced peak (MiB) | Relative L1 |
| --- | ---: | ---: | ---: |
| Three scalar NumPy calls | 180.46 | 26.62 | 0 |
| Shared RGB NumPy | 69.70 | 31.82 | 4.23 × 10⁻¹⁷ |
| Indexed RGB NumPy | 62.09 | 31.40 | 6.84 × 10⁻¹⁷ |
| Multiresolution NumPy | 37.31 | 19.77 | 2.33 × 10⁻⁴ |
| Shared RGB WebGPU | 26.61 | 3.85 | 4.44 × 10⁻⁸ |
| Multiresolution WebGPU | 67.68 | 3.52 | 2.33 × 10⁻⁴ |

Shared NumPy reduced elapsed time and increased traced peak allocations in
this sample. Coarsening slowed the device path. The separate memory pass
uses Python's `tracemalloc`, which can miss native and device allocations.
Both timing and error depend on the scene, detector and device.
