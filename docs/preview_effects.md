# Preview particles, relief and bright linear colours

[简体中文](preview_effects.zh-CN.md) · [Scene and camera guide](../pynbodyext/viz/README.md) · [Inspect a ray](observation_panels.md)

The three functions below return new display arrays in row, column order. They leave particle columns, measured maps and stored bands untouched. Use the original measurements for statistics and export. The examples run with NumPy alone as the display backend.

## Compare points with smoothed particles

```python
import numpy as np
from pynbody.array import SimArray
from pynbodyext import viz

rng = np.random.default_rng(466)
pos = SimArray(rng.normal(size=(2000, 3)), "kpc")
mass = SimArray(rng.uniform(1, 3, len(pos)), "Msol")
h = SimArray(rng.uniform(60, 160, len(pos)), "pc")
cam = viz.Camera((0, 0, 0), (0, 0, 1), (8, 6), 6, (256, 192))
points = viz.particle_preview(cam, pos, mass)
smoothed = viz.particle_preview(cam, pos, mass, smooth=h)
assert points.shape == smoothed.shape == (192, 256)
```

Use an orthographic camera. Positions and masses are physical kpc and solar masses by default. Each array holds projected mass per square kpc. Display it with `imshow(..., origin="lower")`. Particle centres on the near face count. Those on the far face do not. Choose periodic images or shift a cutout to the camera frame yourself.

- The default puts each point in one pixel. The detector includes its lower edges and excludes its upper edges. The GPU transforms camera-relative positions in float32. NumPy rechecks points close to pixel or slab boundaries and sums masses in float64 on either path.
- Supply a positive `smooth` for every particle or one shared length such as `"100 pc"` to sample pynbody's projected cubic spline at pixel centres. The transverse support extends to twice the smoothing length. Include sources outside the detector whose support reaches it. The depth selection applies to particle centres before projecting the whole kernel. It does not integrate partial kernels at the near and far faces.
- The projected kernel uses the same sampled table as the [SPH bin queries](../pynbodyext/calculate/bins/README.md). A narrow footprint between pixel centres can vanish. Coarse sampling can also overestimate a peak. Neither the summed image nor a subsample rescaled by its sampling fraction guarantees the selected mass.

The smoothed preview limits each particle block to 65,536 sources. It subdivides again by projected footprint, targeting at most 524,288 candidate pairs per batch or a single full detector for a very wide kernel. The NumPy path scatters to pixels. The device builds each pixel from candidates for its 8 by 8 tile. The source columns and output image still reside in memory. A very large smoothing length increases work even with bounded intermediate arrays.

## Shade a density peak and retain highlights

```python
from pynbodyext import viz
import numpy as np

x, y, z = np.indices((12, 8, 6))
rho = 1.0 + np.exp(-((z - x / 3 - y / 6) ** 2))
cube = viz.grid({"rho": rho}, axes=("x", "y", "z"),
                edges=(np.arange(13), np.arange(9), np.arange(7)))
cam = viz.Camera((6, 4, 3), (0, 0, 1), (12, 8), 6, (12, 8))
tf = viz.TransferFunction().constant(color="steelblue")
obs = viz.scene(cube).observe(viz.view(cam).peak_depth("rho").render(tf))
depth = obs.image("rho_peak_depth")
linear = viz.hdr_rgb(obs.to_frame(), white=2)
relief = viz.surface_rgb(depth, color=linear, light=(-1, 2, 3), ambient=0.25)
assert relief.shape == (8, 12, 3)
assert linear.max() > 1
```

`peak_depth` locates the first maximum along the ray. A change of the dominant structure between neighbouring pixels can look like a cliff. Inspect the ray profile before interpreting a feature. This shading visualizes depth slopes. It does not infer a physical boundary, temperature or illumination.

Use orthographic depths increasing away from the observer. Provide compatible lengths for depth and both axes, or leave all three unlabelled in one common numerical frame. The light direction points right, up and towards the observer for positive components. Secant slopes use the actual pixel centres. A missing neighbour gives a one-sided estimate, an isolated sample has zero slope, and missing depths stay black. Set `exaggeration=0` for a flat surface. Supply one RGB triplet or an aligned RGB array.

`hdr_rgb` divides linear channels by a positive white point. Negative and nonfinite channels become dark. Values above one survive. Use an HDR-capable output path to retain those highlights. Standard Matplotlib RGB display clips them. For a bounded display use the existing `obs.to_frame().to_rgb(white=..., softening=...)`. Keep the same white point across a sequence.

## Choose a device

Both `pynbodyext-core[gpu]` and `pynbodyext[gpu]` provide optional wgpu support. Follow the [installation guide](../README.md#installation) for the uv workspace. The device also needs a working WebGPU adapter and driver.

| Keyword on any of the three functions | Behaviour |
| --- | --- |
| `backend="numpy"` | Default. No GPU import or driver access. |
| `backend="gpu"` | Run the compute shader. A missing driver or failed dispatch raises an error. |
| `backend="auto"` | Try the shader. Warn and fall back to NumPy on device failure. Invalid arguments still raise. |

The GPU paths use float32. SPH summation and values near kernel table boundaries can differ from NumPy. Very small or large scales may exceed the device's range. For small images and simple colour scaling, device transfer and pipeline setup can cost more than the computation. Compare warm, end-to-end calls on the same inputs before choosing a backend. No GPU is needed for a full scientific observation.

### Compare end-to-end time

Run `uv run --no-sync python benchmarks/compare/viz_preview.py` with the gpu extra.
Use `--smoke --repeats 1` for a small device check. The [benchmark](../benchmarks/compare/viz_preview.py)
uses a fixed seed and reports time including transfers. Here are five-pair warm
medians at 1024 × 512 on Windows, Intel Iris Xe with Vulkan, wgpu 0.31.1,
NumPy 2.3.5 and two CPU threads. Relative L1 is the sum of absolute errors
divided by the sum of absolute NumPy values.

| Operation | NumPy (ms) | GPU (ms) | Relative L1 |
| --- | ---: | ---: | ---: |
| 1,000,000 points | 112.05 | 54.10 | 0 |
| 50,000 points | 6.69 | 16.89 | 0 |
| 50,000 smoothed particles | 482.44 | 87.87 | 1.42 × 10⁻⁷ |
| Surface lighting | 47.64 | 37.94 | 4.51 × 10⁻⁸ |
| Linear HDR | 12.04 | 23.48 | 2.15 × 10⁻⁸ |

The point projection break-even size depends on the device. In this run the
smaller point sample and HDR were faster with NumPy. These are display timings.
They do not predict the time to trace an entire scientific observation.

### Narrow kernels and numerical limits

The host computes each particle's displacement from its closest pixel centre in float64. The shader then adds differences of pixel indices times the pixel spacing. This keeps a tiny displacement from disappearing when the coordinates themselves need most of the float32 precision. If the smoothing length or the factor `mass / smooth²` falls below normal float32 range, use NumPy or let `auto` warn and retry.

The [regression tests](../tests/test_viz_effects.py) compare kernels at and near pixel centres on 33 × 31 and 34 × 32 detectors. For an 8 × 6 kpc field and a particle of 0.001 solar masses exactly at the central sample with a smoothing length of 10⁻⁸ kpc, the 33 × 31 peak agreed with NumPy to a relative difference of 2.1 × 10⁻⁸ on Intel Iris Xe using Vulkan and wgpu 0.31.1. This checks the value **at a sampled point**. A kernel this narrow between pixels can still be entirely missed. The comparison supplies no general accuracy bound for a different grid or device.
