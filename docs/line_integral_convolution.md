# Read vector fields with line integral convolution

[简体中文](line_integral_convolution.zh-CN.md) · [Camera vectors](vector_views.md) · [Imaging](../pynbodyext/imaging/README.md)

Line integral convolution (LIC) draws the local orientation of a vector field everywhere a map has support. A symmetric kernel gives the same result after reversing every vector. Use a signed colour map or arrows to show which way the gas moves.

## Try a rotating field

```python
import numpy as np
from pynbodyext import viz
from pynbodyext.imaging.image import line_integral_convolution

# Solid-body rotation in the detector plane
y, x = np.mgrid[-40:40, -60:60] + 0.5
u = viz.ImageData(-y, extent=(-6, 6, -4, 4), x_units="kpc", y_units="kpc", units="km s^-1")
v = u.with_data(x)
texture = line_integral_convolution(u, v, steps=16, step=0.8, seed=42)
assert texture.shape == (80, 120) and texture.units is None

speed = u.with_data(np.hypot(x, y))
panel = viz.panels({"speed": speed, "u": u, "v": v}, fields=["speed"])["speed"]
layer = panel.lic("u", "v", steps=16, step=0.8, seed=42, alpha=0.35)
np.testing.assert_allclose(layer.get_array(), texture.data)
panel.vectors("u", "v", step=12)
```

The numerical [function](../pynbodyext/imaging/image/lic.py) returns a separate scalar ImageData. The [panel layer](../pynbodyext/plot/panels/layers.py) overlays a grey texture with a 2–98 percentile stretch and leaves the original colour bar attached to the measured field. Use `layer.set_visible(False)` to inspect the colours alone. With a registered orthographic camera, `panel.lic("vx", "vy", "vz")` also accepts world components measured with identical support and weights.

## Bind a recipe to two bin columns

First centre the gas, subtract its systemic velocity, rotate positions and velocities together, and select the desired line-of-sight depth. The code assumes the disc normal is +z, the screen is x–z and the gas has a mass column.

```python
from pynbodyext.calculate import Bin1D
from pynbodyext.extensions.posts.lic import LineIntegralConvolution

x = Bin1D("x", "-20 kpc", "20 kpc", 400)
z = Bin1D("z", "-12 kpc", "12 kpc", 240)
source = (x @ z).select("vx.mean@mass", "vz.mean@mass")
op = LineIntegralConvolution("vx.mean@mass", "vz.mean@mass", seed=42)
plan = op(source)
```

Use `plan(gas)` for the texture or `op.apply(source(gas))` on a detached selection. One [value Post](../pynbodyext/extensions/posts/lic.py) captures both names in the recipe. An ImagePost receives one scalar map and its settings must be static. The same value Post can select two names on an Observation. No second calculator is stored as a setting. For live bins pass both fields directly to `line_integral_convolution`. Typed fields change from (x, y) to [y, x] once. Empty bins with undefined means remain holes.

## Observe an edge-on galaxy

Prepare a Cartesian or Voronoi volume called `volume`. Use physical kpc and peculiar velocities in km/s. Rotate the magnetic vector with the same basis as velocity. For each cell compute `vr = dot(r, v) / norm(r)` after centring and bulk subtraction, masking the origin. Compute `babs = norm(B)` before projecting. Include every Voronoi generator capable of affecting a ray.

```python
from pynbodyext import viz

cam = viz.Camera((0, 0, 0), (0, -1, 0), (80, 60), 12, (640, 480), north=(0, 0, 1))
request = (
    viz.view(cam)
    .vector("vel", components=("vx", "vy", "vz"))
    .vector("mag", components=("bx", "by", "bz"))
    .mean("vel.horizontal", weight="rho", name="u")
    .mean("vel.vertical", weight="rho", name="v")
    .mean("mag.horizontal", weight="rho", name="bu")
    .mean("mag.vertical", weight="rho", name="bv")
    .mean("vr", weight="rho", name="radial")
    .mean("babs", weight="rho", name="strength")
)
obs = viz.scene(volume).observe(request)
grid = viz.panels(obs, fields=["radial", "strength"],
                  styles={"radial": {"cmap": "RdBu_r", "vmin": -240, "vmax": 240},
                          "strength": {"cmap": "magma", "norm": "log"}})
grid["radial"].lic("u", "v", seed=274)
grid["strength"].lic("bu", "bv", seed=275)
```

Each map above is a sum weighted by density times path length, divided by the sum of those weights. The direction follows the **projected mean vector**. The magnetic colour follows the **mean three-dimensional magnitude**. Opposing components can cancel, so show or mask weak projected signals using a documented threshold. A positive radial velocity indicates outward peculiar motion. Neither a projected streamline nor a pixel count measures mass flux. A single snapshot cannot establish particle trajectories.

## Classic algorithm and limits

For signed spacings Δx and Δy in one coordinate unit, sample the field (u/Δx, v/Δy) bilinearly and normalize it at each integration stage. Starting from each pixel centre, use midpoint Runge–Kutta steps in both directions. For each accepted position pₖ accumulate white noise T with weights wₖ. The output is Σ wₖ T(pₖ) / Σ wₖ. Count the centre once. Stop at the outermost centres, missing support, masked pixels or stagnation. Work scales as O(nx ny steps). Seeds run in bounded batches.

- `kernel="box"` uses equal weights. `"hann"` uses (1 + cos(πk/(steps+1))) / 2, emphasizing the local tangent. Start with 16 steps of one pixel per side. Smaller steps follow tight curvature. At fixed step count this shortens the window. The noise seed changes the streaks, not the measurements.
- Use compatible component units and uniform Cartesian coordinates. Project angular or irregular data onto a suitable planar grid first. Equal edges cannot prove that detached fields share a frame. A true processing mask selects valid pixels. A mask attached to a NumPy masked array excludes pixels.
- Check a different depth and a second seed before interpreting a feature. Narrow and broad projections can disagree through line-of-sight superposition. The half-length in pixels is `steps * step`. For a fixed physical length on square pixels adjust this with detector resolution.

## Choose a steady method

Use the same `method` keyword on the function, recipe and panel.

```python
fast = line_integral_convolution(u, v, method="fast", seed=42)
layer.set_visible(False)
streaks = panel.lic("u", "v", method="frolic", density=0.008, seed=42)
op = LineIntegralConvolution("vx.mean@mass", "vz.mean@mass", method="enhanced")
```

| Method | How to read the texture |
| --- | --- |
| [Classic LIC](https://cgl.ethz.ch/teaching/scivis_common/Literature/CabralLeedom93.pdf) · `classic` | Dense reference texture from direct integration. |
| [Fast LIC](https://doi.org/10.1145/218380.218448) · `fast` | Slide box or Hann windows along shared paths. Nearby hits are averaged, so sampling differs from classic LIC. |
| [Enhanced LIC](https://vtk.org/doc/release/6.0/html/classvtkLineIntegralConvolution2D.html) · `enhanced` | Apply a masked eight-neighbour Laplacian between two LIC passes. Stretch the result for display to reveal fine structure. |
| [OLIC](https://www.cg.tuwien.ac.at/research/publications/1996/Wegenkittl-1996-AFR/) · `olic` | Gather sparse impulses with an asymmetric ramp. The bright end points downstream. |
| [FROLIC](https://www.cg.tuwien.ac.at/research/vis-dyn-syst/frolic/frolic_crc.pdf) · `frolic` | Approximate oriented streaks with overlapping discs. Only the droplets launch traces. |

Only the two oriented methods accept `density`, the per-pixel seeding probability (default 0.005). Omit `kernel` for both. Read the overall brightness trend along each streak. Fixed lengths do not encode speed. For magnetic fields the bright end indicates the projected field direction. [yt](https://yt-project.org/doc/visualizing/callbacks.html) also offers two-component LIC over a measured scalar.

## Advance a time sequence

[UFLIC](https://ntrs.nasa.gov/citations/20020047555) takes a sequence of **velocities**. Pass each measured epoch directly when available. For a two-epoch illustration, first register both maps on the same physical grid, centre each epoch, subtract the bulk velocity and keep a fixed camera basis. The example uses ImageData pairs `u0, v0` and `u1, v1` with identical kpc axes and km/s values. Set `dt_myr` to the elapsed physical time in Myr. Bare arrays use pixels per supplied time unit.

```python
from pynbodyext.imaging.image import unsteady_line_integral_convolution

def between(first, last, count):
    return [first.with_data((1 - t) * first.data + t * last.data)
            for t in np.linspace(0, 1, count + 1)]

times = np.linspace(0, dt_myr, 33)
frames = unsteady_line_integral_convolution(
    between(u0, u1, 32), between(v0, v1, 32),
    times=times, step=1.0, lifetime=2, seed=274,
)
assert len(frames) == 33
```

You can also supply time values as a SimArray. Physical velocities trigger conversion of the timestamps to Myr. With bare velocity arrays, use pixels per unit of that SimArray. Supply a shared mask or one aligned mask per frame.

The [temporal operation](../pynbodyext/imaging/image/uflic.py) starts with noise. Each subsequent texture collects forward path segments weighted by length and age. New generations use sharpened, jittered feedback. The step bounds the distance per integration substep in pixels. The lifetime counts output intervals. Changing the output cadence changes the texture. Here 31 intermediate velocity maps are linear interpolations. This model cannot reconstruct unresolved variability or individual 3-D particle paths. Magnetic field components alone cannot supply a transport velocity.

## Reuse steady streamlines

Pass a [LICCache](../pynbodyext/imaging/image/_lic_cache.py) to the function or to `panel.lic("u", "v", method="fast", cache=cache)`. The first call records paths. Subsequent calls can change the noise seed and symmetric window without integrating those paths again.

```python
from pynbodyext.imaging.image import LICCache, line_integral_convolution

cache = LICCache(max_bytes=256 * 1024**2)
a = line_integral_convolution(u, v, method="fast", seed=274, cache=cache)
b = line_integral_convolution(u, v, method="fast", seed=275, kernel="box", cache=cache)
print(cache.hits, cache.misses, cache.nbytes)
cache.clear()
```

Each cache keeps one geometry. Use separate instances for gas and magnetic maps. The prepared pixel field, support, step count and step size must match. An in-place edit is detected by comparing with an owned copy. Classic LIC, Enhanced LIC and OLIC share dense paths. Fast LIC uses its own long paths. FROLIC requires matching droplet locations. UFLIC advances time-dependent trajectories, so it does not consume this cache. The cache has no effect on recipe identity or the operation history.

The default 256 MiB budget covers retained buffers, including the field snapshot. A 640 × 480 dense map with 22 steps on each side retains about 211 MiB. Temporary allocations and the returned image are additional. When a plan exceeds the budget or the required native symbols are missing, the operation can still render without retaining the new paths. Use `clear()` to release buffers and reset counters. Caching is opt-in because the first render can cost more than an uncached call.

## Native acceleration

For Fast LIC the current extension maps random ranks to valid pixel indices, selects seed batches, integrates and filters long paths, accumulates hits in order and normalizes the complete image in C++. NumPy supplies random inputs. Older extensions with only the batch kernel retain the Python scheduler.

Fast LIC stores the first cell of each path and the subsequent cell displacements. Each reachable sample takes 17 bytes for two double-precision interpolation fractions and a byte that records the movement and rounding decisions. The plan also stores the sum of hit weights at each pixel (8 bytes), segment metadata and optional reduction masks. The field snapshot counts towards the same budget. Check `cache.nbytes` and `cache.hits` after a second call. Detectors larger than 2²⁹ pixels render without recording this plan.

The native kernel groups hits from 64 adjacent seeds to keep writes close together. On OpenMP builds, large, sufficiently populated batches also record two bits per hit slot, rounded up to whole groups. This lets up to four workers accumulate disjoint pixel ranges during replay. Each pixel receives its contributions in the same order at every thread count. Small or heavily truncated batches use a serial reduction. The first render pays for creating the masks, so the savings depend on how often you reuse the field.

On SSE2 builds, the tracer interpolates both vector components together. Replay interpolates pairs of noise samples and uses scalar reads for tails and exact grid coordinates. This avoids reading across an edge or masked neighbour with zero weight. Other builds use the same two interpolation stages in scalar code. The public API and the order of contributions are unchanged.

All six methods automatically use the available kernels in the optional [C++17 extension](../cpp/README.md#rebuild-and-verify). Missing symbols, including those in older builds, select the NumPy reference for that operation. The function, panel and Post signatures stay the same. Keep the input arrays stable until the call returns. Python prepares the velocities, random noise and masks. C++ borrows the prepared buffers and returns new arrays.

Set `OMP_NUM_THREADS` before starting Python to compare thread counts on OpenMP builds. Independent pixels share the work in classic LIC, both enhanced passes and OLIC. Fast LIC processes independent paths and retains the original hit order. FROLIC draws overlapping disks serially. UFLIC uses up to four workers and reduces the four bilinear contributions in a fixed order to keep the feedback reproducible. Timing depends on the detector, step count, droplet density and temporal substeps. Compare matching seeds, masks and arrays before applying display stretches. Floating-point rounding can differ across platforms and affect long paths.

See [ADR-056](adr/0056-simulation-imaging-and-figures.md) for the separation of measurement, pixel processing and display.
