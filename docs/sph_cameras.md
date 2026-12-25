# Measure finite SPH sightlines with a camera

[简体中文](sph_cameras.zh-CN.md) · [Camera guide](../pynbodyext/viz/README.md) · [Particle previews](particle_previews.md) · [Vector fields](vector_views.md)

Use `viz.scene(gas).sph(...)` to integrate a gas selection directly between
the near and far endpoints of each camera ray. This works for orthographic,
perspective, panorama and equisolid fisheye cameras. One observation shares
intersections and kernel integrals across all its maps.

## Check two half kernels

The camera spans z = 0 to 2 kpc. Each endpoint passes through one particle
centre. Both particles have smoothing length 1 kpc and volume 1 kpc³. Each
contributes half of its central projected kernel. The density integral is
3/π Msol kpc⁻². The particle temperatures have a mass-weighted mean of 25 K.

```python
import numpy as np
from pynbody.array import SimArray
from pynbodyext import viz

gas = {
    "pos": SimArray([[0, 0, 0], [0, 0, 2000]], "pc"),
    "mass": SimArray([1, 3], "Msol"),
    "rho": SimArray([1, 3], "Msol kpc^-3"),
    "hsml": SimArray([1000, 1000], "pc"),
    "temp": SimArray([10, 30], "K"),
    "vx": SimArray([0, 0], "km s^-1"),
    "vy": SimArray([0, 0], "km s^-1"),
    "vz": SimArray([-5, 15], "km s^-1"),
}
scene = viz.scene(gas).sph(fields=("temp", "vx", "vy", "vz"), smooth="hsml")
cam = viz.Camera((0, 0, 1), (0, 0, 1), (3, 2), 2, (9, 7))
request = (
    viz.view(cam)
    .vector("v", components=("vx", "vy", "vz"))
    .integral("rho", name="column")
    .query("temp.mean@rho", "v.los.mean@rho", "v.los.std@rho")
)
obs = scene.observe(request, batch_size=32)
assert obs.geometry == "sph" and obs.image("column").shape == (7, 9)
np.testing.assert_allclose(obs.image("column").data[3, 4], 3 / np.pi)
np.testing.assert_allclose(obs.image("temp.mean@rho").data[3, 4], 25)
np.testing.assert_allclose(obs.image("v.los.mean@rho").data[3, 4], 10)
np.testing.assert_allclose(obs.image("v.los.std@rho").data[3, 4], np.sqrt(75))
np.testing.assert_allclose(scene.project(cam).data, obs.image("column").data)
```

The source can also be a live pynbody gas selection. Choose its spatial
and velocity frame first. Supply all kernels that can intersect the rays,
including centres outside the detector and depth range. Unwrap periodic
positions or select the relevant images explicitly. Only the supplied
positions contribute. A live field lookup can load or derive a column.
The scene copies its selected columns and resolves cosmological factors.
Build a new scene after changing the selection, frame or fields.

Use one xyz position, nonnegative mass, positive density and positive
smoothing length per particle. The default smoothing field is `smooth`.
Bare geometry uses physical kpc, Msol and Msol kpc⁻³. Geometry must be finite
and unmasked. Give units on whole columns. Additional scalar fields default
to dimensionless values. Density is always available as `rho`.

## Interpret the maps

For each ray the effective length of particle i is
`L_i = (m_i / rho_i) integral W_i(s) ds`, using pynbody's normalized
cubic spline with support radius 2h. The integral covers only the part of
the kernel between the ray endpoints. The calculation uses the same
piecewise Gaussian quadrature as [Sightline](../pynbodyext/extensions/properties/sightlines.py).
Overlapping contributions can sum to more than the camera depth.

| Request | Meaning |
| --- | --- |
| `integral("rho")` | Sum of mass times the clipped kernel integral in Msol kpc⁻². A general field integral sums `f_i L_i`. |
| `mean("temp", weight="rho")` | Sum of `temp_i rho_i L_i` divided by the sum of `rho_i L_i`. Omit the weight to use `L_i` alone. |
| `weight_integral` | The denominator for the matching mean, restricted to valid field samples. |
| `std`, `variance`, `rms`, `skewness`, percentiles | Weighted particle distribution along each ray. Percentiles use the inverse cumulative weight. |
| `minimum`, `maximum` | Extrema of particle values with positive support. |

Each vector component uses the local camera basis before reduction.
Positive line-of-sight velocity points away from the observer. Missing
or nonfinite scalar samples are omitted independently. A vector requires
all three finite components. Negative finite weights raise an error.
On empty rays the weight integral is zero and the other maps are NaN,
including the density integral. The single-sightline species column uses
zero for no intersections. Fisheye pixels outside the aperture follow the
empty-ray convention.

The camera takes one sample per valid pixel. Check resolution convergence
before interpreting area sums. A narrow kernel can fall between samples.
No display smoothing floor, source subsampling or colour adjustment enters
the measurement. A support index groups particles by projected size. For
wide fields it searches directions on the unit sphere, including kernels
containing the observer. The candidate count can reduce the requested ray
batch size. Memory still includes the selected fields, spatial index,
output maps and at least one complete ray.

## Explore and replay

Continue with the scene above. Preview resolution changes leave the full
request intact. Replay requires the same measured source and frame.

```python
viewer = viz.explore(scene, request, field="column", preview_size=4)
assert viewer.preview().shape == (3, 4)
viewer.rotate(12)
again = viz.replay(viewer.export_recipe(), source=scene)
np.testing.assert_allclose(
    again.observe().image("column").data, viewer.observe().image("column").data
)
viewer.focus((4, 3), depth="1 kpc")
```

Use explicit focus depth measured from the near endpoint. Automatic
peak focus leaves the camera unchanged and emits a warning. Overlapping
kernels have no unique sequence of cell segments, so `coverage`,
`peak_depth`, ordered rendering, `viewer.inspect` and `viz.ray_profile`
are unavailable. For one pixel (x, y), set `i = x * cam.resolution[1] + y`,
take `start, end = cam.rays(i, i + 1)` and pass `start[0]` and `end[0]`
to `Sightline` on the original gas with the same smoothing field.

Save the resulting `Observation` with [HDF5Storage](../pynbodyext/viz/README.md#store-large-results).
The camera adapter is eager. Keep the source identity, field names, smoothing
selection and frame separately for new views.
