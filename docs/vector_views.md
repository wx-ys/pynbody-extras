# Measure velocity along a moving line of sight

[简体中文](vector_views.zh-CN.md) · [Visualization guide](../pynbodyext/viz/README.md) · [AREPO example](../examples/viz_arepo.py)

Keep the three Cartesian velocity columns in the source. Declare their order once
with `View.vector`. Every observation projects the samples into the current
camera frame before reducing them. The same operation works with a magnetic
field or another vector whose components have compatible units.

## Reverse a camera on two gas cells

The two cells below each occupy 1 kpc along every ray. Their densities are in
the ratio 1 to 3. Their velocities along +z are −1 and 7 km/s. The density-weighted
mean is 5 km/s and the population variance is 12 (km/s)².

```python
from dataclasses import replace

import numpy as np
from pynbody.array import SimArray
from pynbodyext import viz

gas = viz.VoronoiVolume(
    [[0, 0, -0.5], [0, 0, 0.5]],
    rho=SimArray([1, 3], "Msol kpc^-3"),
    vx=SimArray([3, 3], "km s^-1"),
    vy=SimArray([9000, 9000], "m s^-1"),
    vz=SimArray([-1, 7], "km s^-1"),
)
cam = viz.Camera((0, 0, 0), (0, 0, 1), 1, 2, (6, 4))
request = (
    viz.view(cam)
    .vector("vel", components=("vx", "vy", "vz"))
    .mean("vel.los", weight="rho", name="velocity")
    .std("vel.los", weight="rho", name="sigma")
    .query("vel.horizontal.mean@rho", "vel.vertical.mean@rho", "vel.los.p84@rho")
)
scene = viz.scene(gas)
maps = scene.observe(request)
np.testing.assert_allclose(maps.image("velocity").data, 5)
np.testing.assert_allclose(maps.image("sigma").data, np.sqrt(12))
np.testing.assert_allclose(maps.image("vel.vertical.mean@rho").data, 9)

reverse = viz.Camera(cam.center, -cam.normal, 1, 2, cam.resolution, north=cam.vertical)
other = scene.observe(replace(request, camera=reverse))
np.testing.assert_allclose(other.image("velocity").data, -5)
np.testing.assert_allclose(other.image("sigma").data, np.sqrt(12))
```

For an orthographic map, use [line integral convolution](line_integral_convolution.md)
for dense orientation textures or display transverse flow with
`viz.panels(maps, fields=["velocity"])["velocity"].vectors("vel.horizontal.mean@rho", "vel.vertical.mean@rho")`.
Subtract any systemic velocity from the three input columns in the same physical
frame before observing. The camera adds no Hubble flow or velocity correction.

## Interpret the three components

| Suffix | Direction |
| --- | --- |
| `.los` | From the near end of the ray to the far end. A positive peculiar velocity points away from the observer. |
| `.horizontal` | Camera right for parallel rays. For a radial ray, the normalized cross product of camera up and the ray direction. |
| `.vertical` | Camera up for parallel rays. For a radial ray, the cross product of the ray direction and its local horizontal axis. |

Perspective, panorama and fisheye cameras use a local orthonormal frame per
pixel. At a pole of camera up, the horizontal axis follows camera right projected
onto the tangent plane. These are physical tangent components. Converting them
to changes in image coordinates would also require the lens mapping and distance.
Fisheye pixels outside the aperture retain zero coverage and undefined means.

## Sampling and replay

- Supply three distinct scalar columns in world x, y, z order, independently
  of array storage order. Values convert to the first component's unit. A
  sample contributes only if all three components are finite, even for an
  axis-aligned projection. A scalar map of `vz` keeps its own validity mask.
- Each valid sample carries the length of its ray segment. An optional
  nonnegative scalar weight multiplies this length. The dispersion includes
  cross-component covariance because each vector is projected before averaging.
  A percentile uses the inverse cumulative path distribution.
- Cartesian cells, adaptive leaves and piecewise constant Voronoi fields share
  the same reductions. Scalar weights can use Voronoi gradients. A gradient
  on any selected vector component raises an error. Weights and RGB transfer
  functions must refer to physical source columns.
- `request.source_fields` lists the required input columns. On a timeline,
  `viz.observe_timeline` applies the same declaration at each exact snapshot
  pose. Store the source separately to change perspective after saving a map.
- `viz.View.from_dict(request.to_dict())` restores the declaration. Vector
  requests use version 2. Scalar requests retain the version 1 encoding and
  their existing signatures. `maps.vectors` returns the declarations, or an
  empty tuple for older measurements. Newly saved vector observations also
  expose the declarations in `db.describe(ref)["viz"]["vectors"]`.
