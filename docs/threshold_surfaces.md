# Find the first dense cell along a ray

[简体中文](threshold_surfaces.zh-CN.md) · [Visualization guide](../pynbodyext/viz/README.md) · [Observation panels](observation_panels.md)

`viz.first_surface` locates the first cell on each camera ray whose finite
field value reaches or exceeds a threshold. It returns a depth map in kpc.
Pass `color_by` to read a second physical field in the same cell. This can
show the temperature on the near side of a dense cloud, even when a denser
structure lies behind it.

## Compare the entrance and the density peak

```python
import numpy as np
from pynbodyext import viz

gas = viz.grid(
    {"rho": np.array([1.0, 2.0, 9.0])[:, None, None],
     "T": np.array([8000.0, 3000.0, 500.0])[:, None, None]},
    axes=("z", "y", "x"),
    edges=([0, 1, 3, 4], [-1, 1], [-1, 1]),
    units={"rho": "Msol kpc^-3", "T": "K"},
)
camera = viz.Camera((0, 0, 2), (0, 0, 1), 2, 8, (12, 8))
hit = viz.first_surface(gas, camera, threshold="2 Msol kpc^-3", color_by="T")
np.testing.assert_allclose(hit.depth.data, 3)
np.testing.assert_allclose(hit.values.data, 3000)
rgb = hit.rgb(cmap="inferno", scale="log", limits=(100, 10000))
assert rgb.shape == (8, 12, 3)

maps = viz.scene(gas).observe(viz.view(camera).peak_depth("rho"))
np.testing.assert_allclose(maps.image("rho_peak_depth").data, 5.5)
```

The near plane is at z = −2 kpc. The ray travels through 2 kpc of empty
foreground and 1 kpc of diffuse gas before entering the qualifying cell
at z = 1 kpc. Its temperature is 3000 K. The density maximum in the last
cell lies at a midpoint depth of 5.5 kpc.

## Measurement and display conventions

- `field` defaults to `"rho"`. Bare thresholds use the field unit. A compatible
  quantity string or scalar SimArray is converted and retained in `hit.threshold`.
  Thresholds must be finite. Cells with missing field values are skipped.
- Depth is measured along the ray from its near endpoint. A ray that starts
  in a qualifying cell has depth zero. For a radial lens, add `camera.near`
  to obtain the distance from the observer. Missed rays and pixels outside
  the fisheye aperture have NaN depth.
- The entrance is a cell boundary. The calculation assumes piecewise constant
  scalar fields and performs no interpolation between centres. It uses the
  same ordered intersections as an observation on a measured Cartesian grid,
  a Voronoi mesh or an adaptive leaf grid. In a joint scene only gas counts.
  The selected fields must be free of Voronoi reconstruction gradients.
  Keep the original generators and boundary conditions when comparing views.
- `batch_size` limits the number of rays traced together. Both maps reuse
  their intersections. `hit.values` is `None` when `color_by` is omitted.
  A missing colour value leaves the selected depth intact. No later cell
  will supply its colour.
- For orthographic detectors, `hit.rgb()` uses `viz.surface_rgb`. With
  `color_by`, the default palette is viridis and limits use the first and
  99th percentiles of valid samples. Use fixed limits for comparisons.
  Missing colours and depths appear black. Without `color_by`, try
  `hit.rgb(color=(0.3, 0.7, 1.0), ambient=0.4)`. The optional
  `backend="gpu"` affects shading only. The depth and sampled values stay
  available for quantitative work on all camera types.
