# Visualize a stellar kinematic decomposition

[简体中文](stellar_maps.zh-CN.md) · [Runnable example](../examples/stellar_maps.py) · [Measurement definitions](stellar_decomposition.md) · [Design](adr/0083-stellar-maps.md)

## Start from a measured result

If `parts` is an existing StellarComponents, one call compares the orbital distribution with each population. The returned PanelGrid gives access to the measured images and registered cameras.

```python
import numpy as np
from pynbodyext import properties as p, viz

grid = viz.stellar_overview(parts, soft=True, width="32 kpc")
grid.figure.savefig("stellar-overview.pdf")
edge_velocity = grid["edge.total.velocity"]
```

With a fresh galaxy view `sim`, [measure the features](stellar_decomposition.md) once using the appropriate mass sources, centre and rest velocity. The examples below assume the GMM names. A total map can also consume `f` directly.

```python
f = p.StellarKinematics(aperture="30 kpc")(sim)
parts = f.decompose(counter_cut=-0.5)
print(parts.names, parts.warnings)
```

### Read the overview

- The top row compares three pairs of circularity, scaled energy and in-plane specific angular momentum divided by the circular value. The planes use a common finite cohort and one mass-per-bin scale. Automatic ranges include a small margin. Total images below include every measured row, even without orbital coordinates.
- Crosses locate the fitted Gaussian means. Ellipse colours match the physical component headers. Several Gaussians may share a colour. The default marginal Mahalanobis radius is 1.5. Set `ellipses=None` to hide them. Only pairs of fitted coordinates receive ellipses. For mixtures, `cuts=True` shows the thresholds applied to cluster centres on the first plane. Individual stars can cross those lines.
- The lower rows compare face-on and edge-on surface density on a shared scale, then the mass-weighted mean line-of-sight speed with its sign. The edge-on detector has half as many rows, rounded up, at the same pixel scale. Individual pixels with effective count below five are masked in velocity by default. A fully masked map is labelled.
- The first column is the total. Other headers report fractions of all measured stellar mass **before cropping**. The default includes positive masses. Use `components=("bulge", "halo")` to compare a subset with the total or `components="total"` for a compact view. A custom mapping of `colors` changes the markers and header swatches.
- Solid and dashed circles on the total face-on map mark the smallest projected radii enclosing 50 and 90 percent of the measured mass, using unsmoothed stellar positions. The default width is 2.4 times the latter, with a 30 kpc fallback. Use `radii=False` to hide them. For a fixed physical comparison set the width explicitly. An unresolved pole needs a chosen direction in `stellar_maps`.

## One detector per view

Use the exact names in `parts.names`. For instance, `circularity` provides `disk` and `counter_disk`, `zana` distinguishes `thin_disk` and `thick_disk`, and a mixture normally returns `bulge`, `halo`, `warm_disk` and `cold_disk`. The latter two are defined by fitted centres. A geometrically thick disk needs separate evidence.

```python
options = dict(width=36, resolution=320, sigma=1.2, soft=True, time=13,
               fields=("surface_density", "velocity", "dispersion"),
               components=("total", "cold_disk", "warm_disk"), min_effective=5)
face = viz.stellar_maps(parts, **options)
edge = viz.scene(parts).stellar_maps(view="edge-on", **options)
grid = viz.stellar_panels({"face": face, "edge": edge}, figsize=(11, 21))
density = face.image("cold_disk.surface_density")
print(density.units, density.shape)
```

- The default is an orthographic 30 kpc square with 256 × 256 pixels. `view` accepts `"face-on"`, `"edge-on"`, an xyz normal or a [Camera](../pynbodyext/viz/README.md) in the **centred chart**. A camera sets its own centre, north, depth and resolution. For an automatic camera the depth encloses the entire supplied sample. Face-on uses x,y and edge-on uses x,z with line of sight −y in the disk basis. Positive velocity is along the normal. Explicit views have u,v axes.
- The camera uses lower-inclusive, upper-exclusive faces and one pixel per point. Each ImageData array is indexed [y, x]. `resolution` is (nx, ny). `sigma` is a reflected Gaussian width in pixels after selecting the slab. No particle outside the detector contributes to smoothing.
- `stellar_panels` shares a colour bar and limits per quantity across views. Velocity limits are symmetric. Positive extensive maps and surface density use four decades below the maximum by default. Empty maps have a linear range with a square-root stretch. Override `styles`, `scale_groups`, `axes`, `mosaic` or `fields` as in `viz.panels`. Different detectors or estimates can be laid out independently with `viz.panels`. Matching metadata cannot prove identity of two arbitrary external inputs.

### Close the mass budget before interpretation

By default `total` includes every measured stellar row, including unbound and otherwise unclassified rows. An aperture restricts that population. Pass an explicit `sim` only for a wider live view at the **same epoch and in the same chart**. Its stored phase coordinates and mass must agree at all measured IDs. Additional eligible stars become `unmeasured`. Hard membership uses labels, including threshold rejections in `unclassified`. Soft membership keeps every model proposal, putting only rows with zero proposal mass in `unclassified`.

```python
obs = viz.stellar_maps(parts, sim=sim, fields="mass", width=36, soft=True, sigma=1)
budget = obs["mass_budget"]
for name, (all_mass, inside, outside) in budget.items():
    np.testing.assert_allclose(all_mass, inside + outside)
    np.testing.assert_allclose(obs.image(name + ".mass").data.sum(), float(inside))
keys = (*parts.names, "unclassified", "unmeasured")
np.testing.assert_allclose(budget["total"], sum(budget[k] for k in keys))
```

Only the requested components appear in the budget. Without `sim`, omit `unmeasured` in the last sum. Interpret probabilities conditionally on the selected model and sample.

### Population fields and resolution

Use linear luminosities in a common band and metallicity as a nonnegative linear abundance. No stellar population synthesis, magnitude conversion or attenuation model runs. Supply measured arrays in the **final stellar row order**, including any widened view. With `sim=`, stored stellar column names also work. With physical birth times and `time=`, age defaults to time minus birth time. For expansion factors supply independently calculated ages. The following call assumes the named columns exist.

```python
pop = viz.stellar_maps(
    parts, sim=sim, view=(1, -2, 0.5), components="total",
    columns={"luminosity": "light", "metallicity": "metals", "age": "ages"},
    fields=("luminosity", "velocity", "dispersion", "age", "metallicity", "effective_count"),
    weight="luminosity", sigma=1.3, min_effective=6,
)
```

`mass` is in Msol per pixel, `surface_density` is in Msol/kpc², and `luminosity` retains the supplied unit. The intensive maps use weight × membership. Means use smoothed numerators and denominators. Velocity dispersion is the population standard deviation in km/s including both within-pixel and between-pixel variance after smoothing. This can include unresolved rotation. Empty means and dispersions are NaN.

Whenever light is mapped or used for weighting, `pop["luminosity_budget"]` follows the mass budget convention. The total-light column includes stars outside the detector. For registered views the full source totals must agree. Use a common photometric band, zero point and population model. Agreement of integrated light cannot establish that the inputs represent the same stars.

For an output pixel, let `a_i` be the weight of star i including membership and the pixel response. The effective count is `(Σ a_i)² / Σ a_i²` or zero without flux. Reflected contributions from the same star are combined first. `min_effective` masks means and dispersions only. Adjacent smoothed pixels remain correlated.

A birth time on the observing tick gives zero age at the precision of the stored column. Later births are invalid. For absolute magnitudes with one zero point, a common relative luminosity scale suffices. Here is a conversion for dimensionless birth scale factors in a flat universe containing only matter and a cosmological constant. Use the actual snapshot parameters and epoch. For other backgrounds use the corresponding cosmic clock. Pass the resulting dictionary to `columns=` for age and light maps.

```python
from pynbody import units
from pynbody.array import SimArray

def population_columns(a, formation, absolute_magnitude, *, h, omega_m):
    birth = np.asarray(formation)
    upper = float(np.float32(a)) if birth.dtype == np.float32 else float(a)
    if not (0 < omega_m < 1 and h > 0 and np.all((birth > 0) & (birth <= upper))):
        raise ValueError("Check the background and stellar birth coordinates.")
    vacuum = 1 - omega_m
    h0 = 100 * h * units.Unit("km s^-1 Mpc^-1").ratio("Gyr^-1")

    def age_of_universe(x):
        return 2 * np.arcsinh(np.sqrt(vacuum / omega_m) * x**1.5) / (3 * h0 * np.sqrt(vacuum))

    age = age_of_universe(a) - age_of_universe(birth.astype(float))
    return {"luminosity": 10.0 ** (-0.4 * np.asarray(absolute_magnitude, float)),
            "age": SimArray(np.where(birth == upper, 0.0, age), "Gyr")}

columns = population_columns(1.0, [0.5, 1.0], [-5.0, -2.5], h=0.7, omega_m=0.3)
np.testing.assert_allclose(columns["luminosity"], [100, 10])
assert 7.7 < float(columns["age"][0]) < 7.8
```

### Overlay and phase planes

```python
colors = {"cold_disk": (0.22, 0.74, 1.0), "warm_disk": (0.26, 0.84, 0.53),
          "halo": (1, 0.83, 0.36), "bulge": (1, 0.54, 0.37)}
layers = viz.stellar_maps(parts, colors=colors, components=tuple(colors),
                          sigma=1, soft=True)
rgb = viz.stellar_rgb(layers, softening=1e6, white=1e9)
composite = viz.panels({"Components": rgb}, camera=viz.Camera.from_dict(layers.camera))
joint = viz.stellar_joint(parts, colors=colors, marginals=True, ellipses=1.5)
am = viz.stellar_phase(parts, "jz", "jp", components=("total", "halo"), soft=True)
```

`layers.band("R")` and the other linear bands retain scientific units. Specify `color_field` to mix mass or luminosity instead of surface density. The RGB display combines contributions additively. Choose a common white point and softening for comparisons. A display tint has no mass interpretation.

Joint plots can show an ellipse at a chosen Mahalanobis radius for each fitted Gaussian on two fitted axes. The marginal curves integrate the displayed bins. `stellar_phase` uses finite pairs on one grid, including the final right edge. Choose `weight="number"` for counts. `jz` is relative to the stellar pole, `jx`, `jy` and `j_cartesian_z` are in the input axes. `circular_radius` matches energy.

For a frequency plane use an existing [frequency map](orbits.md) and its orbit IDs in the exact original order. The following example assumes cylindrical ratios in `freq`. Only measured finite pairs contribute. The join rejects duplicate or unknown IDs. Rows with failed conservation or flagged leading-line switches are skipped. A plot never integrates an orbit.

```python
orbit_grid = viz.stellar_joint(
    parts, "omega_phi_over_R", "omega_z_over_R", frequencies=(orbit_ids, freq),
    components="total", weight="number", marginals=True,
)
```

## Reuse a recipe

```python
from pynbodyext.calculate import Pipeline

source = p.StellarKinematics()
labelled = p.StellarDecomposition("circularity", source=source)
plan = Pipeline({
    "face": viz.stellar_maps(labelled, width=24, fields="mass"),
    "edge": viz.scene(labelled).stellar_maps(width=24, fields="mass", view="edge-on"),
})
views = plan(sim)
comparison = viz.stellar_panels(views)
```

Each branch binds a StellarMaps postprocessor. Executing this single pipeline shares the upstream field and classifier. Drawing already measured views never invokes the pipeline. A wider live view and named population fields require an eager map call. Store a planned camera by value. The example writes five figures from one synthetic measurement without external data.
