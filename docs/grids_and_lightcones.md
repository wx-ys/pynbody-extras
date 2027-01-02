# From particle blocks to light cones

[中文](grids_and_lightcones.zh-CN.md) · [Spatial grids](fields_and_dynamics.md) · [Observation geometry and rays](observations_and_flows.md)

Run the five blocks in order. This 4 kpc cube has one gas particle per cubic kpc. Its two halves have equal mass-weighted temperature sums and different masses. Temporary files disappear when each example finishes.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import h5py
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D

gas = pynbody.new(gas=64)
xyz = np.indices((4, 4, 4)).reshape(3, -1).T - 1.5
gas["pos"] = SimArray(xyz, "kpc")
gas["mass"] = SimArray(np.where(xyz[:, 0] < 0, 3e6, 1e6), "Msol")
gas["temp"] = SimArray(np.where(xyz[:, 0] < 0, 2e6, 6e6), "K")
gas["vel"] = SimArray(10 * xyz, "km s^-1")
x, y, z = [Bin1D(a, edges=[-2, -1, 0, 1, 2]) for a in "xyz"]
```

## 1. Measure a profile without retaining particle membership

For a snapshot, use `ChunkedProfile` in a pipeline or call it directly. For column mappings and snapshots, `iter_particle_chunks` yields selected columns in blocks. A snapshot reader may load a whole array on first access. For bounded disk reads, pass one file or a sequence of shards to `iter_hdf5_particles`. Supply each stored unit explicitly, including `"1"` for dimensionless values. Use `conversion_context` for scale factor and Hubble parameter when a unit contains `a` or `h`. A pair such as `("pos", 0)` selects one vector component.

Use fixed bin edges, with one key per axis. Out-of-range and nonfinite coordinates are excluded. Zero-weight particles still count toward `count` and `sum`. The weighted population variance is `m2 / weight`, where `m2` is the sum of weighted squared deviations. A bin with no positive weight has undefined mean and variance. Quantiles, global centering and neighborhood searches require separate treatment.

```python
axes = {"x": SimArray([-2, 0, 2], "kpc")}
profile = p.ChunkedProfile(axes, ("temp", "mass"), weight_field="mass", chunk_size=16)
result = profile(gas)
np.testing.assert_array_equal(result["count"], [32, 32])
np.testing.assert_allclose(result["fields"]["temp"]["mean"].in_units("K"), [2e6, 6e6])

with TemporaryDirectory() as tmp:
    source = Path(tmp) / "gas.h5"
    with h5py.File(source, "w") as f:
        for name in ("pos", "mass", "temp"):
            f[name] = np.asarray(gas[name])
    blocks = p.iter_hdf5_particles(
        source, {"x": ("pos", 0), "mass": "mass", "temp": "temp"},
        field_units={"x": "kpc", "mass": "Msol", "temp": "K"}, chunk_size=7,
    )
    disk = p.chunked_profile(blocks, axes, ("temp",), weight_field="mass")
np.testing.assert_allclose(disk["weight"].in_units("Msol"), [96e6, 32e6])
np.testing.assert_allclose(disk["fields"]["temp"]["variance"].in_units("K^2"), 0)
```

## 2. Exchange fields on a common grid

Store scalars in bin order, with a final xyz axis for vectors. A true mask marks a missing value. Supply units and masks on whole fields. HDF5 normally stores NaN alongside the mask. If that would round a valid integer, the field keeps its integer type. A slice with missing integer cells returns a masked array with units on `field.data`. Use `field.mask` or the product’s `masks` entry to select valid cells. FITS float64 images reject integers that would lose precision. Use HDF5 for these labels. Uncertainties are standard deviations in units compatible with the field. The writer creates a new file. For a subset, use e.g. `read_fields(path, region=(slice(0, 2), slice(None)), fields=("velocity",))`. HDF5 can read just those slices and accepts nonuniform axes.

FITS requires uniform bins. The optional sky mapping takes an ICRS tangent point in degrees, its physical `origin` in kpc (default zero), and physical kpc per arcsecond, available from `observation_geometry`. Pixel indices start at zero. The first axis points west and the second north. Sky images retain physical coordinates as alternate WCS A. PPV preserves its velocity axis. Vector components use separate images in the original basis. The reader supports this package's uncompressed image HDUs and earlier single-field files.

```python
plane = p.ParticleDeposit(x @ y, method="ngp")(gas)
velocity = p.ParticleDeposit(x @ y, "vel", weight_field="mass", method="ngp")
plane["velocity"] = velocity(gas)["values"]
bad = np.zeros((4, 4), dtype=bool)
bad[0, 0] = True
sigma = SimArray(np.full((4, 4), 5.), "Msol kpc^-2")
sky = {"center": (120., -20.), "angular_scale": "1 kpc arcsec^-1"}
with TemporaryDirectory() as tmp:
    for ext in ("h5", "fits"):
        path = Path(tmp) / f"fields.{ext}"
        p.write_fields(plane, path, fields=("density", "velocity"), sky=sky,
                       masks={"density": bad}, uncertainties={"density": sigma})
        maps = p.read_fields(path)
        assert maps["masks"]["density"][0, 0]
        assert maps["velocity"].shape == (4, 4, 3)
        radec = p.sky_coordinates(maps, [[0, 0], [3, 3]])
        assert radec[0, 0] > radec[1, 0] and radec[0, 1] < radec[1, 1]
```

For scalar products, `reduce_product` follows the same axis order for any HDF5 chunk size. Sums, cell means and integrals carry the rounding correction through block boundaries. Integrals include each cell width. A masked or NaN term makes its output missing. Accumulation uses float64 and can still overflow.

## 3. Inspect an adaptive volume

`LeafGrid` refines the entire box to `min_depth`, then overfull cells to at most `max_depth`. Use `max_leaves` to cap allocation. Leaf rows include empty regions, volumes, geometric counts, mass, density and mass-weighted fields. Follow `leaf_node`, `parent`, `first_child` and `leaf_index` for topology. A missing link is −1. Each `face_pairs` entry has an axis and a shared area, including partial faces across levels.

The default assigns each particle to its containing leaf. Use `leaf_deposit` for more fields on the same tree. With smoothing lengths, a cubic spline at leaf centers is volume weighted and normalized per particle. If it reaches no center, the fallback is CIC on uniform grids and the containing leaf on mixed levels. This conserves totals but approximates the kernel integral. Samples use the containing leaf. Gradients use area-weighted least squares across faces. Check `valid` before using derivatives in poorly sampled regions.

```python
tree = p.LeafGrid([-2]*3, [2]*3, max_particles=2, max_depth=3,
                  fields=("temp", "vel"), periodic=True)(gas)
np.testing.assert_allclose(tree["mass"].in_units("Msol").sum(), 128e6)
sample = p.leaf_sample(tree, [[0.5, 0.5, 0.5]], field="temp")
np.testing.assert_allclose(sample["values"].in_units("K"), [6e6])
ray = p.leaf_ray(tree, [-2, 0, 0], [2, 0, 0], field="density")
np.testing.assert_allclose(ray["integral"].in_units("Msol kpc^-2"), 8e6)
grad = p.leaf_gradient(tree, field="vel")
assert grad["gradient"].shape == (64, 3, 3)
```

## 4. Trace one angular field through two epochs

Here both boxes represent the same comoving coordinates. Tiny illustrative redshifts let a short ray cross several copies. Use a common world frame. Periodic boxes must agree in comoving extent and repeat without rotation. The observer is at redshift zero, with position in comoving kpc. Physical grid coordinates are the default and are scaled by 1 + snapshot redshift. Select `coordinates="comoving"` for grids already in comoving kpc. The full field of view is in degrees, with uniform spacing on the tangent plane and per-pixel `solid_angle` in sr.

Use `lightcone_shells` to inspect shell assignment. In a flat matter and cosmological constant background, adjacent epochs meet halfway in comoving distance. The nearest epoch extends to either endpoint, so a snapshot beyond the source can contribute. To set boundaries explicitly, give `redshift_edges` from zero to the source with one shell enclosing each epoch in increasing redshift order.

```python
regular = p.ParticleDeposit(x @ y @ z, method="ngp", periodic=True)(gas)
epochs = {9: 0., 8: 1e-6}
cosmo = {"h": 0.7, "omegaM0": 0.3, "omegaL0": 0.7}
options = dict(cosmology=cosmo, normal=[0, 0, 1], fov=10, resolution=(3, 3),
               coordinates="comoving", field="density")
cone = p.lightcone_projection({9: regular, 8: tree}, epochs, 2e-6, segments=True, **options)
np.testing.assert_allclose(cone["coverage"], 1)
assert set(cone["segments"]["snapshot"]) == {8, 9}
gap = p.lightcone_projection({9: regular, 8: None}, epochs, 2e-6, **options)
assert np.all((gap["coverage"] > 0) & (gap["coverage"] < 1))
```

### Read the projection

- Supply a snapshot mapping, a loader accepting a snapshot number or a detached branch `StudyTable` with `label`. Keep missing epochs in the redshift mapping. Use `None` for unavailable grids and specify `field_unit` if none are available. Inspect `refs` and `reasons` for provenance.
- `integral` sums scalar values times valid path lengths. The default length is comoving. For `path="proper"`, each shell uses its snapshot scale factor. Field values keep their physical units. Snapshots are constant within shells, with no time interpolation, cosmological dimming or spectral shift.
- `coverage` is valid length divided by requested length. Missing parts remain unfilled. Zero coverage gives NaN. Compare `shell_geometric_length` with `shell_valid_length` to distinguish geometric coverage from finite measurements.
- Enable `segments` only when needed. Each traversed piece records the flattened C-order pixel, snapshot, periodic tile, cell or leaf, comoving near and far distances, integration length, value and validity. Unused indices are −1.
