# Spatial fields and disc dynamics

[中文](fields_and_dynamics.zh-CN.md) · [Property index](../pynbodyext/properties/README.md)

Run the blocks in order. This small example checks formulas and units. Choose particle and resolution
cuts separately for a real galaxy. First centre positions and velocities in the galaxy rest frame and
align its spin with +z so the disc lies in xy. We use physical kpc, km/s and solar masses here.
Numeric bin edges follow the units of the input field. The gas occupies every cell centre with a
threefold density contrast between the two halves.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext import properties as p

sim = pynbody.new(dm=1, star=12, gas=64)
sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
sim.dm["mass"][:] = 1e10
r = np.repeat([0.5, 1.5, 2.5], 4)
u = np.tile([[1, 0], [0, 1], [-1, 0], [0, -1]], (3, 1))
sim.star["pos"][:, :2] = r[:, None] * u
sim.star["vel"][:, :2] = 30 * r[:, None] * u[:, ::-1] * [-1, 1]
sim.star["vel"][:, :2] += np.tile([5, 5, -5, -5], 3)[:, None] * u
sim.star["mass"][:] = 1e6 * np.tile([3, 1, 3, 1], 3)
gas = sim.gas
gas["pos"][:] = np.indices((4, 4, 4)).reshape(3, -1).T - 1.5
gas["vx"][:] = 10
gas["mass"][:] = np.where(gas["x"] < 0, 3, 1)
gas["rho"] = SimArray(np.array(gas["mass"]), "Msol kpc^-3")
gas["smooth"] = SimArray(np.ones(len(gas)), "kpc")
gas["temp"] = SimArray(np.full(len(gas), 1e4), "K")
gas["cs"] = SimArray(np.full(len(gas), 10.), "km s^-1")
```

## Circular speed, epicyclic frequency and stability

By default `RotationCurve` uses all input mass strictly inside a sphere at each ring centre R,
with $v_c^2=GM(<R)/R$. Where disc gravity matters, try
`RotationCurve(rings, method="midplane", softening="50 pc")` with a softening length appropriate
to the simulation. The native gravity solver averages the signed radial acceleration over
`nphi` equally spaced azimuths in the disc plane, starting at +x, before computing the speed.
The default uses the four coordinate directions. The tracer mean streaming speed is reported separately as `v_phi`.

The midplane method defaults to isolated `solver="direct"`. For larger sources,
try `solver="tree"` or `solver="fmm"`, then vary `theta` and `multipole_order`
against the direct result. Pass the same choices to
`rings.queries.rotation_curve(method="midplane", solver="fmm", ...)`.
These choices and `nphi` enter the recipe and cache key. The spherical calculation has no
particle solver or azimuthal sampling.

On a clumpy disc compare `nphi=4, 8, 16, 32` on the same rings with direct forces. An angular
harmonic whose order is a multiple of the sample count can look constant at the probes.
See [Trefethen & Weideman (2014)](https://doi.org/10.1137/130932132) on periodic quadrature.
Check force accuracy at fixed angular sampling separately. Repeat with finer radial knots
before using derivatives or [guiding radii](actions.md). See [gravity methods](../pynbodyext/gravity/README.md).

```python
rings = Bin1D("rxy", edges=[0, 1, 2, 3])
shells = Bin1D("r", edges=[0, 1, 2, 3])
stars = FamilyFilter("star")
curve = p.RotationCurve(rings)
disc = Pipeline({
    "rotation": curve,
    "stellar": p.ToomreQ(rings, rotation_curve=curve),
    "gas": p.ToomreQ(rings, family="gas", rotation_curve=curve),
    "anisotropy": p.VelocityAnisotropy(shells).filter(stars),
})(sim)
rotation = disc["rotation"]
kappa = p.epicyclic_frequency(rotation["radius"], rotation["v_circ"])
np.testing.assert_allclose(kappa, rotation["kappa"])
np.testing.assert_allclose(disc["stellar"]["sigma_r"], 5)
assert np.isfinite(disc["gas"]["Q"]).all()
np.testing.assert_allclose(disc["anisotropy"]["beta"], 1)
```

The calculation differentiates $\kappa^2=2(v_c/R)^2 d\ln(Rv_c)/d\ln R$ over contiguous positive
segments. The signed `kappa_squared` is retained. Negative values or undefined derivatives give NaN κ.
The single-component thin-disc estimates are $Q=\sigma_R\kappa/(3.36G\Sigma)$ for stars
and $Q=c_s\kappa/(\pi G\Sigma)$ for gas. Each uses its own surface density. Gas support uses
the mass-weighted RMS of the supplied `cs` field, configurable via `sound_speed_field`.
Selecting tracers with `family` allows both to share the same total-mass rotation curve.
Spherical $\beta=1-(\sigma_\theta^2+\sigma_\phi^2)/(2\sigma_r^2)$ uses mass-weighted
dispersions after subtracting each shell mean and is undefined at zero radial dispersion.

## Fourier modes and bar structure

Each annulus gives $C_m=\sum_j M_j e^{-im\phi_j}/\sum_j M_j$ at the actual particle angles.
`amplitude` is the modulus, `phase` the complex argument and `angle` the physical orientation
$-\arg C_m/m$. Rows index rings and columns follow the supplied `modes`.

```python
modes = p.FourierModes(rings, modes=(1, 2), min_particles=4).filter(stars)
shape = Pipeline({
    "harmonics": modes,
    "bar": p.BarStructure(source=modes, min_amplitude=0.2, phase_tolerance_deg=10, min_bins=2),
})(sim)
np.testing.assert_allclose(shape["harmonics"]["amplitude"][:, 1], 0.5)
np.testing.assert_allclose(shape["harmonics"]["pattern_speed"][:, 1], 30)
np.testing.assert_allclose(shape["bar"]["length"].in_units("kpc"), 3)
```

Pattern speed differentiates the phase using instantaneous angular velocities at fixed membership
and mass. Rotation from +x to +y is positive. The separate `inertia_pattern_speed` follows
`PatternSpeed`, including radius-squared weights and radial motion. Set `pattern_speed=False`
for morphology alone. The bar comprises contiguous rings around the strongest second harmonic,
above the amplitude cut and within the angular tolerance modulo 180 degrees. Length is the outer
edge of this region. Angle and speed come from the peak ring. Use `bar_structure` on saved results.
Inspect the image for spiral or tidal features that can pass the same cuts.

## Align objects and time

Use the same curve for three mock observations, with a fourth missing. Coordinates can also be
event-relative time or redshift. The default is the union of observed coordinates. Explicit targets
match within each object's range without extrapolation or reuse of an output.

```python
aligned = p.align_results(
    [rotation, rotation, rotation, None],
    field="v_circ", radial=True, objects=["a", "a", "b", "b"],
    coordinates=SimArray([1, 2, 1, 2], "Gyr"),
    targets=SimArray([1000, 2000], "Myr"), tolerance="50 Myr",
)
stack = p.stack_results(aligned, groups=["low", "low"], errors="bootstrap", draws=200, seed=8)
np.testing.assert_allclose(stack.coverage[0, :, 0], [1.0, 0.5])
assert np.isnan(stack.stderr[0, 1]).all()
```

Supply one object identifier per input row and one group label per object in `aligned.objects`
order. Group labels may be (simulation, mass bin) tuples. Statistics use equal object weights
and report finite counts, coverage and percentiles. Bootstrap draws resample entire object histories.
Use `errors="jackknife"` for the delete-one standard error of the mean. Cells with fewer than
two finite measurements have undefined errors.

To use a saved `StudyTable`, pass the table with a `label`. Inspect `indices`, `actual`, `reasons`
and the input rows' `refs` to trace matches and missing data. With `radial=True` the grid checks,
`scales_kpc` normalization and whole-bin `coarsen_to` rules follow `stack_profiles`.
For other arrays ensure that their axis coordinates already agree.

## Deposit and sample fields

By default `ParticleDeposit` distributes each quantity linearly among neighbouring grid centres.
`values` holds sums and `density` divides by cell length, area or volume. Weighted results contain
means and their denominator `weight`. Arrays follow bin axis order with vector components last.
`GridSample` and its detached equivalent `sample_grid` interpolate between grid centres.

```python
x, y, z = [Bin1D(axis, edges=[-2, -1, 0, 1, 2]) for axis in "xyz"]
grid = x @ y @ z
mass = p.ParticleDeposit(grid, method="cic")
speed = p.ParticleDeposit(grid, "vel", weight_field="mass")
points = [[0., 0., 0.]]
sample = Pipeline({
    "grid": mass,
    "rho": p.GridSample(points, field="density", source=mass),
    "temp": p.SPHSample(points, "temp"),
})(gas)
np.testing.assert_allclose(sample["grid"]["values"].sum(), gas["mass"].sum())
np.testing.assert_allclose(sample["rho"], [2])
np.testing.assert_allclose(sample["temp"]["values"], [1e4])
```

Use `method="ngp"` for the containing cell or `method="sph"` on 2D and 3D grids.
Discrete kernels are normalized for each selected particle centre. Unresolved kernels fall back to CIC.
Use the existing `bins.sph_render` to include contributions from outside the grid. For periodic
deposition set `periodic=True` and use the grid extent as the box.
`SPHSample` weights gas directly by $mW/\rho$ out to twice the smoothing length.
`coverage` reports the weight sum and the default estimate is NaN without support.
With `box_size` only the nearest periodic image contributes.

## Clump trees, isosurfaces and transport

Here the density interface at x = 0 stretches from the first to the last cell centres and has
area 9 kpc². Normals default toward decreasing values. For an isotherm, pass a mass-weighted
temperature grid to `IsoSurface` with `field="values"`.

```python
mesh = p.IsoSurface("2 Msol kpc^-3", source=mass)
volume = p.SurfaceVolumeFlux(source=Pipeline({"surface": mesh, "velocity": speed}))
flux = p.SurfaceMassFlux(source=Pipeline({"surface": mesh, "density": mass, "velocity": speed}))
geometry = Pipeline({
    "groups": p.GridClumps([1, 2], source=mass),
    "mesh": mesh, "transport": flux,
})(gas)
tree = p.clump_tree(geometry["groups"])
assert tree.children(1) == (2,) and tree.mask(2).sum() == 32
np.testing.assert_allclose(geometry["mesh"]["area"].in_units("kpc^2"), 9)
np.testing.assert_allclose(geometry["transport"]["net"].in_units("Msol km s^-1 kpc^-1"), 180)
```

`clump_tree` also accepts `ParticleClumps` results. Grid thresholds are inclusive with 6, 18 or 26
neighbours. The surface interpolates linearly within tetrahedra, skipping incomplete cells.
Opposing facets on a zero-thickness ridge cancel. Unwrap periodic regions first.
Supply custom geometry with `triangular_surface(vertices, faces)` using right-hand vertex order.
`surface_volume_flux(mesh, velocity)` takes the dot product of the velocity at each centroid with the oriented area vector.
`surface_mass_flux(mesh, velocity, density=rho)` also requires a mass density. Inflow is negative and outflow positive.
The two calculators check the exact input names before execution. Zero density gives zero mass flux. Missing or
failed inputs cannot switch the output units. Use `run(errors="collect_partial")` on an outer Pipeline to inspect
independent successes alongside failures. Direct value access raises on collected errors.
Check curved surfaces for convergence with finer grids.

A bare threshold uses the field's original scale. Bind a comoving quantity to
its own snapshot before constructing `IsoSurface` or `GridClumps`. Both plans
retain the physical cut after the snapshot is released. Mask an entire field
array at the top level. A nested masked block is ambiguous. The tree keeps
its own label snapshot, so rebuild it to query edited groups.
See [ADR-099](adr/0099-grid-and-surface-geometry.md) for replay and version changes.

## Chunked I/O, FITS coordinates and power spectra

Store one scalar field per HDF5 file, retaining edges and units. Integrating along z weights each cell
by its physical thickness. Use `reduction="sum"` for channels already containing integrated values.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

product = sample["grid"]
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "density.h5"
    p.write_product(product, path, field="density", chunks=(2, 2, 2))
    half = p.read_product(path, region=(slice(0, 2), slice(None), slice(None)))
    assert half["density"].shape == (2, 4, 4)
    column = p.reduce_product(path, "z", reduction="integral")
    np.testing.assert_allclose(column.in_units("Msol kpc^-2")[:, 0], [12, 12, 4, 4])
    p.write_fits(product, Path(tmp) / "density.fits", field="density")
spectrum = p.power_spectrum(product, field="density")
np.testing.assert_allclose(spectrum["variance"].sum(), 1)
```

To generate a product in blocks, pass a function as `values` to `write_product`. It receives global
slices and returns one block. `iter_product_chunks` yields global slices and local products and
also reads `write_ppv` files. FITS export requires regular linear coordinates. Axis one matches
the first bin axis and pixel one the first cell centre. C-order readers see reversed dimensions.
There is no assumed sky projection or observer frame.

Spectra require regular Cartesian spatial grids. The default subtracts the mean and uses angular
wavenumber $k=2\pi/\lambda$. Shell power averages $V|\mathrm{FFT}/N|^2$, where V is the
physical grid measure and N the total number of cells. The default shells' `variance` sums
to the field variance. Use `PowerSpectrum` in a calculation graph. Frequency binning runs in
blocks, while the input grid and real FFT result must fit in memory.
For periodic vector velocities use [`velocity_spectrum`](simulation_measurements.md) to
separate longitudinal and transverse energy. Over matching nonzero shells, half the sum of the
three component variances gives the kinetic energy per unit mass in each shell.
