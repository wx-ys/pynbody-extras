# Projected observables, flows and statistics

[中文](observations_and_flows.zh-CN.md) · [Gas inputs](gas_dynamics.md) · [Spatial grids](fields_and_dynamics.md)

Run the nine blocks in order. This artificial cube samples one gas element per cubic kpc. The left half has three times the density of the right half. The field values, emission coefficients and instrument parameters exercise the interfaces. Use calibrated inputs for scientific analysis.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D, Pipeline

gas = pynbody.new(gas=64)
xyz = np.indices((4, 4, 4)).reshape(3, -1).T - 1.5
rho = np.where(xyz[:, 0] < 0, 3e6, 1e6)
gas["pos"] = SimArray(xyz, "kpc")
gas["mass"] = SimArray(rho.copy(), "Msol")
gas["rho"] = SimArray(rho, "Msol kpc^-3")
gas["vel"] = SimArray(np.tile([10., 0, 0], (64, 1)), "km s^-1")
gas["temp"] = SimArray(np.where(rho > 2e6, 2e6, 6e6), "K")
gas["smooth"] = SimArray(np.ones(64), "kpc")
gas["iord"] = np.arange(64, dtype=np.uint64)
x, y, z = [Bin1D(a, edges=[-2, -1, 0, 1, 2]) for a in "xyz"]
grid = x @ y @ z
mass = p.ParticleDeposit(grid, method="ngp")
speed = p.ParticleDeposit(grid, "vel", weight_field="mass", method="ngp")
temp = p.ParticleDeposit(grid, "temp", weight_field="mass", method="ngp")
```

## 1. Observation geometry and X-ray flux

Use the same redshift for the geometry and the band table. For a nearby source, for example, use `observation_geometry(0, luminosity_distance="10 Mpc")` with a zero-redshift band table. Alternatively provide one angular diameter distance or angular scale in physical kpc per arcsecond. The cosmology route takes a snapshot or a mapping for flat matter plus a cosmological constant and an observer at redshift zero.

```python
cosmo = {"h": 0.7, "omegaM0": 0.3, "omegaL0": 0.7}
geometry = p.observation_geometry(0.3, cosmology=cosmo)
species = p.GasSpecies(0.75, electron_abundance="xe")
gas["xe"] = np.ones(64)
table = p.xray_band_table([1e6, 1e7], [0.5, 4, 16],
                          [[1e-24, 2e-24], [3e-24, 4e-24]], redshift=0.3)
bands = p.XRayBands(table, bins=x @ y, electron_field=species.field("ne"),
                    hydrogen_field=species.field("nH"))
obs = p.XRayObservation(geometry, source=bands, aperture="1 kpc",
                         effective_area={"soft": "20 cm^2", "hard": "10 cm^2"},
                         exposure="1000 s")(gas)
soft = obs["bands"]["soft"]
flux = soft["energy_surface_brightness"] * obs["pixel_solid_angle"]
np.testing.assert_allclose(flux.sum(), soft["total_energy_flux"])
path = p.absorption_path(0, [0.3, 0.6], cosmology=cosmo, coverage=[0.8, 1.])
volume = p.survey_volume(0.1, 0.3, "1 deg^2", cosmology=cosmo)
```

The intrinsic table already selects the corresponding rest-frame band. Energy flux is L/(4π D_L²) and photon flux is the photon luminosity times (1+z)/(4π D_L²). Each pixel uses its own physical area and D_A. The circular aperture includes pixels by center and does not extend the map. Leave the dimensionless Compton y unchanged.

Expected counts assume a constant effective area within each band and the stated exposure. Apply the existing image PSF and noise tools separately as appropriate. There is no spectral redistribution. Pass `path["delta_x"]` to `column_density_distribution`, or supply observed ΔX directly. Coverage is the fraction of absorption distance observed. Sum disjoint intervals for redshift gaps. Survey volume is comoving.

The redshift in the band table and the distance model must agree after conversion to a dimensionless value. For example, a value of 1 in units of 0.1 corresponds to z = 0.1. The observation keeps its own copies of the projected edges and band limits.

## 2. Single-plane weak lensing

Orient and center the particles and choose a line-of-sight depth before measuring. The example uses all particles in the cube. For a full simulation select all relevant mass components. Supply physical Σcrit in Msol/kpc² or compute it from the lens and source redshifts.

```python
crit = p.lensing_geometry(0.3, 1., cosmology=cosmo)["sigma_crit"]
plane = p.ParticleDeposit(x @ y, method="ngp")
lens = p.LensingMap(crit, source=plane)(gas)
profile = p.LensingProfile(Bin1D("rxy", edges=[1, 2, 3]), crit)(gas)
np.testing.assert_allclose(profile["enclosed_mass"][-1], gas["mass"].sum())
np.testing.assert_allclose((lens["kappa"] * crit * lens["cell_measure"]).sum(),
                           profile["enclosed_mass"][-1])
unknown = p.lensing_profile([1, 2], [1e7], crit)
assert not unknown["inner_known"] and np.isnan(unknown["delta_sigma"][0])
```

The flat model uses D_ls = (χ_s − χ_l)/(1+z_s) for background sources. Foreground or coincident sources have zero efficiency. The convergence map is Σ/Σcrit after optional uniform background subtraction. Each radial estimate subtracts annulus-averaged Σ from the interior average at the outer edge. The reported shear is ΔΣ/Σcrit. The profile includes particles interior to the first edge. With detached annular masses and a positive first edge, give `inner_mass` to obtain enclosed quantities. A uniform sheet cancels in ΔΣ.

The map retains the pixel areas and edges used for the measurement. Editing the source map later leaves the mass integral above unchanged. Missing densities yield NaN even in the foreground. A positive infinite critical density with an explicit unit still requires surface-density dimensions. A masked critical density cannot define a lens. See [ADR-102](adr/0102-observation-inputs-and-geometry.md) for replay and migration.

## 3. Disc magnetic fields and cosmic ray pressure

The example sets a purely toroidal field in microgauss. Use `magnetic_unit` for unlabelled numbers following the same convention as `MagneticDiagnostics`.

```python
gas["B"] = np.column_stack((-xyz[:, 1], xyz[:, 0], np.zeros(64)))
gas["ecr"] = SimArray(np.full(64, 30.), "km^2 s^-2")
disc = p.DiscMagneticField([0, 0, 1], [0, 0, 0], radial_edges=[0, 1, 2, 3],
                           magnetic_unit="uG")(gas)
np.testing.assert_allclose(disc["toroidal_fraction"], 1)
cr = p.CosmicRayPressure("ecr", gamma=4/3)(gas)
np.testing.assert_allclose(cr["pressure"], cr["energy_density"] / 3)
```

The positive azimuthal basis is the normal crossed with the radial unit vector. Pitch is atan2(B_R, B_φ) modulo π in [−π/2, π/2). On the axis only B_z is defined. Energy fractions use volume-weighted B² over valid bases. Radial reversals compare the signs of adjacent volume-weighted means of B_φ. A zero or missing ring gives no reversal. For specific cosmic ray energy u, pressure is (γ−1)ρu. Neither pressure alone nor its gradient supplies the full magnetic tension force.

## 4. Streamlines and magnetic field lines

Follow a static vector field with normalized fourth-order Runge–Kutta steps in arc length. Supply a velocity or magnetic vector in xyz order, and scalar fields for sampling on the same line. The grid and SPH examples agree in uniform flow.

```python
maps = Pipeline({"velocity": speed, "temp": temp})
line = p.Streamline([0, 0, 0], step=0.25, length=1., field="velocity",
                    fields=("temp",), source=maps)(gas)
np.testing.assert_allclose(line["position"][:, 0], line["arc_length"])
smoothed = p.SPHStreamline([0, 0, 0], step=0.25, length=1.,
                           fields=("temp",))(gas)
np.testing.assert_allclose(smoothed["position"], line["position"], atol=1e-12)
```

The length is per direction in kpc. Inspect `termination` on each side, `coverage` for vector support, and `fields` for individual scalar values. Coordinates stay unwrapped and `crossings` gives signed periodic offsets relative to the seed. SPH reuses a neighbor index and reports the sum of volume-kernel weights. Use particle trajectories to study evolution in time.

## 5. Finite rays, inclined views and radiative transfer

`grid_ray` traverses piecewise constant cells in distance order. It reports grid indices in bin order, entry and exit points in xyz, and actual path lengths. The example integrates mass along x and evaluates a uniform emitting slab separately.

```python
start, end = [-2, 0, 0], [2, 0, 0]
data = mass(gas)
ray = p.grid_ray(data, start, end, field="density")
np.testing.assert_allclose(ray["integral"].in_units("Msol kpc^-2"), 8e6)
view = p.off_axis_projection(data, [0, 0, 0], [1, 1, 0], width=2,
                             depth=2, resolution=(4, 4), field="density")
np.testing.assert_allclose(view["coverage"], 1)
slab = {**data, "emissivity": SimArray(np.full((4, 4, 4), 2.), "K kpc^-1"),
        "opacity": SimArray(np.ones((4, 4, 4)), "kpc^-1")}
transfer = p.ray_transfer(slab, start, end)
np.testing.assert_allclose(transfer["intensity"].in_units("K"), 2 * (1 - np.exp(-4)))
```

The integral uses length weights. `weight_field` additionally weights the mean and central variance. `peak_depth` is the midpoint of the first maximum segment measured from the start. Coverage is valid length divided by the requested length. Off-axis projection samples parallel rays through pixel centers, returning horizontal then vertical axes. Use the mean for finite thickness slices.

For multiple deposited products, use a pipeline keyed by field. Each product supplies its matching field if present, otherwise its values. `GridRay` and `OffAxisProjection` accept a calculator source. Transfer solves dI/ds = j − αI from start to end in each cell, with no scattering. Missing interior material makes the result unknown. External space is vacuum.

## 6. Shock diagnostics

First use simulator flags with declared conventions when available. Here a separate analytic Mach 3 example tests a normal directed from upstream to downstream. Bare inputs use g/cm³, erg/cm³, K and km/s.

```python
up = {"rho": 1e-24, "pressure": 6e-15, "temp": 100., "vel": [3., 0, 0]}
down = {"rho": 3e-24, "pressure": 66e-15, "temp": 1100/3, "vel": [1., 0, 0]}
jump = p.shock_jumps(up, down, [1, 0, 0], frame="box")
assert jump["consistent"]
np.testing.assert_allclose(jump["mach"], 3)
gas["flag"] = (xyz[:, 0] == 0.5).astype(int)
gas["rate"] = SimArray(np.full(64, 2.), "erg s^-1")
flags = p.ShockDiagnostics("flag", frame="box", dissipation_field="rate",
                           dissipation_basis="power")(gas)
np.testing.assert_allclose(flags["total_power"], 32)
```

`flagged_count` counts gas elements. A single shock can span multiple elements. Give the measured dissipation basis as `specific`, `volume` or `power` for physical power per mass, per volume or per element. If the normalization or time unit is unknown, keep only flags. The frame label records the shared velocity frame without transforming the data.

`DirectionalShocks(source=candidates, frame="halo")` checks existing `DirectionalCGM` candidates using neighboring cell averages. `candidate`, `contact` and `consistent` distinguish compressive jumps, likely contacts and agreement with the locally planar adiabatic ideal-gas model at fixed composition. They do not identify independent shock surfaces.

## 7. Density-weighted velocity spectra

The default mass mean removes uniform translation. The second example adds a single transverse wave to the grid. Uniform physical sampling and a periodic continuation of the box are assumed.

```python
products = Pipeline({"velocity": speed, "density": mass})
spectrum = p.DensityVelocitySpectrum(source=products, density_power=0.5,
                                     mean="mass")(gas)
np.testing.assert_allclose(spectrum["total_energy"], 0, atol=1e-18)
v = np.asarray(speed(gas)["values"]).copy()
v[..., 1] = np.sin(np.pi * np.arange(4)[:, None, None] / 2)
weighted = p.density_velocity_spectrum(v, data["density"], 4., density_power=1/3)
assert weighted["energy"].sum() > 0
```

The transformed vector is ρᵖ(v−u), with `mean="mass"`, `"volume"` or `"none"` selecting u. For p=1/2, the shell sum measures kinetic energy per volume. For p=1/3 it measures a scale statistic in units of density to the two-thirds power times speed squared. Longitudinal and transverse parts describe this weighted field. Velocity may be missing in vacuum unless using the volume mean.

Shells exclude the zero mode. `zero_energy` reports it separately because velocity centering can leave a weighted mean. `total_energy` includes it unless `remove_zero=True`, and includes `excluded_energy` from nonzero modes outside the requested range. Use the original `velocity_spectrum` for volume-weighted velocities.

## 8. Common extrema and conditional distributions

Keep the selected member's ID and associated fields before releasing the particles. The hot side of this cube contributes one quarter of the mass in every sampled annulus.

```python
radius = Bin1D("rxy", edges=[0, 1, 2, 3])
peaks = p.ParticleExtrema(radius, "rho", fields=("pos", "temp", "vel"))(gas)
assert peaks["valid"].all()
np.testing.assert_array_equal(peaks["id"], gas["iord"][peaks["index"]])
phase = radius @ Bin1D("temp", edges=[1e6, 3e6, 1e7])
hot = p.ConditionalDistribution("temp", field="mass.sum", threshold="3e6 K",
                                per_dex=True, source=phase)(gas)
np.testing.assert_allclose(hot["above_fraction"], 0.25)
weights = SimArray([1., 3.], "Msol")
moment = SimArray([10., 90.], "Msol km s^-1")
means = p.conditional_distribution(weights, 0, [0, 1, 3], numerator=moment)
np.testing.assert_allclose(means["forward_mean"], [10, 25])
```

Use `ParticleExtrema` with bins or `ParticleClumps`, or `sample_at_extrema` with aligned arrays and positive integer labels (zero is background). The first finite tied extremum in input order wins. A missing companion does not change that choice. Inspect `valid` before using integer IDs, which can legitimately be zero. `index` refers to the current selection.

Use sums or counts along a named axis or index. `fraction` is per cell. `density` is per linear unit or per dex. `forward` and `reverse` include the current bin. `above_fraction` counts bins beginning at or above an exact edge. Missing data in occupied cells must be resolved. Empty slices have undefined fractions. For weighted means give the separately summed numerator and denominator, preserving both through accumulation.
