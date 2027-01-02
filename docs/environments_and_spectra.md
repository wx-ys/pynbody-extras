# Galaxy environments, spectral lines and gas structure

[中文](environments_and_spectra.zh-CN.md) · [Star formation and feedback](formation_and_feedback.md)

Run the examples in order. The small sample uses independent inputs to check geometry and conservation. It does not model a self-consistent plasma. For a real galaxy, select the members, unwrap boundaries and establish a common center, velocity frame and orientation. Use `sim.gas` or `FamilyFilter("gas")` for gas-only measurements.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.filters import Ellipsoid, FamilyFilter
from pynbodyext import properties as p

sim = pynbody.new(gas=4, star=2, dm=1)
sim.properties["time"] = SimArray(10., "Gyr")
sim["pos"].units = "kpc"
sim["vel"].units = "km s^-1"
sim["mass"].units = "Msol"
sim["mass"][:] = [1e5] * 4 + [2e5] * 2 + [4e6]
sim["phi"] = SimArray([0, 0, 0, 0, -1, -1, -2], "km^2 s^-2")
sim.star["x"][:] = [0.25, 1.25]
sim.star["tform"] = SimArray([9.9, 5.0], "Gyr")
sim.star["H"] = np.array([0.74, 0.75])
sim.star["Fe"] = np.array([0.001, 0.0005])
sim.star["O"] = np.array([0.005, 0.003])
sim.star["metals"] = np.array([0.02, 0.01])

gas = sim.gas
gas["pos"][:] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
gas["vel"][:] = 50 * np.asarray(gas["pos"])
gas["rho"] = SimArray([1, 2, 3, 4], "1e6 Msol kpc^-3")
gas["temp"] = SimArray([2, 3, 4, 5], "1e6 K")
gas["tcool"] = SimArray([1, 2, 3, 4], "Gyr")
gas["smooth"] = SimArray(np.full(4, 0.3), "kpc")
gas["nH"] = SimArray(np.full(4, 0.01), "cm^-3")
gas["ne"] = SimArray(np.full(4, 0.012), "cm^-3")
gas["cs"] = SimArray(np.full(4, 200.), "km s^-1")
gas["B"] = np.tile([0., 0., 2.], (4, 1))
gas["p"] = SimArray(np.full(4, 1e-12), "erg cm^-3")
```

## Where are the metals and how much mass can thermal pressure support?

Orient an ellipsoid with the stellar principal axes. Its semiaxes follow the three columns of an orthonormal matrix. The boundary is excluded. The aperture selects members while the radial bins use the current frame. Align the disk to xy first for disk-plane radii.

```python
frame = p.PrincipalAxes(source=p.InertiaTensor().filter(FamilyFilter("star")))
stars = FamilyFilter("star") & Ellipsoid("2 kpc", "1 kpc", "0.5 kpc", axes=frame)
calc = Pipeline({
    "metal": p.ChemicalEvolution([0, 1, 2], age_edges=[0, 1, 10],
                                 metallicity_field="metals").filter(stars),
    "halo": p.HaloEquilibrium(["0 kpc", "0.5 kpc", "2 kpc"],
                              cosmic_baryon_fraction=0.16,
                              mean_molecular_weight=0.6, cooling_time_field="tcool"),
    "peak": p.CenterOffset(scale="2 kpc"),
})
data = CalculatorBase.from_key(calc.signature_key)(sim)
np.testing.assert_allclose(data["metal"]["metal_mass"].sum(), 6000)
np.testing.assert_allclose(data["peak"]["normalized_distance"], 0.5)
```

- `ChemicalEvolution` weights stars by current mass by default. Use `family="gas"` for gas. Supply H, Fe, O and optional total metals as mass fractions. Solar mass ratios use log ε(H, Fe, O) = (12, 7.50, 8.69) and atomic weights. Override `solar_fe_h` and `solar_o_fe` for another reference. Bracket abundances average individual logarithms. Zero fractions exclude only affected log ratios. Linear mass budgets include all selected particles. Gradients fit the particle logs with mass weights in dex/kpc. Compare the inventories of different families with metal transport measurements.
- Bare chemical radii use kpc and the last bin includes its right edge. Supply `age_edges` in Gyr for an `age_profile` in the same spatial aperture. This excludes negative formation times. The relation describes current members and cannot establish their birth sites.
- `HaloEquilibrium` uses native position units for bare edges and half-open spherical shells. Baryon fractions compare enclosed gas plus stars with total mass at outer edges. Retention divides by the supplied cosmic fraction. Midpoints give free-fall times, hydrostatic masses and ratios to actual enclosed mass. Volume-weighted thermal pressure uses a supplied pressure, specific energy or temperature with an explicit molecular weight. Derivatives retain their sign and require adjacent populated shells. A cooling time or loss rate enables `cooling_to_free_fall`.
- `CenterOffset` measures the displacement from the potential minimum to the gas density maximum. For snapshots without `phi`, supply `reference=p.CenPos("com")` to compare with the center of mass. Choose `box_size` for minimum-image displacements in a cubic periodic domain.

For an integrated elemental **number ratio**, use the [population guide](galaxy_populations.md)
and `AbundanceProfile`. It combines the element totals before taking the logarithm.
With nonuniform abundances this differs from the mean of the particle logarithms above.

## Can ambient gas strip a satellite disk?

Exclude the satellite's own bound gas. Sample the shell including its inner edge and excluding its outer edge. Density divides mass by occupied particle volume. Temperature and bulk velocity use mass weights. Ram pressure multiplies density by squared relative speed. For face-on flow, `stripping_pressure` estimates the restoring pressure as 2πGΣgasΣstars. A ratio above one indicates a stripping condition. It cannot determine the mass lost.

```python
restoring = p.stripping_pressure(SimArray(5., "Msol pc^-2"), SimArray(50., "Msol pc^-2"))
wind = p.SatelliteEnvironment("2 kpc", inner_radius="0.5 kpc",
                              velocity=(100, 0, 0), restoring_pressure=restoring)(gas)
catalogue = SimArray([[0., 0., 0.], [1., 2., 3.], [9., 0., 0.]], "Mpc")
local = p.neighbour_density(catalogue, k=1, box_size="10 Mpc", projection="z")
np.testing.assert_allclose(local["distance"].in_units("Mpc")[0], 1)
ranked = p.neighbour_environment(catalogue, [1, 2, 3], boxsize="10 Mpc", radius="2 Mpc",
                                 orders=(1,), sightline_axis=2, half_depth="5 Mpc")
reused = p.neighbour_density(ranked, k=1, mean_density="0.03 Mpc^-2")
np.testing.assert_allclose(reused["overdensity"], local["overdensity"])
assert wind["count"] == 3
```

- Pass existing `ParticleTrajectories` and a mapping from snapshots to gas views in the same frame to `p.orbit_environment(tracks, snapshots, "20 kpc", query_index=0)`. A callable can load each snapshot on demand. The result preserves the original order and reasons for gaps. Empty shells give NaN.
- Supply one catalogue row per object. `neighbour_density` excludes each query itself and uses k/V at the kth neighbour or k/A in projection. The default periodic mean uses the count divided by the box volume or area. Outside a periodic box, supply `mean_density` to request overdensity δ. Zero radius or insufficient neighbours give undefined density. `NeighbourDensity` applies the same calculation to selected particle positions.

Passing a `NeighbourEnvironment` reuses the measured distances in target order.
The ranks retain `sightline_axis`, `half_depth` and `length_unit`. Omitting
`projection` inherits the measured geometry. An explicit conflict raises an
error. Supply the mean density for the selected population and depth. Bare
distances use kpc. Both the aperture and slab include their boundaries.
The tree finds candidates and the original coordinates determine membership.

## Extract lines from pixels and sightlines

The first two axes index pixels. Velocity increases toward the remaining positive axis. The cube contains channel integrals. Choose particle weights or volume emissivity. An `atomic_mass` activates thermal broadening, added in quadrature with the instrumental Gaussian width. Flux outside a finite window stays outside it.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

grid = Bin1D("x", edges=[-1, 0.5, 2]) @ Bin1D("y", edges=[-1, 0.5, 2])
channels = np.linspace(-1000, 1000, 257)
cube = p.PPVCube(grid, channels, atomic_mass="16 m_p", instrumental_sigma="20 km s^-1")(gas)
slit = np.array([[True, False], [True, False]])
pv = p.position_velocity(cube, axis="x", mask=slit)
np.testing.assert_allclose(pv.sum(axis=0), p.ppv_spectrum(cube, mask=slit))
with TemporaryDirectory() as folder:
    p.write_ppv(cube, Path(folder) / "line.h5")

ray = p.Sightline((0, 0, -1), (0, 0, 2), "nH", velocity_edges=channels,
                  electron_field="ne", magnetic_field="B", magnetic_unit="uG")(gas)
np.testing.assert_allclose(ray["velocity_column"].sum(), ray["column_density"])
field = p.MagneticDiagnostics(magnetic_unit="uG")(gas)
np.testing.assert_allclose(field["plasma_beta"], 2 * np.pi)
```

- In a PPV spectrum or position–velocity diagram, every requested channel needs an observed value. An unknown aperture member also prevents the sum. Missing channels outside the aperture do not contribute. A fully visible masked array keeps its weight units.
- In `absorption_line`, the first edge reaching 5%, 50% or 95% sets that percentile across a transparent interval. A unit conversion can round either endpoint. The calculation accounts for this uncertainty at a gap. For a sightline, optical-depth weighting uses the integrated channel columns. See [ADR-102](adr/0102-observation-inputs-and-geometry.md) for version changes.
- Bare velocities use km/s. Aperture masks match the first two cube dimensions (x, y). HDF5 export preserves geometry and units and refuses to overwrite files. The temporary example directory is removed on exit.
- `Sightline` integrates a cubic spline on a finite segment in physical kpc. Supply `smooth` as h with support radius 2h. Only the kernel overlap contributes. Supply number density or an element mass fraction with atomic mass and optional ion fraction. Positive velocities point toward the end. The per-channel `velocity_column` excludes absorption cross sections and radiative transfer. Use `thermal_broadening=True` with atomic mass to broaden the sightline spectrum.
- `MagneticDiagnostics` measures magnetic pressure, plasma beta, Alfvén speed and Mach number in the current velocity frame. Supply G, mG, uG, nG or T for raw fields. Dimensional Gaussian fields convert directly. Undo comoving or code scaling first. A zero field gives undefined ratios. DM uses pc cm⁻³ and RM uses rad m⁻². Positive magnetic fields point toward the end. No cosmological factors are applied.

## Compare image segments and particle groups

Use one gas sample to compare connected regions in projection, particle groups and velocity structure.

```python
peaks = p.ImageClumps("1 cm^-2", field="column_density",
                      source=p.ColumnDensity(grid, "nH"))(gas)
groups = p.ParticleClumps("1.5 kpc", density_thresholds=(1e5, 2e6),
                          min_particles=2)(gas)
flow = p.Turbulence(neighbours=3)(gas)
pairs = p.VelocityStructureFunction(["0 kpc", "1 kpc", "2 kpc"])(gas)
np.testing.assert_allclose(flow["divergence"], 150)
assert pairs["count"].sum() == 6
np.testing.assert_array_equal(groups['parent'], [0, 1])
```

- `ImageClumps` or `segment_image` accepts 4 or 8 connectivity and returns labels in image order (y, x) with Gini and M20 per region. Choose `surface_brightness=True` to account for unequal pixel areas when measuring morphology on brightness maps.
- `ParticleClumps` groups by linking length. Increasing density thresholds use M☉/kpc³. Zero labels indicate unassigned particles. Positive IDs are unique across levels. Row i describes ID i+1 and `parent=0` marks a root. Compare masses within one level since members can recur across levels. For `binding=True`, unwrap positions and omit `box_size` before using the isolated `SelfBinding` calculation.
- `Turbulence` fits local velocity gradients, returning divergence, vorticity and trace-free shear. Degenerate fits return NaN. Mach numbers use the current velocity frame and an explicit sound speed. Set `sound_speed_field=None` to omit them. Structure functions count each unordered noncoincident pair once in half-open separation bins. Second-order total increments equal longitudinal plus transverse contributions. Batching bounds memory, though full-range pair counts can take quadratic time.

## Multiple X-ray bands

Two temperatures and two energy channels illustrate integration. Use a spectral table matching the selected gas and abundance conventions in scientific applications.

```python
model = p.xray_band_table([1e6, 1e7], [0.5, 2., 8.],
                          [[2e-23, 1e-23], [3e-23, 4e-23]])
maps = p.XRayBands(model, bins=grid)(gas)
soft = maps["bands"]["soft"]["luminosity"]
hard = maps["bands"]["hard"]["photon_luminosity"]
assert np.isfinite(maps["hardness_ratio"][0, 0])
```

Supply K and keV. The energy coefficient in erg cm³ s⁻¹ keV⁻¹ is constant within a channel and multiplies nₑ nH and particle volume. Table axes are temperature, optional hydrogen nucleus density and energy channel. An additive metal table requires a metallicity field in solar units. Coefficients interpolate linearly in log T and optional log nH. Out-of-range inputs raise errors.

Soft and hard bands default to 0.5–2 and 2–8 keV. Multiply observed limits by 1+z for source-frame integration. Photon rates integrate reciprocal energy over actual overlaps. Hardness is (H−S)/(H+S), with NaN at zero denominator. For custom bands supply `hardness=(soft_name, hard_name)` or `None`. Omit the grid for total luminosities. Surface brightness is intrinsic and excludes distance effects, absorption and detector response.
