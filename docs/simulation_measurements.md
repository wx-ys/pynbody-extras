# Measurements from simulation particles and catalogues

[中文](simulation_measurements.zh-CN.md) · [Measurement index](../pynbodyext/properties/README.md)

Each example runs independently. Use filters and transforms upstream to choose families, unwrap periodic coordinates, centre the object and subtract its bulk velocity. Particle calculators compose with `Pipeline` and Study. Standalone operations accept detached arrays. See individual docstrings for units.

## Multi-band photometry and isophotes

```python
import numpy as np
import pynbody
from pynbodyext.properties import StellarPhotometry, isophote_shape, stack_profiles

stars = pynbody.new(star=4)
stars["pos"].units, stars["mass"].units = "kpc", "Msol"
stars["x"][:] = [1, 2, 3, 4]
stars["mass"][:] = 1
stars["blue"] = np.array([6., 2., 1., 1.])
stars["red"] = np.array([1., 1., 1., 1.])
phot = StellarPhotometry(("blue", "red"), [0, 2.5, 5])(stars)
np.testing.assert_allclose(phot["r50"], [1, 2])
stack = stack_profiles([phot, None], "color")
assert stack.values.shape == (3, 2, 1)
shape = isophote_shape([[2., 2.], [0., 0.]], 1)
np.testing.assert_allclose([shape["area"], shape["axis_ratio"]], [2, 0.5])
```

- `StellarPhotometry` uses projected radii in the current xy plane by default. Set `projected=False` for spherical radii. Provide linear luminosities in a common photometric system or set `magnitudes=True` for magnitudes. Optional `zero_points` refer to linear inputs converted to the first band's units.
- R₂₀, R₅₀ and R₈₀ are the first sampled radii at which the cumulative light reaches the respective fractions. All tied radii enter together. Concentration is 5 log₁₀(R₈₀/R₂₀). `half_light_to_mass` divides R₅₀ by the half-mass radius. Radii use the full selection. Rings restrict the annular photometry only and include the last upper edge. Magnitudes have shape (bands, rings). Colours subtract consecutive bands in input order. `stack_profiles` aligns the ring axis and verifies band order.
- `isophote_shape` accepts image arrays in (row y, column x) order and optional `x_edges` and `y_edges`. Include pixels at or above the threshold, or specify `upper` for a half-open brightness interval. Ellipticity 1−b/a follows from the geometric moments of the pixel rectangles. Circular regions have no unique position angle.

## Free fall, iterative unbinding, winds and apertures

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.properties import (
    DirectionalCGM, FreeFallProfile, GasAperture, GasProjection,
    IterativeUnbinding, WindProfile,
)

s = pynbody.new(gas=4, dm=1)
s["pos"].units, s["vel"].units, s["mass"].units = "kpc", "km s^-1", "Msol"
s["mass"][:] = [1, 1, 1, 1, 1e10]
gas = s.gas
gas["x"][:] = [-0.5, 0.5, -1.5, 1.5]
gas["vx"][:] = [-10, 20, 2, 1000]
gas["tcool"] = SimArray([1, 2, 1, 3], "Gyr")
gas["temp"] = SimArray([1e4, 1e4, 1e5, 1e5], "K")
gas["rho"] = SimArray(np.ones(4), "Msol kpc^-3")
gas["power"] = SimArray(np.ones(4), "erg s^-1 kpc^-3")
edges = [0, 1, 2]
gravity = FreeFallProfile(edges, cooling_time_field="tcool")(s)
np.testing.assert_allclose(gravity["enclosed_mass"], [1e10, 1e10 + 2], rtol=1e-15)
core = IterativeUnbinding(method="direct", softening="0.01 kpc")(s)
assert core["converged"] and core["bound"].sum() == 4

grid = Bin1D("x", edges=[-2, 0, 2]) @ Bin1D("y", edges=[-1, 1])
maps = GasProjection(grid, emissivity_field="power", sz=False)
result = Pipeline({
    "aperture": GasAperture(source=maps, radius=3, r500=5),
    "wind": WindProfile(edges, axis=(1, 0, 0), v200=100, min_v200=0.1),
    "cgm": DirectionalCGM(edges, [[1, 0, 0], [-1, 0, 0]], [2*np.pi, 2*np.pi]),
})(gas)
np.testing.assert_allclose(result["aperture"]["xray"]["integral"], 4)
np.testing.assert_allclose(result["cgm"]["candidate_radius"], [1, 1])
```

- **Gravity and cooling**. Give `FreeFallProfile` all gravitating families. The default is √(3π/32Gρ̄) using the mean density inside r with M(<r). Use `boundary="inclusive"` for M(≤r) and `definition="local"` for √(2r³/GM). Omit edges for per-particle results. Shell `cooling_to_free_fall` divides mass-weighted cooling time by the free-fall time at the shell midpoint. On the same subset of gas with both times available, `mean_cooling_to_free_fall` averages individual ratios and `ratio_of_means` divides the two means.
- **Membership**. `IterativeUnbinding` uses the existing native gravity solver on an unwrapped, isolated candidate. Each pass recomputes bulk velocity and self-potential on current members. The criterion adds the full specific potential to kinetic energy per unit mass in that frame and optional specific gas internal energy. All members with nonnegative specific energy leave simultaneously. Stop at stable membership, an empty candidate or the iteration limit. Inspect `converged`, `removed_at` and `specific_energy`. Use direct summation for marginal cases.
- **Transport**. The second axis of `WindProfile` is polar cones followed by equatorial belt. The cut is the larger of `vmin` and `min_v200 × v200`. Expansion is off by default. Supply `hubble_rate` when appropriate. Inflow mass flux is negative and outflow positive. Momentum rates are nonnegative. Outflow velocity percentiles use mass and m vᵣ weights separately. Supply `line_of_sight` for signed projected velocities on the same selection.
  The default `percentile_method="inverted_cdf"` selects the first speed reaching each cumulative weight fraction. Use `"interpolated"` for shifted cumulative interpolation. Both combine equal speeds before measuring. Read `uncertain_count` and `uncertain_mass` (Msol) by shell and zone for unresolved radial projections before the speed cut. See [ADR-100](adr/0100-formation-and-wind-budgets.md).
- **Directions**. `DirectionalCGM` assigns gas to the nearest supplied direction and computes mass-weighted shell means. Supplied solid angles govern coverage and voting. Select the strongest adjacent multiplicative change or the first crossing of a `threshold`. Empty shells break adjacency. These candidates require separate physical diagnostics to establish a shock.
- **Apertures**. Use `GasAperture` on a `GasProjection` or `gas_aperture` on detached maps. Assuming uniform pixels, apportion X-ray luminosity by disk overlap and integrate y and signed ΔT/T over covered physical area. Both SZ integrals are in kpc². The peak uses the brightest surface-brightness pixel centre. The centroid integrates the clipped pixel moments. Kinetic SZ uses absolute weights only for positions. Supply `r500` to normalize offsets. Missing coverage differs from zero signal. No extrapolation is applied.

## Membership, catalogue matching and periodic clustering

```python
import numpy as np
from pynbodyext.properties import (
    crossmatch_catalogues, external_matches, map_tracer_parents, particle_membership,
    periodic_correlation, neighbour_red_fraction, zoom_contamination,
)

members = particle_membership(
    np.arange(5), family_size=5, fof_offsets=[0], fof_lengths=[4],
    subhalo_offsets=[0, 2], subhalo_lengths=[2, 1], central_subhalos=[0],
)
np.testing.assert_array_equal(members.clean(fof=0), [True, True, False, True, False])
parents = map_tracer_parents(
    [90, 91], [12, 12], {"gas": [10, 11, 12, 13, 14]}, membership={"gas": members},
)
assert [p.category for p in parents] == ["satellite", "satellite"]
zoom = zoom_contamination([1, 2], [9, 1], [False, True], [0, 3])
np.testing.assert_allclose(zoom.low_over_total, [0.1])

pairs = crossmatch_catalogues({"A": [10, 11], "B": [12]}, {"C": [10, 11], "D": [13]})
assert pairs.pairs[0].mutual_best and pairs.unmatched_left == ("B",)
links = external_matches([("A", "C")], left_ids=["A"], right_ids=["C"],
                         source="paired runs", version="v1")
assert links.pairs[0].shared is None
pos = [[0, 0, 0], [9.5, 0, 0], [4, 0, 0]]
corr = periodic_correlation(pos, [0, 1], boxsize=10)
red = neighbour_red_fraction(pos, [True, False, False], [0, 1], boxsize=10)
assert corr.count[0] == 1 and red.fraction[0] == 0.5
```

Family row indices, particle IDs and catalogue rows are distinct. `particle_membership` requires contiguous half-open ranges in one complete family. Use −1 for unavailable rows. The categories are central, satellite, diffuse within FoF, outside FoF and unknown. `clean` excludes satellites and unknowns. `zoom_contamination` takes explicit low-resolution flags and reports both low/high and low/total mass ratios plus the nearest low-resolution particle. `map_tracer_parents` joins integer IDs within a single supplied frame. Count parent mass only once when tracers share a parent.

`crossmatch_catalogues` requires a shared particle ID namespace with exclusive membership on each side. It reports sparse overlaps, coverage in each direction, best matches and ties. Mutual best matches can be tied. Empty intersections retain unmatched objects. For independent ID namespaces, provide `external_matches` with source, version and both full object domains.

Correlation assumes a complete periodic cube and separations through half the box length. Autocorrelation uses unordered pairs. Cross-correlation excludes identical objects only with IDs for both catalogues. Uniform expectations use the total eligible pair weight times the shell volume fraction. Neighbour red fractions use directed pairs and labels on the neighbours. Set `divisions=2` for eight spatial jackknife regions. Each replicate excludes all pairs touching the omitted region.

## Accretion power, absorption lines and column densities

For a two-state feedback calculation, compare `selection_ratio` with `threshold`. `at_transition` marks numerically indistinguishable values, which follow the inclusive high-state rule. Check `high_state` before comparing the power between calibrations. The Bondi selector can differ from `eddington_ratio`, which always uses the measured inflow. See [ADR-101](adr/0101-crossings-and-feedback.md).

```python
import numpy as np
from pynbodyext.properties import (
    absorption_line, black_hole_accretion, column_density_distribution,
    sightline_absorption, voigt_spectrum,
)

bh = black_hole_accretion(
    [1e8], [0.01], radiative_efficiency=0.1, coupling=0.05,
    bondi_rate=[0.001], transition=(0.002, 1e8, 2, 0.1), low_efficiency=0.2,
)
assert not bh["high_state"][0]
line = absorption_line([1998, 1999, 2001, 2004], [0.5, 1, 0.5],
                       rest_wavelength=1000, redshift=1)
np.testing.assert_allclose(line["rest_ew"].in_units("nm"), 0.1)
cddf = column_density_distribution([0, 1e14, 3e14, np.nan], [1e14, 2e14, 4e14], delta_x=0.5)
assert cddf["path"] == 1.5

ray = {"velocity": [0.], "particle_column": [1e14],
       "velocity_edges": [-20, 20], "velocity_column": [1e14]}
binned = sightline_absorption(ray, rest_wavelength=1000, integrated_cross_section=1e-14)
profile = voigt_spectrum(ray, np.linspace(-100, 100, 401),
                         integrated_cross_section=1e-14, sigma=5, instrumental_sigma=2)
np.testing.assert_allclose(np.sum(profile["optical_depth"]) * 0.5, 1)
```

Use `BlackHoleAccretion("BH_Mass", "BH_Mdot", radiative_efficiency=0.1, coupling=0.05)` on a black-hole selection. The array version takes linear masses and actual rest-mass inflows in Msol and Msol/yr. Eddington luminosity assumes Thomson scattering in ionized hydrogen. Bolometric luminosity is ε Ṁ c². High-state feedback is its coupled fraction. Optional `transition=(normalization, pivot_mass, exponent, cap)` sets a capped power-law threshold. A supplied Bondi rate enters the state decision only. At or above the threshold the state is high. Low-state power is `low_efficiency × Ṁ c²`. These instantaneous powers require an event history to assess deposited energy. See [MagneticDiagnostics](environments_and_spectra.md) for magnetic pressure, plasma beta and Alfvén speed.

`absorption_line` takes observed wavelength edges and a rest wavelength in Angstrom, plus normalized transmission or optical depth. Integrate absorption depth over the actual channel widths and divide by 1+z for rest-frame equivalent width. Velocities use the linear optical convention. Δv₉₀ spans the 5th to 95th cumulative percentiles with constant density inside each channel. The default uses absorption depth. Set `weight="optical_depth"` to use optical depth. Saturated channels with zero flux require explicit finite optical depth for this weighting.

`SightlineAbsorption(source=ray_calculator, ...)` takes a velocity-binned `Sightline`. The channel optical depth is the column times the velocity-integrated cross section (cm² km/s) divided by channel width. `voigt_spectrum` samples component profiles from their velocities and columns. Supply Gaussian standard deviation, optional Lorentz half-width at half maximum and instrument standard deviation in km/s. For thermal broadening use σ² = kᵦT/m. The instrument acts on transmission and needs uniform sampling. Resolve narrow features and allow margins around the line. The example uses an illustrative line strength.

For the column density distribution supply one column and absorption path ΔX per representative sightline. Divide counts by ΣΔX and the linear width ΔN. Measured zeros and columns outside the bins retain their paths. Missing measurements contribute no path. A single halo cutout cannot represent the cosmological population.

## Periodic velocity energy spectra

```python
import numpy as np
from pynbodyext.properties import velocity_spectrum

x, y, z = np.indices((9, 7, 8))
velocity = np.zeros((*x.shape, 3))
velocity[..., 0] = 2 * np.sin(2 * np.pi * x / 9)
velocity[..., 1] = 4 * np.cos(4 * np.pi * z / 8)
power = velocity_spectrum(velocity, 2*np.pi, [0, 1.5, 2])
np.testing.assert_allclose(power["longitudinal_energy"], [1, 0], atol=1e-25)
np.testing.assert_allclose(power["transverse_energy"], [0, 4], atol=1e-25)
```

Supply (nx, ny, nz, 3) velocities in km/s on a uniform periodic mesh. The three box lengths in kpc may differ. Angular wavenumbers use 2π/L. Each shell sums volume-weighted specific kinetic energy. Longitudinal and transverse terms measure compressive and solenoidal contributions. At Nyquist coordinates, average the indistinguishable signs. The mean mode is reported separately. Nonzero modes outside the edges contribute to `excluded_energy`. With the default mean subtraction, compare `total_energy` with half the mean squared velocity fluctuation. Deposit particles onto the grid before this analysis.
