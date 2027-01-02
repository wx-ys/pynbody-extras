# Comparing galaxy populations

[中文](galaxy_populations.zh-CN.md) · [Measurements](../pynbodyext/properties/README.md)

Particle measurements run on the current view and compose with `Pipeline`, filters and transforms. Population functions accept aligned arrays, detached `StudyTable` results or particle trajectories. Measure each unique object once, then use the returned pairs to account for reused controls. The numbers below are illustrative.

## Sampling, environment and rates

Draw two objects from each three-object mass stratum. Each inclusion probability is 2/3 and each inverse weight is 1.5. With two 1 dex bins and an assumed effective comoving volume of 1,000 Mpc³, each density is 0.003 Mpc⁻³ per dex.

```python
import numpy as np
from pynbodyext.properties import (
    conditional_percentiles, mass_function, match_controls, neighbour_environment,
    star_forming_sequence, stratified_sample,
)

mass = np.array([1, 1.1, 1.2, 10, 12, 15]) * 1e9
sfr = np.array([0.0, 1.1, 1.2, 0.1, 12, 15])
log_m = np.log10(mass)
edges = [9, 10, 11]
sample = stratified_sample(log_m, edges, per_bin=2, seed=17)
mf = mass_function(mass[sample.indices], edges, weights=sample.weights, volume_mpc3=1000)
np.testing.assert_allclose(mf.density, [0.003, 0.003])

pairs = match_controls(
    {"logM": log_m, "central": [1, 1, 0, 1, 1, 0], "sfr": sfr},
    targets=[0, 3], controls=[1, 2, 4, 5],
    scales={"logM": 0.1}, calipers={"logM": 0.15}, exact=("central",),
    limits={"sfr": (1, None)}, reuse=False,
)
assert [p.control for p in pairs] == [1, 4]

pos = np.zeros((6, 3))
pos[:, 0] = [0.1, 9.9, 2, 3, 4, 5]
env = neighbour_environment(pos, mass, boxsize=10, radius=0.3, targets=[0, 3])
assert env.nearest_more_massive[0] == 1
np.testing.assert_array_equal(env.count, [1, 0])
summary = conditional_percentiles(log_m, sfr, edges)
seq = star_forming_sequence(mass, sfr, edges, reference=sfr >= 1, min_count=2)
np.testing.assert_allclose(summary.values[1], [1.1, 12])
np.testing.assert_allclose(seq.quenched_fraction, [1/3, 1/3])
```

- **Selection.** Supply linear masses (bare numbers in Msol) and log₁₀(M/Msol) edges. Bins include their left edges and the final right edge. Density uses the actual widths and weights. `counts` holds raw counts. Missing, zero and out-of-range masses are reported separately. Use a volume-complete parent population or known sampling probabilities and supply the effective comoving volume.
- **Controls.** Select `targets` and `controls` by row index or boolean mask in one catalogue. Use `exact` for categories, `limits` for candidate ranges and `calipers` for absolute differences. Limits are inclusive. The distance is the Euclidean norm of the control-minus-target offsets divided by their scales. Original row order breaks ties. Use `method="random"` for uniform draws among eligible objects. With `reuse=False` earlier targets have priority. Successful weights sum to one per target. Unfilled slots have zero weight and a reason. Avoid matching on the outcome of interest. The SFR cut above illustrates a candidate selection.
- **Periodic environment.** Supply one snapshot, a cubic box and consistent length units. Select the reference set via `neighbours` and pass `ids=table.objects` to retain original identities. Self exclusion preserves distinct objects at the same coordinates. Default distances are 3D D₃, D₅ and D₁₀. With `sightline_axis=2, half_depth=1.0` the periodic depth cut precedes transverse distance measurements. The nearest more massive neighbour may lie outside the aperture. A companion-to-target mass ratio at or above `isolation_ratio` inside the aperture breaks isolation. Empty apertures give a NaN ratio and an isolated flag. Check `available` when ranks are missing and ensure the catalogue covers the search region.
- **Sequence offsets.** Keep the aperture and SFR time window fixed. Each mass bin uses the median log₁₀(sSFR / yr⁻¹) of positive-SFR reference objects. Subtract this from each object's log specific rate to get `offset_dex`. Omitting the mask uses all positive SFRs. Offsets strictly below −1 dex count as quenched by default. A genuine zero SFR in a calibrated bin gives negative infinity. Missing measurements, zero mass and insufficient reference counts give NaN and do not contribute to the fraction.

## Shape, rotation and chemical profiles

Shift the centre to the origin and subtract the systemic velocity. The example has stellar axis ratios of 2/3 and 1/3. The gas [O/H] falls by 0.1 dex per kpc with an illustrative solar O/H number ratio of 4.90×10⁻⁴.

```python
import numpy as np
import pynbody
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.properties import (
    AbundanceProfile, EllipsoidProfile, KappaCo, RadialTransport, stack_profiles,
)

sim = pynbody.new(star=6, gas=3)
sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
sim["mass"][:] = 1
xyz = np.diag([3.0, 2.0, 1.0])
sim.star["pos"][:] = np.vstack([xyz, -xyz])
sim.star["vel"][:] = np.cross([0, 0, 1], np.asarray(sim.star["pos"]))
stars = Pipeline({
    "shape": EllipsoidProfile(Bin1D("r", edges=[0, 4]), min_particles=6),
    "kappa": KappaCo(reference=(0, 0, 1)),
})(sim.star)
np.testing.assert_allclose(stars["shape"]["c_over_a"], [1/3])
np.testing.assert_allclose(stars["kappa"], 1)

gas = sim.gas
gas["x"][:] = [0.5, 1.5, 2.5]
gas["vx"][:] = [10, 0, -10]
gas["H"] = np.full(3, 0.75)
gas["O"] = 0.75 * (15.999 / 1.008) * 4.90e-4 * 10.0**np.array([0, -0.1, -0.2])
bounds = [0, 1, 2, 3]
bins = Bin1D("r", edges=bounds, include_rightmost=False)
gas_result = Pipeline({
    "oxygen": AbundanceProfile("O", "H", bins=bins, solar_ratio=4.90e-4),
    "flux": RadialTransport(bounds, metal_fraction_field="O"),
})(gas)
profile = gas_result["oxygen"]
np.testing.assert_allclose(profile["gradient_dex_per_kpc"], -0.1)
stack = stack_profiles([profile, None], "relative_abundance", scales_kpc=[3, 3])
np.testing.assert_allclose(stack.values[1], [0, -0.1, -0.2], atol=1e-14)
np.testing.assert_array_equal(stack.counts, [1, 1, 1])
```

`EllipsoidProfile` starts from a sphere, reselects positive-mass particles and fits the mass-weighted coordinates by singular value decomposition. Use `shell="major"` to fix the long semiaxis or `shell="volume"` to fix the equivalent spherical radius. Independently fitted shells can overlap. Both the ratios and the shape matrix must stabilize. Inspect `count`, `iterations` and `converged`. Unresolved or unconverged shells return NaN ratios. Degenerate directions give NaN axis columns.

`KappaCo` divides Σ m vφ² over prograde particles by Σ m |v|² over all particles. On-axis particles contribute only to the denominator. Zero kinetic energy gives NaN. Supply a nonzero axis or use `AngMomVec()` for the reference.

`AbundanceProfile` takes elemental mass fractions. The number ratio is Σ(w X) / Σ(w Y) × Aᵧ/Aₓ. Mass is the default weight. Other nonnegative fields can be supplied through `weight_field`. Element totals always use particle masses. A zero denominator gives NaN. A zero numerator with positive denominator gives zero. Only positive ratios have logarithms. `log_abundance` is 12 + log₁₀(X/Y). Supply the solar **number** ratio to obtain [X/Y] as `relative_abundance`. Choose `"Mg", "Fe"` or `"Fe", "H"` with the corresponding solar ratios for [Mg/Fe] or [Fe/H]. Supply `atomic_masses=(A_X, A_Y)` for custom fields.

Omit `bins` for an integrated measurement. The slope is an unweighted linear fit to finite bin centres within `fit_range_kpc` and needs two distinct radii. With `source_fields=("O_II", "O_Ia")`, each field is the mass of oxygen from that source divided by total particle mass. `source_mass` and `source_fraction` report each channel's mass and share of all oxygen. Partial coverage is allowed. The total is checked per particle. Read the outward-positive oxygen flux from `RadialTransport` under `metal_mass_flux`.

Both atomic masses must be present. For `ChemicalEvolution` use disjoint elemental fractions of one parent mass. Each particle must satisfy Fe + O ≤ Z and H + Z ≤ 1 when total metallicity Z is provided. Without Z, check H + Fe + O ≤ 1. Unmeasured elements may fill the remainder. The mass-weighted mean of particle logarithms can differ from the logarithm of the integrated number ratio even with the same solar reference. See [ADR-101](adr/0101-crossings-and-feedback.md).

## Stacking profiles by mass

Each profile supplies its own cosmological context. `stack_profiles` removes
the factors of `a` and `h` from the first available field unit and converts
every field to that physical unit before pooling. For example, 2 a kpc at
a = 0.5 and 1 a kpc at a = 1 give a median of 1 kpc. If the snapshot is
about to be released, convert the fields while its context is available.

Use `stack_profiles(table, "mass.sum", label="profile", mass="M", log_edges=[9, 10, 11])` on a reloaded Study. The dimensions are percentile, mass bin, radial bin and any remaining components. `mass_counts` includes eligible objects with missing profiles. `counts` includes only valid entries at each position. `refs` retains row order. Objects have equal weight. For an iterable of measurements supply linear masses in place of the mass label and `None` for missing profiles.

Pass each R₂₀₀ via `scales_kpc`. The resulting edges must match or `coarsen_to` must specify common boundaries on every grid. Coarsening sums additive quantities by default. For linear weighted means supply the original bin weight totals via `weight_field`. For example, reconstruct Σ(MT)/ΣM within each object before taking percentiles across objects. Recompute ratios and log abundances from merged element totals. The function rejects boundaries that split an input bin. Keep frames, selections and field definitions consistent.

## Main-branch assembly and first infall

This function takes a detached table with a main-branch timeline. The table contains mass `M`, a simultaneous measurement `pos` and a `sample` from `ParticleSample(ids, fields={"thermal": "K"})`. Supply cosmic times in Gyr and radii in physical kpc by snapshot. Use a consistent halo centre convention and stable particle or tracer IDs.

```python
from pynbodyext.properties import assembly_history, first_infall, particle_trajectories

def analyse_branch(table, times_gyr, r200_kpc):
    growth = assembly_history(table, "M", times_gyr=times_gyr, at_peak=("pos",))
    tracks = particle_trajectories(table, "sample")
    entries = first_infall(
        tracks, r200_kpc, times_gyr=times_gyr, inner_fraction=0.15,
        temperature_field="thermal",
    )
    return growth, entries
```

`growth.peak` identifies the snapshot and subhalo at the earliest observed maximum. `growth.at_peak["pos"]` retains the original cell and receipt. `growth.assembly.bounds_gyr` brackets first attainment of 50% of the peak. This measurement includes accreted mass. Stellar birth times answer a separate question. Inspect `coverage_reason` for interruptions that may affect the peak.

First entry requires a distance strictly smaller than the current radius. Growth of the boundary alone can produce an entry. An initially inside particle yields an upper bound. No detection on a complete track gives a lower bound. Missing particles and snapshot gaps above one by default limit first-entry inferences. A delay interval requires two resolved entries and assumes no unobserved crossings and returns between outputs. `tmax_k` and `tmax_snapshot` report the highest sampled temperature and its snapshot strictly before the first inside measurement at the outer boundary. Supply `sfr_field` to exclude star-forming gas.
