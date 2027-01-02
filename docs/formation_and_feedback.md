# From stellar birth times to winds and projected measurements

[中文](formation_and_feedback.zh-CN.md) · [Gas, projections and histories](gas_and_histories.md)

## How much gas flows out per unit stellar mass formed?

The first two examples run together in a Python session. The disk is in
the xy plane, centred and at rest. When analysing a periodic snapshot,
unwrap the target and choose this frame first. Place shared transforms
on the enclosing Pipeline so the original frame is restored afterwards.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import (
    MassLoading, PlanarTransport, StarFormationHistory,
    StarFormationLaw, StarFormationRate,
)

sim = pynbody.new(gas=2, star=2)
sim.properties["time"] = SimArray(1.0, "Gyr")
sim["pos"].units = "kpc"
sim["vel"].units = "kpc Gyr^-1"
sim["mass"].units = "Msol"
gas, stars = sim.gas, sim.star
gas["pos"][:] = [[-1, 0, 1], [1, 0, -1]]
gas["vz"][:] = [3, -4]
gas["mass"][:] = [2e7, 1e7]
gas["metals"] = SimArray([0.01, 0.02], "1")
stars["pos"][:] = [[-1, 0, 0], [1, 0, 0]]
stars["vz"][:] = [2, -2]
stars["mass"][:] = [8e6, 9e6]
stars["birth_mass"] = SimArray([1e7, 1e7], "Msol")
stars["tform"] = SimArray([0.3, 0.95], "Gyr")

grid = Bin1D("x", edges=[-2, 0, 2]) @ Bin1D("y", edges=[-1, 1])
recent = StarFormationRate("100 Myr", mass_field="birth_mass")
wind = PlanarTransport(
    [0.5, 1.5], direction="outflow", metal_fraction_field="metals",
).filter(FamilyFilter("gas"))
budget = Pipeline({"outflow": wind, "sfr": recent})
analysis = Pipeline({
    "history": StarFormationHistory([0, 0.7, 1], mass_field="birth_mass"),
    "law": StarFormationLaw(grid, mass_field="birth_mass"),
    "loading": MassLoading(source=budget),
})
results = analysis(sim)
np.testing.assert_allclose(results["law"]["sfr"].sum(), 0.1)
np.testing.assert_allclose(results["loading"]["mass_loading"], [[1]])
np.testing.assert_allclose(results["loading"]["outflow_metallicity"], [[0.014]])
```

One star formed in the past 100 Myr. Its birth mass gives 0.1 Msol/yr.
The upper and lower slabs carry 0.06 and 0.04 Msol/yr respectively. Their
combined mass loading is 1. The metal outflow rate per unit SFR is
`metal_loading`. The metal mass fraction of the wind is
`outflow_metallicity`. Their denominators differ even though this example
gives the same number.

- `StarFormationRate` and `StarFormationHistory` use the supplied formation
  mass field (default `massform`). Set `mass_field="InitialMass"` for a file
  with that field. Use `"mass"` only for explicit surviving-mass weighting.
  Negative formation times are excluded. If the default `tform` is absent,
  each distinct positive `aform` is converted with the snapshot cosmology
  using the scalar pynbody age calculation. For many distinct epochs this
  takes longer than interpolation. A supplied time column avoids that cost.
- Numeric times are Gyr. The observation time is `now` or the snapshot time.
  The histogram includes its last edge. `t10`, `t50`, and `t90` are the first
  formation times that reach the corresponding fraction of the mass inside
  the time bins. The calculation compares the original masses before
  converting bin totals to solar masses. The order of stars with the same
  formation time does not break a tie. `burstiness` is the duration-weighted standard deviation
  of the binned SFR divided by its duration-weighted mean.
- The default recent windows of 10, 50, 100 and 500 Myr use their full
  durations independently of the histogram. Both endpoints are included.
  `specific=True` on the scalar rate divides by current stellar mass.
  Set `radial_edges` in kpc on the history to split by current cylindrical
  radius. Accreted stars contribute. Present positions cannot establish
  birth radii or membership of the main progenitor at formation.
- `StarFormationLaw` uses the same annuli (`Bin1D("rxy", ...)`) or pixels
  for both families. It returns gas and SFR surface densities and gas
  depletion times. Set `gas_sfr_field` for a separate instantaneous estimate.
- Slabs include their inner edge and exclude their outer edge in |z|.
  Midplane particles are excluded. Outward speed is sign(z) times vz.
  Use a disk filter for a finite radius. Flux arrays are ordered by height
  interval and temperature phase. The `_by_side` arrays add a final axis
  in lower, upper order. Use `direction="outflow"` for mass loading, with
  either planar or radial transport. A zero denominator leaves the ratio
  undefined. Wind travel times are not inferred.
- For a signed net rate, use the combined result. Subtracting two rounded
  side or direction totals can lose a small residual. Separate tracer flows
  are supported. To also report a metal flow, the parent mass must agree
  with total particle mass row by row.
- `MassLoading` normalizes all mass rates in Msol/yr before division and
  keeps its own copy of the outflow arrays. See [ADR-100](adr/0100-formation-and-wind-budgets.md)
  for the affected recipe versions.

## Which parts of a projection contribute?

```python
from pynbodyext.properties import (
    ColumnDensity, CoveringFraction, ProjectedKinematics,
    SpectroscopicTemperature, combine_kinematics,
)

motion = ProjectedKinematics(grid, apertures=["2 kpc"])(stars)
np.testing.assert_allclose(motion["apertures"]["lambda_r"], [1])
pooled = combine_kinematics(motion, bin_num=np.array([[0, 0]]))
np.testing.assert_allclose(pooled["weight"].sum(), motion["weight"].sum())

gas["temp"] = SimArray([1e7, 2e7], "K")
gas["rho"] = SimArray([2e7, 1e7], "Msol kpc^-3")
gas["ne"] = SimArray([1e-3, 2e-3], "cm^-3")
gas["nH"] = SimArray([1e-3, 1e-3], "cm^-3")
gas["band"] = SimArray([1e-23, 2e-23], "erg cm^3 s^-1")
columns = ColumnDensity(grid, "nH")
cover = CoveringFraction("1e17 cm^-2", [0, 3], source=columns)
hot = SpectroscopicTemperature(
    grid, min_temperature="1e7 K", xray_coefficient_field="band",
)
maps = Pipeline({"cover": cover, "hot": hot})(gas)
np.testing.assert_allclose(maps["cover"]["covering_fraction"], [1])
np.testing.assert_allclose(maps["hot"]["spectroscopic_temperature"], [[1e7], [2e7]])
```

**Kinematics.** Maps use (nx, ny) bin order. The line of sight is the
remaining axis. Subtract a systemic velocity explicitly or change the
frame. Use `band="V"` on stars for relative luminosity from `V_mag`,
or specify a linear `weight_field`. The stellar population model is set
by the chosen magnitude field. For multiple views apply separate
`AlignVec` transforms to named outputs in a Pipeline.

Apertures are cumulative, with semi-major radii in kpc, `axis_ratio`
and `pa_deg` measured from the first grid axis towards the second.
Pixel centres determine membership. The projected spin proxy is
Σ FR|V| / Σ FR√(V²+σ²) using circular projected radius R and pixel
weight F. V/σ is √(Σ FV² / Σ Fσ²). The photometric axis follows the larger
eigenvalue of the flux-weighted, centred spatial second moments. Its direction
is defined only when the eigenvalue difference **exceeds** 10⁻¹² times their sum.
Otherwise the photometric angle and misalignment are NaN. The kinematic
axis uses a separate weighted linear velocity gradient. Degenerate angles and
undefined ratios are NaN.

Use [Kinemetry](kinemetry.md) for the receding side, axis ratio and odd
velocity harmonics at each radius. Bind
`ProjectedKinematics(grid).image().kinemetry(radii)` to keep the
projection and radial fit together in a replayable recipe.

`combine_kinematics` accepts a uniform-grid PSF and/or group labels in
image order (ny, nx). It merges weight and velocity moments before
computing dispersion. A PSF uses zero padding and may lose flux at
the boundary. A group label of −1 excludes the pixel.

**Columns.** A particle contributes its number density times m/ρ divided
by the physical pixel area. Alternatively use an element mass fraction
and the mass of an atom, for example `ColumnDensity(grid, element_field="O",
atomic_mass="16 m_p", ion_fraction_field="O6_fraction")`. The ion fraction
is relative to its parent element. Supply all physical fields explicitly.
For computed ions, pass `model.field("nOVI")` as the number field or
`model.field("fOVI")` as the ion fraction with the oxygen mass fraction.
Choose the background in the [upstream model](thermochemistry.md).
Use `temperature_cuts` for columns by phase. Apply depth cuts before measuring.

Coverage counts the physical area at or above the threshold. Pixel centres
assign whole pixels to half-open annuli in kpc. For an observed footprint
use `covering_fraction(result, threshold, edges, mask=observed)` in bin
order. A valid zero column counts in the denominator. Use `pa_deg` and
`half_angle_deg` for a pair of opposite sectors.

**Hot gas.** Compare mass, emission measure, optional band luminosity and
spectroscopic-like temperature weights. The last weight is nₑ² (m/ρ)
(kT in keV)^(−3/4). Select a valid hot range with `min_temperature`
(inclusive) and optionally `max_temperature` (exclusive). This is a proxy
without spectral fitting or detector response. Radiation-weighted velocity
and dispersion use the band luminosity if specified, otherwise the emission
measure. For shells omit the grid and supply `radial_edges` and optional
`temperature_cuts`. A shell uses the z velocity unless `los_axis` is set.

## When does star formation change around a merger?

Use a branch StudyTable named `table`, its matching `tree`, and a mapping
`times` from every recorded snapshot number to increasing cosmic times in
Gyr. Here `M` is a scalar mass and `sSFR` is the specific rate, for example
from `StarFormationRate(specific=True, mass_field="InitialMass")`.

```python
from pynbodyext.properties import event_windows, merger_changes, quenching_events, stack_events

mergers = merger_changes(table, tree, "M")
changes = quenching_events(
    table, "sSFR", "1e-11 yr^-1", times_gyr=times,
    min_duration_gyr=0.2, max_gap_gyr=0.4,
)
windows = event_windows(
    table, mergers, fields=["M", "sSFR"], times_gyr=times,
    offsets_gyr=[-0.3, 0.0, 0.3], tolerance_gyr=0.1,
)
if windows:
    stack = stack_events(windows, percentiles=[16, 50, 84], weight_by="galaxy")
    print(stack.values["M"], stack.galaxy_counts["M"])
```

Use `changes` in place of `mergers` to align on sustained activity changes,
or supply `spin_flips` results to select confirmed flips. A transition is
anchored at the first changed output after confirmation by the requested
duration. Missing data and excessive gaps reset this test.

The default nearest match favours the earlier time on ties. Use
`prefer="earlier"` or `"later"` for one-sided sampling. There is no
interpolation or extrapolation. Inspect `actual_offsets_gyr`, `reasons`
and `refs` on each window. Repeated hits use the closest offset only.
Concatenate windows from distinct branches for a sample. At each offset
a branch output contributes once. With `weight_by="galaxy"` each branch
contributes its median. `counts` and `galaxy_counts` retain coverage.

At the specific SFR threshold a galaxy is active, including equality after
unit conversion. A repeated output must agree in input, calculation, pinned
version, validity and physical value. To choose between versions of a single
calculation, take the desired receipt `ref` from `window.refs[field][i]` and
pass `versions={(ref.database_id, ref.cache_key): ref.version_id}` to
`stack_events`. An unavailable version raises an error. For manual windows,
consistent unpinned duplicates count once. A candidate excluded by time
matching never contributes.
