# From hot gas to a galaxy's history

[中文](gas_and_histories.zh-CN.md) · [Flows and angular momentum](galaxy_diagnostics.md)

## Compare shell budgets and projected signals

The following two-particle example uses a constant band coefficient to check
that the summed luminosity equals the volume emission measure times that
coefficient. In a simulation the band coefficient can vary from particle to
particle. Use a suitable plasma model to supply it.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.properties import CGMProfile, GasProjection, RadialTransport, gas_projection_image

gas = pynbody.new(gas=2)
gas["pos"].units, gas["vel"].units, gas["mass"].units = "kpc", "km s^-1", "Msol"
gas["pos"][:] = [[2, 0, 0], [-6, 0, 1]]
gas["vel"][:] = [[10, 0, -20], [30, 0, 50]]
gas["mass"][:] = [2e5, 1e5]
gas["rho"] = SimArray([1e5, 4e4], "Msol kpc^-3")
gas["temp"] = SimArray([2e4, 3e6], "K")
gas["ne"] = SimArray([1e-3, 4e-4], "cm^-3")
gas["nH"] = SimArray([8e-4, 3e-4], "cm^-3")
gas["tcool"] = SimArray([20, 1200], "Myr")
gas["band"] = SimArray([1e-23, 1e-23], "erg cm^3 s^-1")

shells = dict(radial_edges=[0, 5, 10], temperature_cuts=[1e5])
grid = Bin1D("x", edges=[-10, 0, 10]) @ Bin1D("y", edges=[-10, 10])
measure = Pipeline({
    "gas": CGMProfile(**shells, cooling_time_field="tcool"),
    "flow": RadialTransport(**shells),
    "sky": GasProjection(grid, xray_coefficient_field="band"),
})
data = measure.run(gas).value
profile, sky = data["gas"], data["sky"]
image = gas_projection_image(sky, "compton_y")
assert image.shape == (1, 2)
np.testing.assert_array_equal(profile["count"], [[1, 0], [0, 1]])
np.testing.assert_allclose(profile["cooling_time"][1, 1], 1.2)
np.testing.assert_allclose(
    np.asarray(sky["xray_luminosity"]).sum(),
    np.asarray(profile["emission_measure"]).sum() * 1e-23,
)
```

For a snapshot containing multiple families, use `measure.run(sim.gas)` or
filter the pipeline with `FamilyFilter("gas")`. First center the system,
unwrap periodic boundaries and choose a velocity frame. The projection
integrates through the entire selected depth. Apply an aperture or depth
cut separately if needed.

Pynbody converts field units using the snapshot's scale factor and Hubble
parameter when present. Supply stored, loadable or already materialized
fields. An electron abundance per hydrogen nucleus needs to be converted
to an electron **number density** before use. Set `electron_field`,
`hydrogen_field` and `temperature_field` to choose the fields.

### Reading the profile

- Arrays are indexed by shell and temperature phase. Radii use the current
  position units unless explicitly specified, for example `"5 kpc"`.
  Shells include the inner edge and exclude the outer one. A particle on a
  temperature cut enters the hotter phase. The origin contributes to the
  gas budget. Its radial velocity is undefined, so it contributes no flux.
- For particle volume $V=m/\rho$, `emission_measure` is
  $\sum n_e n_{\rm H}V$ in cm⁻³. Phase fractions use either gas mass or
  summed gas volume within a shell. The latter does not use geometric
  shell volume. Empty totals are zero. Undefined means and fractions are NaN.
- Temperature and the particle entropy proxy $k_B T n_e^{-2/3}$ are
  mass-weighted. Entropy is in keV cm² and undefined if any contributing
  mass has zero electron density.
- Supply either cooling times or `cooling_rate_field` for the signed
  specific energy loss rate. For rates, the mass-weighted mean of
  $u/\dot{u}_{\rm loss}$ in Gyr includes only positive losses. Check
  `cooling_mass_fraction` for its mass coverage. The default specific
  thermal energy field is `u`. Omitting both inputs omits cooling outputs.

### Reading the map

Each particle deposits its full volume in the pixel containing its centre.
The grid follows `Bin1D` edge rules. Explicit edges use current position
units. For bounds in other length units use `vmin` and `vmax`. The map
order is `(nx, ny)`. The image adapter returns `(ny, nx)` with physical
edges in kpc. Empty pixels have zero signal.

| Quantity | Convention for physical pixel area $A$ |
| --- | --- |
| `optical_depth` | Sum $d\tau=\sigma_T n_e V/A$ |
| `compton_y` | Sum $d\tau\,k_B T_e/(m_e c^2)$ |
| `ksz_delta_t_over_t` | Sum $-d\tau\,v_{\rm los}/c$. Positive velocity along the unused axis is receding even when the two display axes are swapped. |
| `xray_luminosity` | Sum $n_e n_{\rm H}\Lambda V$ in erg/s. Alternatively set `emissivity_field` for the band power per volume in erg/s/cm³. |
| `xray_surface_brightness` | Intrinsic $L/(4\pi A)$ in erg/s/cm²/sr. |

The default computes SZ only. Set `sz=False` and supply an X-ray field
for X-rays alone. The example assumes optically thin, isotropic emission
and nonrelativistic SZ. There is no spatial smoothing, absorption,
cosmological dimming or detector response.

## Bracket ejection and return

```python
import numpy as np
import pynbody
from pynbodyext.properties import ParticleSample, particle_trajectories

sample = ParticleSample([7])

def frame(radius):
    gas = pynbody.new(gas=1)
    gas["iord"] = np.array([7])
    gas["pos"].units, gas["vel"].units = "kpc", "km s^-1"
    gas["pos"][0] = [radius, 0, 0]
    return sample(gas)

tracks = particle_trajectories({4: frame(8), 5: frame(12), 6: frame(14), 7: frame(9)})
cycle, = tracks.recycling_events(10, times_gyr={4: 1, 5: 2, 6: 4, 7: 5})
assert cycle.ejection == (4, 5) and cycle.return_interval == (6, 7)
assert cycle.duration_bounds_gyr == (2, 4)
```

The particle crosses outward between snapshots 4 and 5 and returns
between 6 and 7. Assuming one crossing in each transition interval,
it spends between 2 and 4 Gyr outside. A radius can also be supplied
per snapshot. Equality counts as outside. A moving boundary can cause a
crossing even for a stationary tracer.

Use stable, unique particle or tracer IDs in one simulation with a
consistent centre and rest frame. Matching cell IDs alone does not
establish the ancestry of gas exchanged between cells. Select a wide
enough region to see particles outside the boundary. A missing particle
or frame breaks the track. By default snapshot numbers must be consecutive.
An unresolved cycle has a `reason`, for example `particle_missing`,
`snapshot_gap` or `not_returned`.

Use `ParticleSample(ids, fields={"temp": "K"})` for additional scalars.
A branch table with a sample column can be read offline with
`particle_trajectories(table, "sample")`. Tracks are in increasing snapshot
order, then requested ID order, including repeats. Use `present` to mask
missing particles and `reasons` and `refs` to inspect individual frames.

For a changing parent key, use `ParticleSample(ids, key_fields=("ParentID",))`. Join `tracks.keys["ParentID"]` to the host catalogue at each snapshot only where `tracks.present` is true. Zero is also a valid ID. Keep the same particle or tracer ID across the timeline.

Use `tracks.aperture_membership(radius_kpc)` to inspect the aperture history and the `inside` and `boundary` masks. The same outside-on-equality rule applies to `first_infall` and recycling. Unresolved samples count as outside. Moving apertures can produce a geometric cycle without any material returning. Record the centre, periodic treatment, aperture evolution and actual times when interpreting a cycle. See [ADR-101](adr/0101-crossings-and-feedback.md).

## Compare scalar measurements around mergers

Given a registered `StoredTree` called `tree` with a root and catalogues,
run the following in the open database. The comparisons can also run on
a reloaded `StudyTable` and the matching in-memory tree after closing it.

```python
from pynbodyext.properties import ParamSum, merger_changes, threshold_crossings

table = tree.study(calculations={"M": ParamSum("mass")}).run()
growth = threshold_crossings(table, "M", "1e10 Msol", direction="rising")
events = merger_changes(table, tree, "M", before=1, after=0, units="Msol")
for event in events:
    print(event.anchor, event.progenitors, event.delta, event.reason)
```

Threshold equality belongs to the high side. Missing and nonfinite
measurements interrupt threshold comparisons. A merger requires multiple
direct progenitors. Its anchor is their common descendant. Offsets count
main-branch links, so the default compares the first progenitor to that
descendant. Set `after=1` for one more link towards the present.
Use `max_snapshot_gap` to limit snapshot spacing for either comparison.

Missing data anywhere in a merger window retain the event with a reason
and no delta. Otherwise `delta` is later minus earlier and
`fractional_change` divides by the earlier value unless it is zero.
The two result receipts are `before_ref` and `after_ref`.
Optional `masses` maps (snapshot, SubfindID) to masses in Msol or
convertible quantities. Each companion gets a smaller-to-larger direct
mass ratio with the first progenitor only when both masses are available
at the same snapshot. No peak mass is inferred. A stored tree carries
its database, project, name and revision. With a bare `SubLinkTree` only
the branch coordinates can be checked, so verify its origin separately.
