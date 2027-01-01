# Gas transport, angular momentum and self-binding

[中文](galaxy_diagnostics.zh-CN.md) · [Property calculators](../pynbodyext/properties/README.md)

## Compare gas, stars and dark matter

Start with a galaxy selection `sim`. Unwrap any periodic boundary, choose a center
and subtract the systemic velocity. The example uses a gas temperature field
`temp` and a metal **mass fraction** `Z` between zero and one. Use the actual
field names in your simulation. The stellar angular momentum must be nonzero.
The energy measurement requires the compiled gravity extension.

```python
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import AngMomVec, RadialTransport, SelfBinding, SpinProfile

gas = FamilyFilter("gas")
stars = AngMomVec().filter(FamilyFilter("star"))
shells = Bin1D("r", vmin="0 kpc", vmax="30 kpc", nbins=3, include_rightmost=False)
transport = RadialTransport(
    ["0 kpc", "10 kpc", "20 kpc", "30 kpc"],
    temperature_cuts=["1e5 K"],
    metal_fraction_field="Z",
).filter(gas)
measure = Pipeline({
    "transport": transport,
    "gas_spin": SpinProfile(stars, component=gas, bins=shells),
    "halo_spin": SpinProfile(stars, component=FamilyFilter("dm")),
    "energy": SelfBinding(softening="100 pc"),
})
values = measure(sim)
hot_net = values["transport"]["mass_flux"][:, 1]
angles = values["gas_spin"]["angle_deg"]
retrograde = values["gas_spin"]["retrograde_fraction"]
bound = values["energy"]["is_bound"]
```

The Pipeline uses one origin and one rest frame for all three families. Its
spin reference includes all selected stars. Use the same aperture for the
reference and target when that is the intended comparison. Apply any additional
frame change to the whole Pipeline. The [joint test](../tests/test_galaxy_diagnostics.py)
also checks frame restoration and stored recipe replay.

### Read a shell budget

Every flux array has one row per spherical shell and one column per phase.
Here column 0 covers temperatures below 100,000 K and column 1 includes
100,000 K and above. Supply more cuts to subdivide the gas, or omit them
to get a single column without reading temperature. Empty cells have zero flux.
The physical edges and cuts accompany the rates in kpc and K.

For each particle in a shell of width Δr the contribution is q vᵣ / Δr.

| Output | q | Unit |
| --- | --- | --- |
| `mass_flux` | m | Msol/yr |
| `metal_mass_flux` | mZ or a stored metal mass | Msol/yr |
| `kinetic_energy_flux` | ½m‖v‖² in the chosen frame | erg/s |

Use `direction="inflow"` for negative flow, `"outflow"` for positive flow or
`"net"` for their sum. The inclusive `vmin` cut applies to |vᵣ|. Shells include
their lower edge and exclude their upper edge. The origin has no defined radial
direction. These rates estimate instantaneous crossings.

Specify either `metal_fraction_field` or `metal_mass_field`. Omit both to skip
metal transport. For each gas particle, metal mass must lie between zero
and its total mass, including particles outside the flow bins. Convert
abundances relative to solar to a mass fraction first.
Temperature, metal and thermal fields must already be present or readable from
the snapshot. If they require a model, compute them explicitly before measuring.

### Interpret the spin

`SpinProfile` measures L = Σm(r × v) and j = L / Σm. Its `component` filter
selects the measured particles while the reference and shell definitions see
the common input. Omitting `bins` yields one integrated result. Use `rxy` for
cylindrical annuli. Explicit numerical bin edges use the current radial field
units. Use unit-bearing `vmin` and `vmax` for a different length scale.

The retrograde fraction is the fraction of selected mass with
(r × v) · Lref < 0. A radial orbit contributes to the denominator. A vanishing
total L leaves the angle undefined, even when the retrograde fraction is known.
Zero-mass shells also have undefined j and fraction. These values are NaN.
Use the returned masses, counts and spin magnitudes to screen poorly resolved
directions. For two measured vectors use `spin_angle_deg(first, second)`.

### Check the energy sign

`SelfBinding` measures the entire input selection, independently of the radial
bins. It computes W = ½ΣmΦself with self-interactions excluded, K in the
center-of-mass frame and, when requested with `thermal_field="u"`, the gas
internal energy U = Σm u. The four fields `potential`, `kinetic`, `thermal`
and `total` are scalar SimArrays in Msol km²/s². The default omits U.

Both `SelfBinding` and `IterativeUnbinding` accept isolated `method="fmm"`
as well as `"tree"` and `"direct"`. Choose `leaf_capacity` and
`multipole_order` for the hierarchical solvers. Converge marginal energy
signs and the final retained membership against direct gravity. A periodic
zero-mean potential has a different reference and cannot define isolated
escape. See [particle gravity](../pynbodyext/gravity/README.md).

`is_bound` means W + K + U < 0 for the isolated ensemble. It does not test
each particle or establish virial equilibrium. The default tree estimate uses
`theta=0.5`. Check marginal cases with `method="direct"` on tractable selections.
Choose the softening length and kernel (`"plummer"` or `"spline"`) for the
simulation. The example length is illustrative. Zero softening uses Newtonian
gravity and requires distinct positions for positive masses.

For one [15,682-particle check](https://github.com/wx-ys/pynbody-extras/blob/b06fdefa70d54fbc06ac57bb515a834eb210f6c8/docs/work/FEAT-0034/handoff.md) with 100 pc
Plummer softening, the potential energy differed from direct summation by
0.20% at `theta=0.5` and 0.0037% at `theta=0.1`. The energy sign agreed in
this example. These values depend on particle distribution and softening.

## Identify reorientation between snapshots

For a registered main branch `tree`, keep axes fixed across outputs. Aligning
each snapshot to its own disk erases the rotation signal. The example uses a
center-of-mass frame and measures the stellar spin at every available node.

```python
from pynbodyext.properties import spin_flips
from pynbodyext.transforms import ShiftPosTo, ShiftVelTo

frame = ShiftPosTo("com").then(ShiftVelTo("com"))
disk = AngMomVec().filter(FamilyFilter("star")).transform(frame)
table = tree.study(calculations={"J": disk}).run(errors="collect")
changes = spin_flips(table, "J", threshold_deg=90, max_snapshot_gap=2)
for change in changes:
    if change.flipped:
        print(change.earlier, change.later, change.angle_deg)
```

`spin_flips` also accepts an unbinned `SpinProfile` column and works after a
StudyTable export and reload. Results run from earlier to later snapshots.
A flip requires an angle **strictly greater** than the threshold. A gap limit
counts snapshot numbers, independent of the physical time between outputs.
Omit the limit to compare all adjacent recorded nodes. Missing, failed or
filtered nodes and zero or invalid directions yield `flipped=None` with a
reason. No interval bridges such a node. Use the two coordinates with
`table.timeline.cell(key, "J")` to inspect the original measurements.
