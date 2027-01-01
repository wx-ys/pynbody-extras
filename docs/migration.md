# Measure stellar radial migration

[简体中文](migration.zh-CN.md) · [Actions and guiding centres](actions.md) · [Stellar measurements](stellar_decomposition.md) · [Controlled experiment](../examples/actions_and_migration.py)

## Start with a known perturbation

From the checkout run `uv run --no-sync python examples/actions_and_migration.py`. The experiment integrates 32 stars for 250 Myr. At the second observation four gain 12 km/s in positive azimuth, the reference mass increases by 15%, one star leaves the selection and one forms. Both the origin and the rest velocity move. The script reloads the measurements and checks that the other matched stars conserve their actions and guiding radii in the **original** field.

```python
import numpy as np
from examples.actions_and_migration import measure

h = measure()
step = h.compare(10, 11)
control = step.shared_ids >= 4
print(step.missing_ids, step.birth_ids, step.entered_ids)
print(step.delta("guiding_radius")[control])
print(step.delta("guiding_radius", "potential_effect")[control])
print(step.matrix().probability("mass_before"))
assert step.budget().matched.count == 31
```

Use `delta("radius")` for actual displacements, `delta("guiding_radius")` for shifts of the circular reference, `delta("lz")` for signed specific angular momentum and `delta("jr")`, `delta("jz")` for radial and vertical oscillations. Even a star with constant actions can change radius. At corotation a star can exchange angular momentum with little increase in random motion ([Sellwood & Binney 2002](https://arxiv.org/abs/astro-ph/0203510)). Compare [Halle et al. (2015)](https://arxiv.org/abs/1501.00664) for blurring and churning. The sign of $L_z$ matters. A reversal can leave the guiding radius unchanged.

Equal signs at the two endpoints can hide a temporary reversal between snapshots. When a controlled orbit is available, repeat the integration with smaller steps and save more often. In a rigidly rotating field with constant pattern speed $\Omega_p$, check both the Jacobi integral $E-\Omega_p L_z$ and the [torque integral](torque.md) $\Delta L_z=\int (x a_y-y a_x)\,dt$ in one inertial frame with consistent units. Inspect the largest deviations near pericentre as well as the population RMS. A single unresolved passage can change the action validity mask at later times. Agreement in this experiment cannot establish the torque history in a simulation with an evolving centre, pole and potential.

### Can the direction change with the reference?

On one strictly increasing circular branch in a fixed plane and field, a star moves to larger $R_g$ exactly when $|L_z|$ increases. The implication holds for each star. A nonlinear inverse can still change the relative sizes of inward and outward shifts and hence the population mean. If the reference speed changes, even a single star can move in opposite directions in the two comparisons.

```python
from pynbodyext.properties import guiding_centre

def radius_at(v_phi, v_c):
    curve = {"radius": [2., 5., 9.], "v_circ": [v_c] * 3}
    g = guiding_centre(curve, [5., 0., 0.], [0., v_phi, 0.])
    assert g.valid[0] and not g.circularity_valid[0]
    return float(g.guiding_radius[0])

r0 = radius_at(200., 200.)
fixed_change = radius_at(204., 200.) - r0
epoch_change = radius_at(204., 210.) - r0
assert fixed_change > 0 > epoch_change
assert radius_at(-200., 200.) == r0
```

With the original flat curve the star gains 0.100 kpc in guiding radius. With the new curve it loses about 0.143 kpc. For small changes on a smooth stable branch, differentiating $J_c(R_g)=|L_z|$ gives

$$
\frac{\delta R_g}{R_g}\simeq
\frac{\delta |L_z|/|L_z|-\delta v_c(R_g)/v_c(R_g)}{s},\qquad
s=\left.\frac{d\ln J_c}{d\ln R}\right|_{R_g}
=\frac{\kappa^2}{2\Omega^2}.
$$

The speed perturbation is evaluated at the **original** guiding radius. A shallow slope amplifies both measurement and field errors. Check the [branch and grid resolution](actions.md) first. Near a turn, across a gap or when the spin is unresolved, compare valid solutions directly and report lost support. The linear estimate can fail.

## Supply measured epochs

Use `pynbodyext.properties` as `p`. The following function accepts a mapping from snapshot number to a `StellarKinematics` result or a measured decomposition. It also accepts a branch `StudyTable` with a column name as `label`. The history records the original receipts in `h.refs`. Load the pinned results before disconnecting from their store.

```python
from pynbodyext import properties as p

def history(source, times, anchor, *, scales=None, rotations=None, label=None):
    return p.radial_migration(
        source, label, times_gyr=times, scale_factors=scales,
        reference=anchor, orientations=rotations, symmetrize=True,
        edges=[0, 2, 4, 6, 8, 10, 12, 16, 20],
    )
```

* Use the same ID namespace. Supply increasing snapshot numbers and cosmic times in Gyr. Give scale factors as well when dates are stored as expansion factors. Retain integer IDs through storage and selection. Filter wind or unformed entries by the recorded birth field at measurement. A returning ID cannot acquire a different birth date.
* Alternatively pass `ParticleTrajectories` with physical positions, velocities, field `mass` and optional `formation` (Gyr) or `aform`. Provide `track_frames[s]` with `potential`, `axis`, `center`, `bulk_velocity` and optional physical `box_size`. New `ParticleSample` measurements retain float32 conversion scales through stacking. For an older promoted field without that metadata, include `formation_single_unit` in that frame. Give the original time unit (e.g. `Myr`) or `"1"` for scale factors. Values must round-trip at that precision. For native doubles leave it unset. This sample only follows requested targets. A list chosen at the final time cannot measure the full earlier loss budget.
* Give every model in its own centred chart. Positions and velocities are physical, using kpc and km/s. `orientations[s]` is a proper rotation taking **column** vectors from that input chart into common inertial axes. The default is identity. A change of coordinates cannot remove streaming velocities in an already rotating frame. First recover inertial velocities. Keep the directed spin, aperture, bulk velocity and centre prescription consistent. Inspect pole coherence and repeat with alternate centres and apertures.
* `reference` selects one measured epoch, by default the first. A centred `PotentialModel` in the common chart with optional `reference_axis` also works. Use the same `radii` in kpc for circular curves. Distinguish this resolution from the output `edges`. Pass `symmetrize=True` to explicitly project a non-axisymmetric model. A projected model omits azimuthal forces. A discrepancy with motions in a bar can be physical.
* Use `None` for absent snapshots, or `max_snapshot_gap` for cadence breaks in snapshot number. `h.intervals` includes only adjacent comparisons and keeps gaps as `None`. `h.compare(start, stop)` matches the endpoints even if some stars were absent in between. Restrict to `step.shared_ids[step.continuous]` for uninterrupted detections. Bridging a timeline break requires `allow_gaps=True` and leaves no continuous detections. Missing stars have no inferred trajectory or destination.

## Keep the field and the pole separate

Each observation follows its adopted centre and rest velocity. The three views of each measured `h.epochs[k]` change one convention at a time.

| View | Directed pole | Potential |
| --- | --- | --- |
| `fixed` | Reference | Reference |
| `tilted` | Local | Reference reoriented to the local pole |
| `epoch` | Local | Local |

The default `step.delta(name)` uses `fixed`. The change is late minus early. On shared support the following identity holds for every measured quantity.

$$
\Delta q_{\rm epoch}=\Delta q_{\rm fixed}
 +\underbrace{(\Delta q_{\rm tilted}-\Delta q_{\rm fixed})}_{\rm axis\ effect}
 +\underbrace{(\Delta q_{\rm epoch}-\Delta q_{\rm tilted})}_{\rm potential\ effect}.
$$

The order matters. With an unknown pole, a flip or an endpoint tilt above `max_axis_tilt` (default 30 degrees), only the fixed comparison survives. Inspect intermediate poles even when endpoints agree. For $R$, split the change into the three terms for $R_g$ and the change of offset $R-R_g$ in the same final convention. The offset includes orbital phase and any change in the reference radius. A field change can move these two terms in opposite directions.

```python
split = step.contributions("radius", reference="epoch")
print(split.terms, split.support.count, split.mean)
np.testing.assert_allclose(split.mean.sum(), split.total_mean, atol=1e-12)
np.testing.assert_allclose(split.second_moment.sum(), split.total_rms**2)
np.testing.assert_allclose(split.covariance.sum(), split.total_std**2)
```

Use **all** entries of either matrix, including both off-diagonal halves. The calculation uses one intersection of valid stars and one set of weights. `step.budget()` reports moments on the support of each coordinate separately, with `joint` counting their intersection. Its default weights are `mass_before`. Choose `mass_after` or `count` for other questions. The effective sample size is $(\sum w)^2/\sum w^2$. Empty or zero-weight moments are NaN. Check `action_reason`, `guiding_reason`, `near_transition`, `low_momentum` and `near_resonance` on each measured view before adding cuts. Failed actions do not remove valid angular momenta.

### Require force evidence at both endpoints

For an adaptive reference, compare the unfiltered result with a cohort meeting both force decisions. Here the same two stars are observed in reverse order with different chart origins. Both have a guiding radius. Only ID 7 also passes the action excursion check.

```python
from examples.adaptive_potential import recipe, sources
from examples.actions_and_migration import observe

field = recipe(particles=False)(sources())
keys = np.array([7, 8])
q = np.array([[2, 0, 0], [9, 0, 1]])
u = np.array([[5, 86, 4], [16, -61, 32]])
early = observe(field, keys, q, u, [1, 0, 0], [0, 1, 0])
late = observe(field, keys[::-1], q[::-1], u[::-1], [2, 0, 0], [0, 2, 0])
pair = p.radial_migration(
    {1: early, 2: late}, times_gyr={1: 4, 2: 4.25}, edges=[0, 4, 12]
).compare(1, 2)
keep = pair.field_support("guiding_radius") & pair.field_support("jr")
screened = pair.matrix(ids=pair.shared_ids[keep])
print(pair.shared_ids[keep], screened.matched.mass_before)
assert screened.matched.count == 1 and pair.matrix().matched.count == 2
```

`field_support(name, reference)` returns a Boolean mask in `shared_ids` order. Both endpoints must have a finite value, a passed fit and coverage of the point and its guiding circle (`guiding_radius`, `offset`) or estimated excursion (`jr`, `jz`). For `axis_effect` or `potential_effect` it intersects both comparisons. Apply `continuous` separately if required. Neither radius nor signed angular momentum needs a force model. Keep the unfiltered counts and both endpoint masses to quantify the effect of screening.

Inspect `fixed`, `tilted` and `epoch` separately. Each fitted view records its `source_to_aligned` rotation. A change of the vertical direction removes the original height bounds from the aligned model. The measured view checks the original chart. A projection after fitting retains only the original source decision and point coverage. Projected or unassessed fields give an all-false evidence mask. Use an [even axial fit](actions.md) with `symmetrize=False` to test the field actually used. Never interpret a change in coverage as a change in the same stars.

## Account for selection, mass and birth radius

`step.matrix("guiding_radius")` and `step.matrix("radius")` have early rows and late columns. Bins include the left edge and the very last right edge. Each table retains `count`, `mass_before` and `mass_after`. `probability()` conditions on **matched, valid, in-range** destinations. Empty rows are NaN. Add `outside` and `invalid` to the in-range totals to recover `matched`. Compare unmatched IDs separately.

For a longer baseline, use `span = h.compare(start, stop)` and `span.matrix()`. To require a detection at every recorded epoch in the span, use `span.matrix(ids=span.shared_ids[span.continuous])`. Check intermediate validity and radial limits separately. With sparse observations a star can leave the aperture and return unseen.

A model can prescribe exchange probabilities between rings ([Chen et al. 2023](https://doi.org/10.1093/mnras/stad1568)). Using a product of measured adjacent tables to predict a long interval assumes that the current bin captures all the history needed for the next step. Consider four equal-mass stars, two in each bin. At the middle observation one from each pair has switched bins. At the end all four are back in their original bins. Both adjacent tables give 50% in each destination. Their product also gives 50%, even though direct ID matching gives 100% on the diagonal. The final mass in each bin agrees either way.

To compare the two sides of 3 kpc, place the cut on a bin edge and include both endpoints in the table. Use initial masses for both directions. Here the rows and columns below 3 kpc have index 0.

```python
cut = step.matrix("guiding_radius", edges=[0, 3, 15])
assert cut.invalid.count == cut.outside.count == 0
m0, m1 = cut.mass_before, cut.mass_after
net_out = m0[0, 1] - m0[1, 0]
mass_change_inside = (m1[:, 0] - m0[:, 0]).sum()
np.testing.assert_allclose(
    m1[:, 0].sum() - m0[0, :].sum(), mass_change_inside - net_out,
)
print(cut.count[0, 1], cut.count[1, 0], net_out)
```

In the controlled example one star moves outside and none move inside by guiding radius. The net outward transfer is 100,000 solar masses at initial weight. The matched mass inside falls by 170,000 solar masses. The other 70,000 comes from mass loss of the stars ending inside. To obtain the total interior mass change, add births and entries inside at the end and subtract stars inside at the start that went missing. Repeat with `"radius"` and with `reference="epoch"`. A star on opposite sides at the endpoints may have crossed repeatedly. The two directions of transfer can nearly cancel, so report both.

For shared stars, `step.exchange()` splits the extensive angular momentum change as $m_0(\ell_1-\ell_0)+(m_1-m_0)\ell_1$ with $\ell=L_z$ per unit mass. Add the final momenta of entrants and births, then subtract the initial momenta of missing stars. The signed `loss` includes that subtraction. Check `residual` against the scale of the absolute endpoint momenta. Without formation dates, all arrivals are entrants. Absence can reflect a cut or missing data. It does not diagnose destruction.

The fraction outside the diagonal depends on where the edges fall. [Olsen et al. (2026, preprint)](https://arxiv.org/abs/2611.33326) study how binning affects reconstructed star formation histories. For a separate check on a migration matrix, freeze the cohort and weights and slide uniformly spaced interior edges through one bin width $w$. Keep the outer limits fixed and beyond the sample. For two radii a distance $d$ apart, the fraction of shifts placing a boundary between them is $\min(d/w,1)$. A shorter interval covers a length $d$ of possible offsets, and an interval at least $w$ long always contains an edge.

```python
width = 2.0
d = np.abs(np.asarray(step.delta("guiding_radius").in_units("kpc")))
m = np.asarray(step.mass_before.in_units("Msol"))
use = np.isfinite(d) & (m > 0)
predicted = np.average(np.minimum(d[use] / width, 1.0), weights=m[use])
shifts = width * (np.arange(32) + 0.5) / 32
fractions = []
for start in shifts:
    edges = np.r_[0, np.arange(start, 15, width), 15]
    cells = step.matrix("guiding_radius", edges=edges)
    assert cells.outside.count == 0
    mass = np.asarray(cells.mass_before)
    fractions.append(1 - np.trace(mass) / mass.sum())
assert abs(np.mean(fractions) - predicted) <= 1 / len(shifts) + 1e-12
print(min(fractions), predicted, max(fractions))
```

Use positive total weight on a common valid sample. With $N$ evenly spaced shifts the error in this average is at most $1/N$ because each pair contributes a single interval modulo $w$. The identity does not apply to adaptive widths. Report the displacement distribution alongside the cross-bin fraction.

```python
age = h.cohorts("age", [0, 1, 2, 4], at=11)
for ids in age.groups:
    print(step.matrix(ids=ids).matched, step.budget(ids=ids).jr.rms)
print(step.exchange().residual)
```

Fix membership at one epoch (default last measured) before following a cohort. `age` is in Gyr. For formation scale factors first use the intended cosmology and pass `ids=` and `values=` with ages. Supply both arguments for `metallicity`, `custom` and `birth_radius`. Use dimensionless values for the first two and document mass fraction, logarithmic abundance or category convention. Lists of integer IDs can go directly to `matrix`, `budget`, `contributions` or `exchange`. Selecting by final membership excludes earlier losses. Compare populations selected at each end and record `missing_ids` and `outside_ids` from the grouping.

For recorded **absolute** birth positions in the common axes, give one row per catalogue ID. Use physical kpc for time dates and comoving kpc for scale factors, removing any reduced Hubble parameter first. The returned radii are physical. This function accepts a history with formation scale factors.

```python
def by_birth(h, ids, xyz, formed_gyr, box_kpc):
    b = h.birth_radii(
        ids, xyz, space="comoving", interpolation="hermite",
        times_gyr=formed_gyr, box_size=box_kpc, max_interval=0.5,
    )
    groups = h.cohorts("birth_radius", [0, 2, 4, 6, 10, 20],
                       ids=b.ids, values=b.radius)
    return b, groups
```

Interpolate the centre between bracketing observations, and normalize the linearly interpolated pole. For periodic coordinates give the box in the same space as the birth positions. The minimum image assumes less than half a box of motion between observations. Exact ties, missing poles, large tilts, long intervals, timeline gaps and extrapolation have separate diagnostics. The default uses linear interpolation in the recorded clock. For scale factors, supplying formation `times_gyr` switches the interpolation parameter to cosmic time. Hermite interpolation requires those times and uses $d\mathbf x_\mathrm{com}/dt=\mathbf v_\mathrm{pec}/a$. The physical-time case uses `space="physical"` and stored times. `center_correction` measures the Hermite shift relative to a straight line. Compare against omitted intermediate observations. Neither that shift nor the first observed radius measures the error in an individual birth radius.

## Reproduce and challenge a measurement

Run `uv run --no-sync python benchmarks/compare/actions.py --particles 384 --scan --curves` from the checkout. The [benchmark](../benchmarks/compare/actions.py) compares analytic phases with independent quadrature, integrates four difficulty groups and reports failures, scatter, focal validation and orbit fits. On one local run 64 nodes accepted 384/384 spherical controls with maximum normalized action error below $10^{-13}$, relative frequency error below $10^{-10}$ and wrapped phase error below $2\times10^{-9}$ rad. With 32 nodes 338/384 passed. Report denominators together with errors.

With `--curves`, compare 128, 1024 and 4096 base knots over the same range and count changes in each validity mask. At accepted radii the script evaluates the model force and potential directly. It reports residuals for squared angular momentum, circular energy in local squared-speed units, and squared epicyclic frequency using a centred force difference with relative step $10^{-5}$. Residuals check the equations at returned roots. They cannot detect an unsampled branch or certify the mass model.

To use local measured data, save a portable series with its physical clocks. Keep this file private. Use the optional `orientations` and `scale_factors` keys when needed.

```python
import json
from pathlib import Path
from pynbodyext.calculate import ValueCodec

def save_input(features, times, **extra):
    data = dict(features=features, times_gyr=times, edges=np.arange(0, 22, 2), **extra)
    payload = ValueCodec(portable_only=True).encode(data)
    Path(".cache/measurements.json").write_text(json.dumps(payload), encoding="utf8")
```

Use a mapping of `StellarFeatures` with a measured final pole. Add `--measurements .cache/measurements.json --steps 4096 --dt 0.5 --per-group 10 --scan`. The script uses the last measured reference, checks independent ID intersections, both endpoint masses, two-dimensional histograms and second moments, then tests the last frozen field. The four groups prioritize low angular momentum, large eccentricity, near commensurability and the remaining orbits. This stratified sample cannot estimate population fractions.

Add `--control 384` to draw up to 384 matched IDs from the last adjacent interval (seed 4921). Start each control at its measured initial phase point and propagate it in the same fixed, aligned axisymmetric model for the actual elapsed time. Here `--steps` spans that interval regardless of `--dt`, which still controls the separate orbit comparison. Inspect energy drift and the changes of $L_z$ and $R_g$ before interpreting changes of $R$. The printed RMS values for the control and the measured endpoints use initial masses on the same finite five-quantity support. Approximate actions can fluctuate even in this torque-free control. Their scatter depends on the orbit and cannot be removed by a universal variance subtraction.

For an optional generating-function experiment add `--confocal`. The initial synthetic control also times an exact confocal pair and the generic field-only cuts on the same positions and velocity directions, scaling speeds to 0.001–0.99 of local escape. Check how many points have all three phases in both paths. Fit one and two positive-mass oblate components with a common focal length to the inward midplane force and the vertical restoring force at 0.4 kpc. The benchmark uses equal weights in log force at 40 logarithmically spaced radii between 0.75 and 15 kpc. Review the bounds and the two residuals. A force fit on this grid does not guarantee acceptable angles far from the grid. In both cases use order six and retain every failed orbit. A longer integration with `--steps 16384 --dt 0.25 --stride 4 --rtol 5e-11 --atol 5e-13` spans 4096 Myr with 4097 output times. Reduce the stride to examine aliasing. These fits perform a quadrature at every saved phase point and can take several minutes.

In two local simulation checks, the estimated radial action varied more across phases on low-angular-momentum tracks than on the ordinary controls even when doubling the quadrature order barely changed the estimates. On a disjoint control sample of 384 matched stars, an endpoint-only check of separation on the four turning corners admitted 370 frozen tracks. The nested rectangle check admitted 335 at the same tolerance of 0.1. The initial-mass weighted RMS of $\sqrt{(\Delta J_R)^2+(\Delta J_z)^2}$ in those respective subsets fell from 24.14 to 15.17 kpc km/s. The change reflects selection. The action values on common support are unchanged.

Test focal selection on a separate time interval and compare with the automatic rule only at equal coverage. Vary the expansion scale and order, sampling, toy field, pole, aperture, cadence and radial support. Compare both the accepted fraction and the **same** stars across these runs.

Check both signs of migration and vary the conditioning radius ([Bellardini et al. 2026](https://arxiv.org/abs/2605.06781), [Steel et al. 2026](https://arxiv.org/abs/2607.00077), preprints). A change of action can indicate heating, a changing chart or approximation error. Two endpoints cannot establish diffusion, resonant trapping or irreversibility. For the role of perturbation coherence see [Hamilton, Modak & Winter-Granic (2026), preprint](https://arxiv.org/abs/2612.23376).
