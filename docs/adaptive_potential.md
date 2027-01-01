# Choose a static potential for a scientific measurement

[简体中文](adaptive_potential.zh-CN.md) · [Worked example](../examples/adaptive_potential.py) · [Validation and costs](adaptive_validation.md) · [Method decision](adr/0089-adaptive-expansion.md)

Start with the **target positions**, the **force law** and the **errors that
matter for this measurement**. A small rms acceleration error can coexist
with a completely missing bar. A good fit to the inner disc gives no accuracy
guarantee for a halo orbit.

[Fixed fits](orbits.md) retain their existing defaults, signatures and file format.
Use `fit_adaptive_potential` with arrays or a snapshot, or `AdaptiveExpansion`
in a measurement graph. Both return a detached `PotentialModel`. The adaptive
model carries a `quality` record. **Inspect its overall pass flag before use.**

## Run a reproducible control

From the repository root, choose new output directories.

```sh
uv run --no-sync python examples/adaptive_potential.py --output .cache/abe-smooth
uv run --no-sync python examples/adaptive_potential.py --particles --output .cache/abe-particles
```

The [example](../examples/adaptive_potential.py) writes `field.npz`, `candidates.csv`
and `summary.json`. The CSV pairs the settings and work estimates with
regional P95 errors and Pareto membership. Its pass column covers selection.
Check the overall decision in the JSON. The example reloads the model, remeasures
the validation sample and integrates two tracers only after acceptance. The first command uses an analytic
reference and needs no native gravity solver. The second asks about the finite
softened realization. It deliberately keeps a missed budget visible.

## Fit in one physical chart

Prepare centred, unwrapped positions in kpc, masses in solar masses and an xy
disc. Use the same transformation for every source and target. Keep the actual
centre, bulk velocity, rotation, aperture and particle IDs with the study. The
`frame` argument records a label. It applies no transformation.

```python
import numpy as np
from pynbodyext import properties as p

# Here sim contains the gravitating mass and tracers contains initial conditions.
train = p.potential_targets("2 kpc", nphi=32)
train["orbit starts"] = tracers["pos"][:64]
check = p.potential_targets("2.1 kpc", nphi=37, phase=0.51)
fit = p.fit_adaptive_potential(
    sim, targets=train, validation=check, softening="250 pc",
    limits={"force": 0.04, "tangential": 0.20,
            "bar": {"m2": 0.08, "m2_phase": "3 deg"}, "disk": {"vertical": 0.06}},
    max_candidates=48, max_terms=12000, evaluations=1_000_000,
    frame="centre of the galaxy, frozen disc axes",
)
q = fit.quality
print(q["passed"], q["selected"], q["pareto"], q["reference"]["passed"])
for stage in ("selection", "validation"):
    print(stage, q[stage]["score"], q[stage]["failed"])
```

The four presets (`core`, `bar`, `disk` and `halo`) label illustrative rings,
with no morphological interpretation. The default uses the weighted half-mass
radius of the included sources. Supply physical samples for a central point mass
or for a disc embedded in a much larger halo. Cartesian arrays can have shape
`(..., 3)`. Use a mapping for regions and nested thresholds for special cases.
An initial-condition sample only tests starting positions. Include a separate
sample along representative paths when the full orbit is of interest.

Validation positions must be disjoint. The search uses only selection positions
for scale coverage, costs and errors. A held-out failure never reselects the
model. If it motivates another search, reserve fresh validation positions.
Queries beyond the winning cylindrical domain raise a domain error, including
during integration or validation. Plan support for the entire experiment.

To leave a margin for spatial variation, give the selection and validation
samples distinct names. For example, use `targets={"fit_disc": train["disk"]}`,
`validation={"test_disc": check["disk"]}` and
`limits={"force": 0.04, "tangential": 0.10, "fit_disc": {"tangential": 0.05}}`.
This asks the search to meet 5% on the selection rings and checks 10% on
the reserved rings. Set both budgets before measuring the reserved points.
The margin is an experiment design choice. It gives no statistical coverage
guarantee. For weak torques, repeat the check at different heights and radii.

### Choose the reference

| Goal | Reference and interpretation |
| --- | --- |
| `particles` (default) | Supply positive `softening` in kpc. Compare with the same masses and kernel. Plummer uses its scale length. The spline length is its **full support radius**. A source at a query position contributes its softened potential. Targets are external test particles. |
| `smooth` | Supply an independent `reference`. For arrays use a callable or tuple returning potential, acceleration, optional density, then optional Hessian of potential. For a calculator provide the numerical tuple. Concatenate regions in insertion order, selection before validation. Shapes are `(N,)`, `(N,3)`, `(N,)` and `(N,3,3)`. |

Potential uses (km/s)², acceleration (km/s)²/kpc, density Msol/kpc³ and
Hessian (km/s)²/kpc². Use a common potential zero at infinity. Convertible
unit-bearing arrays are supported. SCF projects the unsoftened particle measure.
A discrepancy against a softened direct sum includes the different force laws.
Independent queries on the same particles test spatial approximation. Assess
shot noise with independent particle realizations, an analytic density or other
independent evidence. An external reference records an unverified solver status.

The native solver uses direct summation at `reference_theta=0` or a tree at
`0 < reference_theta <= 1`. `multipole_order` ranges from 0 to 5. For each
region in each sample, check up to `reference_checks` positions (default 4)
against a separate blocked NumPy sum of the kernel's interior and exterior
shells. Inspect `q["reference"]` for checked indices, regional residuals, radial
extent and the tolerance. Each regional force P95 must meet `reference_limit`
(default 0.01). For a torque study use a mapping such as
`reference_limit={"force": 0.01, "tangential": 0.05}`. Add `"m2": 0.03` only
if every audited region includes complete rings and set `reference_checks`
high enough to include them. Missing required diagnostics fail the audit.
Prefer the direct reference and repeat at higher angular resolution. A small
audit cannot certify unsampled points. Density or tidal limits request the
more expensive independent kernel derivatives at every particle-field target.

For `reference_theta="auto"` the solver uses a direct sum through 25,000
sources. Above that size it tries θ = 0.5, 0.25, then 0.125 and keeps
the first setting that satisfies every selection audit. It falls back to
a direct sum when all three fail. Inspect `q["reference"]["calibration"]`
for the ratios and decisions and `q["reference"]["theta"]` for the actual
opening. Validation can fail the reference but cannot change that choice.
Building a tree can be costly for just a few targets. Specify zero for
direct summation regardless of N.

## Choose how much to fit

`candidates="scf"` tests Hernquist and Plummer at half, one and twice the scale
inferred from each component's half-mass radius. The search includes the
monopole, `(nmax,lmax)=(4,2)` and `(8,4)`, axial and reflection symmetry,
and a filtered alternative. At the matched scale it also tests (4,0) and
(8,0) to refine the spherical profile within a five or nine term budget.
These choices reuse the full projection at that scale.
`candidates="cylindrical"` tests nested 13 and 25
knot grids concentrated near the plane and axis, with 12 and 24 angular
samples, `mmax` of 0, 2 or 6, and two gravity settings. Up to 25,000 sources
these are direct and θ=0.4, above that θ=0.25 and 0.5. `"auto"` combines the
applicable choices. A grid requires one common softening length within the
component. SCF with a smooth reference can omit softening entirely.

For a localized perturber compare explicit grids at the same knots with
`mmax` of 32, 64, 96 or 128 and, for example, `nphi=384` and 512.
Use more than twice the largest order for each independent test ring,
then recheck with denser angular sampling. A narrow feature may need
many orders even with a small contribution to the total force.
The automatic menu stays small to avoid fitting individual particles
by default. Review the [companion experiment](adaptive_validation.md)
and rebuild the [native evaluator](../cpp/README.md) before using orders
above 32 in a source checkout. Older releases cannot evaluate such grids.

For a central compact source, `"auto"` uses `{"kind": "central_mass"}` if
all positive masses are **exactly** at the origin and share one Plummer
softening ε. A constant per-source array also qualifies. This option
stores the exact field −GM/√(r²+ε²) as a Plummer monopole of mass M.
It skips sampling-noise inference. Ordinary unsoftened SCF projection of
a delta function at that scale yields 16M/(3π) for the first coefficient.
For displaced objects, distinct lengths or a spline kernel, an explicit
`central_mass` request fails. If the full sample has zero half-mass radius,
supply target positions.

To resolve a thin disc or compare a wider range of orders, supply explicit
candidates. This example assumes physical arrays `xyz` and `mass` and disjoint
Boolean masks from the **same rows**.

```python
r = np.linspace(0, 16, 65)
z = 0.2 * np.sinh(np.linspace(-np.arcsinh(6 / 0.2), np.arcsinh(6 / 0.2), 33))
grids = [
    dict(kind="cylindrical", radii=r[::stride], heights=z[::stride],
         nphi=nphi, mmax=m, theta=0.35)
    for stride, nphi, m in [(2, 24, 4), (1, 48, 4), (1, 48, 12)]
]
parts = {
    "stars": dict(selection=is_star, candidates=grids, softening=0.2),
    "halo": dict(selection=is_dm, candidates=[
        dict(basis="hernquist", scale_radius=12., nmax=n, lmax=4, shrinkage=1.)
        for n in (4, 8, 12)
    ], softening=0.4, weight=1.),
}
field = p.fit_adaptive_potential(xyz, mass, components=parts, targets=train, validation=check)
print(field.quality["source_mass"], field.quality["excluded_mass"])
```

Each partition can set `selection`, a positive scalar `weight`, `softening`,
`kernel` and `candidates`. Named families work on snapshots. Calculators also
accept a filter with no separate frame transform. Per-source softenings index
the full input before masking. The fit rejects intersecting masks and repeated
selected snapshot rows, and reports excluded mass. Distinct array rows are
assumed to represent distinct sources. A wind row can gravitate without being
a stellar tracer. An aperture split alone does not identify a physical bulge.
Manual model addition assumes disjoint masses and drops any old quality decision.
Recheck the combined force with `p.potential_quality`.

`max_terms` caps retained real coefficients, excluding symmetry-forbidden SCF
entries. `max_candidates` bounds the number of scheduled combinations. A
partial search samples the ordered product and can miss a better combination.
If a combination exceeds the total term cap, the search fills the free slots
with untried feasible combinations in order of increasing term count.
When the affordable combinations fit within the candidate budget, all are
tested. `search.get("budget_replacements", 0)` counts replacements.
`search` records possible, in-domain, scheduled and evaluated counts, shared
projections and sampled grid positions. A single-component search streams
candidate fields. Composite searches reuse component fields and add their
forces before scoring. Reuse of a projection requires fixed basis, scale and
source chart. Grid samples require the same source law and solver settings,
matching knots and compatible angular increments. In the search report,
`gravity_samples` counts sampled ring entries and `gravity_queries` counts
actual query positions after folding the axis to one point per height.
The corresponding `bootstrap_` fields count work on resampled masses.
Only coordinates are shared across different solvers or mass draws.
The fit retains up to 64 MiB of templates per active component.

The Pareto set minimizes standalone fit work, work per evaluation and worst
normalized budget violation. These are deterministic estimates. SCF work
scales with dense modes and particles. Grid work counts sample interactions
or estimated tree visits, plus spline cells. The [benchmark](adaptive_validation.md)
measures real times. Among passing candidates choose the lowest
`fit_work + evaluations * evaluation_work`. Otherwise return the smallest
violation, preferring complete diagnostics. An unavailable required diagnostic
fails and the score is `None`. Only a passing selection, a successful validation
when supplied, and a passing particle audit can give an overall pass.

## Interpret errors and filters

- `regions` reports counts, medians, P90, P95, P99, maxima and rms. Limits
  use P95 in each region. `absolute` is the norm of the vector residual.
  `relative` divides by the local nonzero reference norm. `force` also includes
  zero points scaled by the larger of regional rms and `force_floor`, and
  checks the worst zero separately. The numerical floor includes roundoff.
  `direction` uses the cross and dot products in degrees.
  `cusp_origin` counts exact origins for a field containing Hernquist terms.
  The potential there is defined. The centre's conventional zero radial
  vector cannot pass a force test. Test the one-sided limits off centre.
- `radial`, `tangential`, `vertical` and `torque` use their own regional reference
  rms. Torque is `R a_phi` per unit mass. When a component vanishes, its scale
  falls back to the total force scale with the appropriate lever arm. Read
  `*_zero`, `*_scale` and `*_absolute` alongside ratios. On the axis, report
  the vertical force and zero axial torque. Radial and tangential directions
  are undefined there.
- Uniform rings of at least five samples resolve paired Fourier diagnostics.
  `m1` and `m2` compare the complex tangential-force coefficients relative to
  the true amplitude above the floor. Otherwise they use the force scale.
  `m2_phase` is the wrapped phase difference divided by two, in degrees.
  A missing fitted signal cannot pass a requested phase check. If the entire
  reference force is zero, a nonzero residual on any ring needs an absolute
  limit or a physical `force_floor` to give a meaningful comparison. Avoid aliasing
  with more than twice the largest harmonic, then repeat with denser samples
  to test the reference. An order `N−m` can contaminate order `m` on N nodes.
- The `angular_resolution` record uses only complete uniform rings.
  `minimum_rms_by_m[j]` is the smallest tangential RMS error achievable on
  these positions by independent sine and cosine pairs of orders 1 to j on
  each ring. The mean force is excluded because the potential is periodic.
  The curve stops at 128 or below the smallest ring's Nyquist frequency.
  All values have acceleration units. For a non-vanishing signal divide by
  `reference_rms` for fractions. At the field's `mmax` inspect
  `minimum_rms`, `in_band_rms` (the mismatch among retained frequencies),
  `leakage_rms` (fitted power outside the assumed band, expressed as RMS)
  and `residual_rms` (total). The first three are unavailable for unresolved
  orders. With negligible leakage the total squared is the sum of the first
  two squares. A large minimum can motivate a larger mmax. Radial and
  symmetry constraints may prevent reaching this ideal. These sampled RMS
  values cannot bound P95 or distinguish noise from real structure.
- Adaptive fitting defaults to `force=0.05`, `tangential=0.25` off axis and the
  same limit for `m2` on rings. Set the values explicitly for your task. Add
  `m1` and `m1_phase` when lopsidedness matters. The independent
  `potential_quality` function accepts just the limits supplied.
- Both fit families derive force from the same scalar potential. The Poisson
  report compares minus the divergence of acceleration with a separate
  scalar Laplacian stencil and counts negative densities. Check density against
  independent data before interpreting it. `mass` checks the SCF asymptotic
  monopole. Bounded grids have no far-field inference. A cusp, an unresolved
  high harmonic on the axis or a domain edge can prevent a derivative check.
  Compare `fit.tidal_diagnostics(points, step="1 pc")` at multiple steps.
  Tides use minus the potential Hessian. Positive eigenvalues mean stretching.

For SCF, `source[name]["statistics"]` retains the raw coefficients after symmetry,
variances and within-pair covariance in the cosine slots of `cross`. At fixed
total M, the influence of row i on coefficient c is `m_i (f_i − c/M)`.
Sum outer products with the finite-sample correction `N/(N−1)`. For unequal
masses inspect `effective_count = M² / sum(m_i²)`. This is a sampling model
for independent rows, with no estimate of full cross-mode, correlated
particle or model uncertainty.

`bootstrap=2..256` instead makes Poisson(1) draws of the particle counts,
normalizes positive draws back to fixed mass and records the usable draw
count. Each grid draw rebuilds the solver for the changed masses. Budget
this explicitly. Grid statistics are absent at zero draws. Component seeds
follow sorted names, starting at `seed`. The grid stream uses `[component_seed,1]`.

A candidate's `shrinkage` λ defaults to zero. The gain is `P/(P+λV)` with
observed pair power P and noise trace V. `significance` is `P/(P+V)`, a
bounded descriptive ratio. `noise_dominated` means `P<V`. Grid pairs use
volume-weighted integrals over the knots, preserving one gain across space.
The SCF leading monopole and grid mean are protected, as are m=1,2 by default.
Set `protect=((0,1,1),(0,2,2))` to exempt individual SCF pairs, or use integer
orders for both families. Symmetry and truncation can still remove a mode.
Inspect the actual filtered coefficients in `fit.components`. Validate any
filter on a known asymmetric signal.

## Save, screen and compare

```python
from pynbodyext.calculate import Pipeline

recipe = p.AdaptiveExpansion(train, validation=check, softening=0.25, candidates="scf")
graph = Pipeline({
    "field": recipe,
    "check": p.PotentialQuality(source=recipe),
    "tide": p.PotentialTides([[2., 0., 0.]], step=0.001, source=recipe),
})
result = graph(sim)
result["field"].save("selected.npz")
restored = p.PotentialModel.load("selected.npz")
report = p.replay_quality(restored)
```

The version-2 archive stores the selected representation and the recorded
reference values, target order, candidate settings, costs, filters and decision.
It contains no source snapshot. Use a trusted source and a pinned
[Study](database.md) for rerunning the recipe. `replay_quality` remeasures one
sample, preferring validation. `PotentialQuality` also reports the original
decision and solver status. Changing its limits leaves the stored result intact.

[Tracks and frequency maps](orbits.md), [stellar features](stellar_decomposition.md)
and tides carry `potential_quality` and `in_sample_bounds`. The latter is a
coarse spatial envelope. Inspect the full path, the duration, sampling and step
convergence. A failed fit keeps raw lines and circularities, suppresses family
labels, and adds `potential_budget_failed` to stellar warnings. An excursion at the start, a completed step or a saved sample also
suppresses family and stability labels. Reducing output frequency cannot
hide a completed step. Motion between checks can still leave the envelope.
Stellar features distinguish `potential_outside_sample` at measured positions
from `potential_circle_outside_sample` along valid matched circles. Read
`circle_in_sample_bounds` per star. For tides check
`stencil_in_sample_bounds` to include all offsets of both differentiation steps.
Use
`lines.relation_stability((1, -1, 0), finer_lines)` to bound normalized
detuning over full and half windows and repeats. Inspect `signed_detuning`
for its direction. Repeat measurements must use matching declared frames.
A stable commensurability alone cannot establish resonance trapping or chaos.

For [orbit libraries](schwarzschild.md), pass the model to `build_library`
or reduce its measured track with `OrbitOccupations`. The callable from `model.compile()`
keeps the fit decision. An external callback has no stored decision.
Both library paths keep the integration checks before subsampling. A failed fit or an uncovered orbit withholds its family label.
Use `lib.valid & lib.in_sample_bounds & lib.potential_quality["passed"]`
to require both numerical validity and this scientific screen. The
unfiltered occupation columns remain available. A library integrated
directly from a static model also reports `circle_in_sample_bounds` for
the matching circular orbits. A track alone lacks the circular speed curve.

For [actions and guiding centres](actions.md), an explicit SCF candidate
can specify `symmetry="axisymmetric_even"`. This tests the even zonal
field during model selection. All-even groups skip unused harmonics in
the projection. Mixed groups share the full projection. Compare against
the desired reference, since a symmetric force has no azimuthal torque.
[Migration comparisons](migration.md) can screen both endpoints with
`step.field_support()`. Inspect each fit separately before combining them.

`field.quality_summary()` returns the decision without testing new points.
The numerical `field_id` identifies the coefficients. The additional
`fit_settings_id` distinguishes fit options, component settings and
regional budgets even when the worst score is unchanged. New fits record
digests of per-source lengths and Boolean masks in input order. They
cannot confirm particle identity between different snapshots.

For different epochs, `first.coefficient_difference(second)` gives second minus
first before filtering. Fix the basis, scales, orders, symmetry, grid, units,
force law for grid sampling, component definitions and chart. Independently
check actual axes, centre and source identity. Equal labels cannot verify
them. Refit in a fixed reference basis if adaptive choices differ.
