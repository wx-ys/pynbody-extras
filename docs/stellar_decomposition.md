# Stellar kinematic decomposition

[简体中文](stellar_decomposition.zh-CN.md) · [Two-snapshot example](../examples/stellar_decomposition.py) · [Design](adr/0082-stellar-decomposition.md)

Start with a galaxy in its rest frame, with a physically adequate mass selection and unique stellar IDs. The default fits all active mass and classifies the stars. The resulting labels and probabilities belong to that measurement.

```python
from pynbodyext import properties as p, viz

f = p.StellarKinematics()(sim)
parts = f.decompose()
print(parts.names, parts.warnings, parts.masses(soft=True))
labels = parts.particle_array(sim)
disk = parts.select(sim, "cold_disk")
```

Use `viz.stellar_overview(parts)` for the [component comparison](stellar_maps.md). It combines the three orbital planes, fitted covariances when available, face-on and edge-on density, and line-of-sight velocity. `viz.stellar_maps` also accepts `f` directly for total maps.

With an [adaptive field](adaptive_potential.md), inspect `f.potential_quality`
alongside `f.valid`. Equal-energy matching can succeed outside the tested
envelope even when the measured star lies inside. For a conservative screen
use the two coverage masks independently of the validity definition.

```python
inside = f.in_sample_bounds & f.circle_in_sample_bounds
eligible = f.valid & inside & f.potential_quality["passed"]
```

The second mask tests the entire matched circle, including extrema of a
tilted plane, and is false for missing circles. This checks the envelope
of the validation positions when supplied. It cannot verify local
accuracy or every knot of the interpolated energy curve. Inspect the
[analytic controls](adaptive_validation.md) before setting a tolerance.

## Build a reproducible measurement

- Give `sim` all gravitational sources in one galaxy, including gas and dark matter when present. Use `selection` for a Boolean vector or filter on **all active rows**, and `aperture` for an inclusive three-dimensional cut on the stars. A calculator-level filter changes the source mass too. Never fit the field on a star-only subview. The default rejects that case and a view that drops an entire gas or dark matter family present in the ancestor. No code can infer an omitted outer halo or the completeness of a cutout.
- Supply stored `pos`, `vel` and `mass` with convertible units and a unique integer `id_field` (default `iord`). Only targets need velocities. Select wind-free stellar targets using a positive `formation_field`, with `formation_kind="scale_factor"` for a birth expansion factor, or `"time"` for cosmic time. Material removed by this test still contributes to gravity. Leave the field unset when it is unavailable.
- Use a common origin, velocity zero and basis. Bare inputs are physical kpc, km/s and Msol. Conversions respect the snapshot cosmological context. `box_size` applies minimum-image displacements about `center` for an isolated fit. It does not add periodic forces. A selection filter sees the input chart. Use `aperture` for a radius relative to the specified center.
- The default fits a spherical harmonic expansion after centring, with a Hernquist basis, a fitted scale and orders `nmax=8, lmax=4`. It uses every active source, with no symmetry restriction. For another basis or resolution, centre and unwrap the entire input before passing an unfiltered potential calculator. A literal total [potential model](orbits.md) also works on a tracer-only snapshot. Supply that model in the centred, unwrapped coordinates and the original orientation. Its mass coverage and zero of potential are the caller's responsibility. For a sum of components check for double counting and common coverage.

```python
from pynbodyext.filters import FamilyFilter

stars = p.StellarKinematics(
    center=origin, bulk_velocity=bulk, axis=(0, 0, 1),
    box_size=box, aperture="30 kpc", selection=FamilyFilter("star"),
    formation_field="aform", formation_kind="scale_factor",
)
f = stars(sim)
# Alternative for an already centred galaxy with unwrapped positions
field = p.PotentialExpansion(nmax=12, lmax=6, basis="hernquist")
other = p.StellarKinematics(field, nphi=128, aperture="30 kpc")(centred_sim)
```

### Energy and circularity

In this frame `energy = phi + dot(v,v)/2` has units (km/s)² with zero at infinity. `j = cross(r,v)`, `jz = dot(j,axis)` and `jp = |cross(j,axis)|` are specific angular momenta in kpc km/s. The default directed normal follows the mass-weighted sum of the bound stellar angular momenta. When `spin = |Σ m j| / Σ m |j|` is at or below `min_spin=0.05`, the automatic normal and its projections are unresolved. Inspect `f.poles` and supply a physically motivated direction. The same warning remains with an explicit normal.

At each radius, average the potential and radial acceleration over a complete ring normal to the axis. Define `vc² = −R mean(a_R)`, `Ec = mean(phi) + vc²/2` and `jc = R vc`. Use the actual potential at the star for its energy. Invert `Ec(R) = energy` using shape-preserving cubic interpolation on contiguous, strictly rising segments of both Ec and jc. Reject ambiguous branches, field gaps and extrapolation. In a strongly asymmetric field this defines a reference circle in the averaged potential. A real planar circular orbit need not exist.

| Field | Meaning |
| --- | --- |
| `epsilon` | Signed `jz / jc(E)`, used by every built-in model |
| `jp_over_jc` | `jp / jc(E)` |
| `energy_fraction` | `E / energy_scale` with the absolute minimum bound target energy by default. Pass a positive physical divisor to keep a fixed scale across fits. |
| `epsilon_local` | `jz / (R vc(R))` at the current cylindrical radius. Eccentric orbits can have a very different local value. This diagnostic can exist for an escaping star. |
| `reason` | 0 valid, 1 outside field, 2 unbound, 3 weak automatic spin, 4 no stable matched circle, 5 ambiguous orbit. Check `reasons` and `valid` on the result. |

The automatic `radii` grid starts with 1024 logarithmic points clipped to the shared cylindrical coverage. Where the mean radial force changes sign inside the model, `curve` retains all requested knots and includes [additional rings to resolve low circular momenta](actions.md#solve-for-a-guiding-radius). Recompute old measurements to apply this refinement. Supply at least two increasing positive radii to check convergence or extend the range near escape. `nphi=64` must exceed the retained angular order. At or below twice the order, `angular_aliasing` warns that the force diagnostics may be biased. A tilted cylindrical field can require even finer sampling. Inspect `curve`, vary both resolutions, and check force convergence separately. Ratios outside ±1 are retained.

## Choose an estimator

Call `f.decompose(method, **options)` directly. In a graph, pass `source=stars` to `p.StellarDecomposition` and put method-specific options in `model_options`. The shared options are `weight`, `seed`, `min_probability` and, for mixtures only, `n_components`. The estimator consumes the measured rows in exact ID order and restores their original order.

| Method | Decision | Important limit |
| --- | --- | --- |
| `circularity` | Strictly above `disk_cut=0.7` gives `disk` and strictly below its negative gives `counter_disk`. Other rows enter `spheroid`. | A coarse proxy. A warm prograde population can fall on the spheroid side. See [Baucalo & Mitrašinović (2025)](https://arxiv.org/abs/2506.20002). |
| `poles` | Within `cone_angle=30` degrees of either end of the directed axis gives `aligned` or `opposite`. Other stars are `off_axis`. Total angular momentum at or below `min_j=0.05` times jc gives `low_j`. | An explicit-axis variant of [Irodotou & Thomas (2021)](https://arxiv.org/abs/2009.08483). Their densest sky direction is replaced here with the shared reference axis. An isotropic population puts a fraction (1−cos θ)/2 in **each** cap by chance. |
| `abadi` | Two-component reflection inspired by [Abadi et al. (2003)](https://arxiv.org/abs/astro-ph/0212282). Mirror retrograde stars in circularity for `spheroid`. The residual gives `disk`. | Assumes a symmetric, nonrotating spheroid. No thin/thick split. |
| `jehistogram` | Mirror jointly in circularity and normalized energy as in [Cristiani et al. (2024), section 2.1](https://doi.org/10.1051/0004-6361/202451202). Defaults to 100 signed circularity bins and 20 energy bins. | Test sensitivity to sparse cells and bin widths. |
| `zana` | Use a binding-energy valley, then reflect on each side as in [Zana et al. (2022), section 2.4](https://doi.org/10.1093/mnras/stac1708). The symmetric parts give `bulge` and `halo`. Residual stars above `disk_cut=0.7` give `thin_disk`. Other residuals give `pseudo_bulge` on the more bound side and `thick_disk` on the less bound side. | If no cut survives, only the more bound labels are available. Inspect `no_energy_split`. |
| `gmm` | Full-covariance Gaussian mixture with a fixed count, modified BIC or standard BIC. Group the statistical clusters by their centres. | Conditional on initialization, the field, the fitted population and the physical cuts. Inspect the search and compare alternative seeds. |

### Mirroring and the energy cut

All reflection methods assign negative and exactly zero circularities to the symmetric component. For a positive row the symmetric probability is the ratio of negative to positive weight in its cell, capped at one. Excess negative weight is recorded as `model["unmatched_weight"]`. The prograde residual carries the complement. Randomly order the positive members, lay out their weights on a circle and select interval midpoints in a randomly rotated arc of the requested fraction. Equal weights give the exact count quota. Unequal weights recover the quota in expectation. Mirror probabilities describe this sampling rule. A real opposite disk violates the symmetry assumption.

Use an even `circularity_bins=100` across [−1, 1]. The joint method splits [−1, 0] into `energy_bins=20` bins. Exterior magnitudes occupy an additional bin on each axis. `ratio_limit` requires both |ε| and jp/jc strictly below the specified value. It defaults to 1.5 for `zana` and is disabled elsewhere. Set it to `None` to keep every measurable ratio.

For `zana`, set a negative `energy_cut` on normalized energy or inspect `model["energy_search"]`. The count search starts with 25 bins up to the 90th percentile, retrying the full range if needed. A trough must be no higher than its immediate neighbors, strictly below at least one and below both second neighbors, with more than max(1000, 1% of the sample) stars to the right. Double the resolution up to floor(√N/2) clipped to 80–400. Keep minima within three current bin widths of a previous trough. This implementation uses the lowest surviving bin centre after refinement, stopping at one minimum or the limit. A star on the cut belongs to the more bound group. The search uses counts. The subsequent reflection uses the requested weights.

### Gaussian mixtures

The default fits `columns=("epsilon", "jp_over_jc", "energy_fraction")`. A nonempty subset is allowed. Omitted coordinates for interpreting centres are posterior means of the fitted sample. The default search follows [Du et al. (2019), equations 2–3](https://arxiv.org/abs/1909.06063). For d coordinates, K Gaussians, mean log likelihood L and effective count N, use

```text
q = 1 + d + d(d+1)/2
modified BIC per star = −2 L + q K log(N)/N
standard BIC          = −2 N L + (q K − 1) log(N)
```

The default `criterion="du"` searches from `min_components=2` through `max_components=15`. Subtract the mean over the last `reference_size=5` scores and take the **first** difference strictly below `bic_threshold=0.1`. `criterion="bic"` starts at one by default and chooses the minimum conventional BIC. Passing `n_components` fixes K. The automatic upper bound is at most floor(N/(d+1)), with a minimum of one. Identical rows permit a single automatic cluster. If the Du reference range cannot be reached, the result reports `limited_bic` and uses conventional BIC on the available candidates.

`weight="number"` is the paper-style default. `"mass"` or a finite nonnegative vector in target order uses weighted EM, weighted mean log likelihood and Kish count (Σw)²/Σw², an extension of the number criterion. Zero weight abstains. The default fits every eligible star. `fit_limit` uniformly samples without replacement before weighting, stores `search["fit_ids"]` and predicts all eligible rows. Check `subsampled_fit` against a full run. Resampling can change labels even at the same K.

The seed defaults to 0. Each K uses an independent random stream, so a fixed count replays that candidate at the same seed and settings. Inspect `search["restart_scores"]`, `restart_iterations`, `restart_converged` and `selected_restarts` for local optima. Initialization uses weighted distance seeding and six hard updates on at most 4096 rows for ordinary K. Defaults are `restarts=3`, `regularization=1e-6` added to the covariance diagonal, `batch_size=8192`, `max_iter=300` and `tolerance=1e-4` in mean log likelihood. The cached moment update falls back to centred differences for wide coordinate ranges. Inspect `search` for all likelihoods, criteria, convergence and iteration counts. `incomplete_search`, `not_converged` and `sparse_cluster` call for a repeat with different settings. A search can include an unconverged candidate.

For each K the start with the highest mean log likelihood supplies the score. At the chosen K, `search["winner"]` is that start’s zero-based index. Before any low-confidence rejection, compare the most probable **physical group** at each start with the winner for every eligible star, including those outside a fitting subset. `restart_agreement` in `search` is the fraction of starts agreeing per star, including the winner (NaN for ineligible stars). `restart_disagreement` is the fraction of eligible stars changing group at each start, by number. Any fraction above 10% flags `initialization_sensitive`. This diagnostic tests initialization at fixed K, without estimating calibrated probabilities or uncertainty in K. Computation scales approximately linearly with the number of starts at comparable iteration counts. With `restarts=1` both diagnostics are `None`.

[Du et al. (2020), classification 1](https://arxiv.org/abs/2002.04182) motivates the default grouping. At mean ε ≥ `cold_cut=0.85` assign `cold_disk`. Down to `warm_cut=0.5` inclusive assign `warm_disk`. Other centres with normalized energy ≤ `energy_cut=−0.75` give `bulge`, the rest `halo`. Optionally set e.g. `counter_cut=-0.5` to separate centres at or below that threshold into `counter_disk`. **Sum the probabilities** of all Gaussians in each group before choosing the most probable group. A group can have zero mass. `model["groups"]` maps each statistical cluster to a column of `names`.

## Read the result and reuse existing measurements

- `parts.ids` are unique integers. `parts.labels` index `parts.names` or equal −1. `parts.statuses` decodes `status` into classified, invalid features, zero weight, low probability, no external proposal or ratio limit. `cluster_labels` and `cluster_probabilities` refer only to Gaussian indices. Never align clusters by their numeric index across fits.
- `probabilities` has shape (N, C). A zero row has no proposal. `assigned_probability` refers to the proposed hard label, which can be a randomized choice for the mirrors. `entropy` is the unnormalized categorical entropy in nats. With `min_probability` above zero, hard labels below that threshold abstain. `masses()` puts their mass in `unclassified`. `masses(soft=True)` retains their proposed probabilities and counts only zero rows as unclassified. Both always sum physical stellar masses in Msol. Neither conditional probabilities nor entropy capture uncertainty in the potential or model choice.
- `parts.particle_array(sim)` is a detached dimensionless integer array matched by stellar ID. −2 denotes a different family or an unmeasured row. Pass a name for probabilities, with NaN outside the targets. The `unclassified` probability denotes no proposal. `mask` and `select` use hard labels unless a positive `probability` threshold is supplied. Use only views of the same observation and ID namespace. No global derived array is installed.
- Measurements of a selected live view use **the live frame**. A centre, rest velocity or normal passed only to `StellarKinematics` leaves the snapshot untouched. Apply a common transformation to the complete graph, including the gravity source, to measure aligned cylindrical profiles. The following example assumes centred physical kpc positions, rest velocities, the z direction along the reference spin, and stored stellar `age` and `metals` fields.

```python
from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline, ValueCodec
from pynbodyext.filters import StellarComponent

kin = p.StellarKinematics(axis=(0, 0, 1))
plan = p.StellarDecomposition(
    source=kin, weight="mass", min_probability=0.65, seed=13,
    model_options={"counter_cut": -0.5, "restarts": 2},
)
cut = StellarComponent("cold_disk", source=plan)
bins = Bin1D("rxy", edges=[0, 2, 4, 8, 16])
graph = Pipeline({
    "members": plan,
    "mass": p.ParamSum("mass").filter(cut),
    "shape": p.InertiaTensor().filter(cut),
    "density": p.VolumeDensity("4 kpc").filter(cut),
    "spin": p.SpinProfile([0, 0, 1], component=cut, bins=bins),
    "modes": p.FourierModes(bins, modes=(2,), pattern_speed=False).filter(cut),
})
out = graph(sim)
disk = out["members"].select(sim, "cold_disk")
if len(disk):
    profile = bins(disk)
    age, metals = profile["age.mean@mass"], profile["metals.mean@mass"]
replay = CalculatorBase.from_key(graph.signature_key)
codec = ValueCodec(portable_only=True)
restored = codec.decode(codec.encode(out["members"]))
alternate = restored.features.decompose("gmm", seed=5, counter_cut=-0.5)
check = p.compare_components(restored, alternate)
```

Check the selection size before applying estimators that require nonempty data. The graph shares upstream computations. For a persistent record use the existing result store or study. For a JSON round trip, encode before writing and decode after reading, as in the [example](../examples/stellar_decomposition.py).

To implement an independent decision, use `f.with_membership(names, P, rule="my-rule-v1")`. Supply a real nonnegative matrix in measured order, with each row summing to one or zero and invalid rows set to zero. The result uses the largest entry, breaking ties by column order. To rerun the decision from a recipe, implement `process(value)` in a declarative `PostprocessorBase`, return `value.with_membership(...)` and include all parameters in the recipe. A stored rule string alone carries no executable code.

## Diagnose difficult galaxies

Check `f.warnings`, `parts.warnings` and the denominators behind them. On valid stars, mass-weighted flags screen for global |A₂| > 0.2, more than 10% with ε < −0.5, more than 20% with jp/jc > 0.5, more than 20% with radial kinetic fraction > 0.5 and more than 2% with |ε| > 1.01. `force_scatter_p90` and `vertical_force_p90` use the 90th percentile over matched stellar radii of the ring RMS in-plane residual and normal acceleration relative to mean inward acceleration. Values above 0.1 trigger warnings. These heuristic flags require sensitivity tests.

- **Opposite disks or weak spin.** `poles` uses the mass-weighted dyadic product of unit orbital poles of bound stars, excluding radial and zero-mass rows. Inspect its coverage, descending eigenvalues and 30-degree fractions. A repeated largest eigenvalue has no unique axis. The principal direction has only a display sign. `opposed_poles` requires at least 20% in each cap. Compare both directions with `poles` or a counter-rotating Gaussian group. An isotropic system can have substantial retrograde mass.
- **Bars and eccentric orbits.** Global A₂ can miss a local bar or respond to an elongated distribution. Inspect radial m=2 amplitudes and phases, force residuals and orbit diagnostics. For example, `f.orbits(f.ids[f.valid][:8], dt=0.5, steps=4096, method="dop853").frequency_map()` integrates in the stored field with steps in Myr. Use the [orbit checks](orbits.md) before interpreting frequencies. Inspect the track’s `max_relative_error` and repeat with tighter tolerances. The default fixed leapfrog step must resolve the fastest pericentre passage. Halve the step and double the number of steps for a convergence check. For a rotating model supply an independently measured pattern speed in a compatible z frame, and compare windows, drift and frequencies. A frozen field cannot trace a changing bar. A Gaussian has no orbital-family interpretation. See [Silva-Castro et al. (2026)](https://doi.org/10.1093/mnras/stag1734).
- **Tilt and model sensitivity.** Check the radial spin profile, vary the normal, compare aperture and force resolution, and repeat fits with different seeds, bin sizes, counts and weights. `compare_components` counts differences within a single epoch as reclassification. Equality of K does not establish stable membership.

### Local second harmonics

An outer disk can dilute a strong inner pattern. `f.m2_profiles` uses the same harmonic sums as `FourierModes`, with 16 and 32 equal-width annuli from zero to twice the valid stellar three-dimensional half-mass radius. The latter is the first radius reaching half the mass. The outer edge is included. Other shared edges go to the outer neighbour. Angles use the `AlignVec` plane. Only positive-mass, valid stars off the axis contribute. A ring needs at least 100 stars with effective count (Σm)²/Σm² ≥ 50. Unsupported amplitudes and angles are NaN.

At least three consecutive supported rings are needed for a resolved grid. Fewer than 300 eligible stars in the aperture or a zero half-mass radius give an empty tuple. If there are valid stars but either grid lacks support, check `m2_underresolved`. The peak-centred test uses at least three adjoining rings with |A₂| ≥ 0.2 and orientations within 10° of the peak modulo 180°. A detection on either grid sets `coherent_m2`. Disagreement between two resolved grids sets `m2_grid_sensitive`. These are diagnostics only. The estimated outer edge depends on the radial range, sample and thresholds. Tidal and spiral patterns can also pass.

```python
for rings in f.m2_profiles:
    baseline = rings["coherence"]
    tighter = p.bar_structure(rings, min_amplitude=0.3, phase_tolerance_deg=5, min_bins=3)
    print(len(rings["count"]), rings["resolved"], baseline["detected"], tighter["detected"])
```

For a different sample or aperture, share one alignment across all ring plans inside a `Pipeline`. Successive standalone properties with their own rotations can accumulate transformations. Use the saved edges and the same physical frame for comparisons. Rebuilding an edge from rounded values or applying another rotation can reassign stars on the boundary.

## Follow a branch

```python
# early and late are measured StellarComponents from snapshots 8 and 9
times = {8: 5.0, 9: 5.2}
h = p.component_history({8: early, 9: late}, times_gyr=times)
step = h.intervals[0]
if step is not None:
    candidates = step.ids_for("candidate")
    if step.restart_agreement is not None:
        unanimous = step.ids_for("candidate", min_agreement=1.0)
    refits = step.mass_after_by_state[step.states.index("reclassified")]
# For a registered branch already in the analysis frame
table = tree.study(calculations={"parts": plan}).run()
table.save("stellar-study.json")
history = p.component_history(table, "parts", times_gyr=branch_times)
```

Use `scale_factors` as well when the formation field is a scale factor. Follow one ID namespace and the same conventions throughout a branch. `None` breaks a timeline, `max_snapshot_gap` limits cadence and `refs` preserves pinned study receipts. The hard and expected mass columns follow the union of names, ending in `unclassified`. A component outside an estimator's vocabulary has zero allocated mass. Missing epochs are NaN. Compare like definitions before interpreting changes. `epoch_info` preserves each fit’s settings, axis, energy scale and warnings. Store the complete history using `codec.encode(h)` and restore it with `codec.decode(...)`. Keep the source results to refit the stars.

For every interval the row sums of `mass_before` plus `missing_mass` recover the earlier hard masses. The column sums of `mass_after` plus `birth_mass` and `entered_mass` recover the later ones. Each shared star carries its mass at that endpoint. A birth requires an earlier absence and a measured formation coordinate in (earlier, later]. Single-precision dates are compared to clocks rounded in their stored units. An undated or older entrant can cross a selection boundary. Absence says nothing about destruction. Check the same ID across the whole measured history, including returns after gaps. A date later than its first observation or conflicting dates for one ID invalidate the history. A time and a scale factor must imply the same observed birth interval.

`states` indexes `count_by_state`, `mass_before_by_state` and `mass_after_by_state`. Shared IDs with either endpoint rejected are `unclassified`. Equal classified names are `stable`. Apply the earlier Gaussian, signed cut or cone classifier to the later normalized coordinates. A changed label that this frozen decision keeps at its old value is `reclassified`. If the frozen decision agrees with the new label it is a `candidate`. Phase, field, aperture and energy normalization can still explain the change. A third decision, different methods or a tilt above `max_axis_tilt=30` degrees leave the change `ambiguous`. For sample-dependent or external rules only unchanged feature coordinates identify a pure relabeling. Supply independent verification through `confirmed_transfers={(8, 9): ids}` for eligible changes. Labels alone never confirm transport.

Before comparing snapshots, replay the saved fixed decisions on the measured rows that received proposals. A mismatch in physical probabilities, cluster responsibilities or the most probable labels invalidates the comparison. This check does not rerun model selection. When both endpoints compared multiple mixture starts, `step.restart_agreement` gives the smaller agreement per shared star (NaN when either endpoint is ineligible). Otherwise it is `None`. `ids_for(..., min_agreement=1)` asks for unanimous physical labels across starts within each epoch, leaving the complete budget intact. `epoch_info` also keeps the winning index and per-start disagreement. Agreement tests sensitivity to initialization alone.

Statistical alignment maximizes one-to-one shared hard-cluster mass using the smaller endpoint mass per ID. `cluster_match` gives −1 for no partner. `cluster_ambiguous` flags a match without a strict majority on both sides, including many splits, ties and mergers. Inspect `cluster_overlap` separately from physical names.

## Reproduce the checks

```sh
uv run --no-sync python examples/stellar_decomposition.py
uv run --no-sync python -m pytest -q tests/test_stellar_features.py tests/test_stellar_estimators.py tests/test_stellar_history.py tests/test_stellar_workflow.py
uv run --no-sync python benchmarks/compare/stellar_decomposition.py --particles 20000 --repeats 3 --auto
```

The benchmark uses an analytic monopole, independently prescribed angular momenta, a centred EM comparison and hard and expected mass conservation. Check both the numerical residuals and the measured time and memory. Timings and the number of Gaussians depend on the sample. Increasing particle count cannot cure a biased force model.
