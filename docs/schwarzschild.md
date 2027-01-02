# Schwarzschild orbit superposition in a fixed potential

[简体中文](schwarzschild.zh-CN.md) · [Example](../examples/schwarzschild.py) · [Cost and controls](schwarzschild_performance.md) · [Decision](adr/0085-orbit-superposition.md)

Given a potential and a tracer population, which nonnegative mixtures of orbits reproduce the data? Integrate once. Use the time spent in each cell to build the columns of a linear model. Change the projection, tracer response or weight assumptions downstream.

**A fit is conditional on the field, the sampled orbits and the data model.** Even a perfect fit may permit different orbit populations. To claim gravitational self-consistency also check the density and field of every gravitating component, iterating when necessary. Stability requires separate live evolution tests with suitable particle numbers, force resolution and integration controls.

## First fit

This small consistency check asks a four-channel line-of-sight velocity distribution (LOSVD) to separate two opposite launches. The supplied per-orbit masses are 3 and 1 solar masses. A photometric sum alone can miss the direction of rotation.

```python
from pynbodyext import properties as p, viz
from pynbodyext.analysis import schwarzschild as sc

field = p.fit_potential([[1, 0, 0]], [1e10], scale_radius=1, nmax=0, lmax=0)
starts = sc.orbit_starts([[1, 0, 0], [1, 0, 0]], [[0, 90, 0], [0, -90, 0]])
lib = sc.build_library(field, starts, dt=0.25, steps=2048, method="yoshida4")
camera = viz.Camera([0, 0, 0], [0, 0.8, 0.6], 6, 6, 16)
view = lib.project(camera, velocity_edges=[-200, -40, 0, 40, 200])
target = view.predict([3., 1.])
fit = lib.fit(view.constraint("losvd", target), total_mass=4.)
print(fit.weights, fit.chi2, fit.diagnostics["rank"])
grid = viz.orbit_panels(target, view.predict(fit))
```

Use `uv run --no-sync python examples/schwarzschild.py --output .cache/rings --convergence` for an independent target with analytic phases. Choose a fresh directory. Open `fit.png`, `families.png`, `distribution.png` and `sensitivity.png`. The optional convergence run tests the time baseline, sampling, and number of launch radii. The [report](schwarzschild_performance.md) explains the results and reproduction settings.

## Choose one frame and one field

Use the [orbit guide](orbits.md) to unwrap around the centre, subtract bulk velocity, orient the axes and fit all gravitating components. Keep centre, velocity subtraction, coordinate transforms and selection with the experiment. All lengths are physical kpc, times Myr, speeds km/s and specific energies (km/s)². Supply unit-bearing arrays where possible. Bare values already use these units.

- Use `PotentialExpansion` for a spherical, axisymmetric or triaxial fit. `CylindricalExpansion` handles a finite disc grid. Add compatible models before integrating. Verify forces, numerical resolution and the domain of every component, especially at the centre and apocentres.
- Pass the same [fixed particle field](orbits.md) to both steps. `particle_field` and `direct_field` identify their ordered physical source arrays, gravitational constant and effective solver settings. The library keeps a digest, without the source arrays. A supplied `field_id` contributes to that digest. Converted values must agree exactly, including the last floating-point bit. Regenerate earlier launches stored under an anonymous particle callback. For FMM use `block_size=1` to hold each target expansion centre fixed when changing tracer batches.
- A custom callback takes an array `(n, 3)` in figure coordinates and returns potential `(n,)` and acceleration `(n, 3)` in (km/s)² and (km/s)²/kpc. Give `start_space` and `build_library` the same versioned `field_id` including parameters. Otherwise only the qualified callback name and measured outputs enter the identity. A callback's hidden state cannot be reconstructed.
- A single angular velocity applies to the whole field. Positive `pattern_speed` rotates about +z, in km/s/kpc. At epoch $t$, the angle is $\theta(t)=\theta_0+\Omega_p t$ after converting angular frequency to inverse Myr. `phase` is $\theta_0$ in radians at time zero. `start` can be nonzero.

The engine integrates inertial positions $x$ and velocities $v$. For an observation at one orientation the library stores $q=R_z(-\theta)x$ and $u=R_z(-\theta)v$. The rotating derivative is $\dot q=u-\Omega_p\hat z\times q$. Only $u$ belongs in the LOS moments. In a static field monitor energy. In a rotating field monitor

$$
E_J=\Phi(q)+|u|^2/2-\Omega_p L_z
    =\Phi(q)-\Omega_p^2 R^2/2+|\dot q|^2/2 .
$$

Here $L_z=(q\times u)_z$ is specific angular momentum in kpc km/s. It can vary along a non-axisymmetric orbit. A spatial mirror can require nontrivial velocity changes. In particular, reversing inertial velocities generally changes $E_J$. Every requested launch is integrated explicitly.

## Choose the starts

**From a simulation.** For already centred stars use `sc.orbit_starts(sim.star, count=1000, seed=7)`. Select physical stars and remove wind tracers first. This is uniform sampling of rows. Use `replace=True` for repeated draws, `id_field=None` only for snapshots without identifiers, or supply arrays and integer `ids=`. Add `tags={"age": age, "metallicity": z}` in input order, with nonnegative age in Gyr and linear abundance. Each tag is constant along that orbit. No stellar population is inferred from spectra.

A [StellarFeatures or StellarComponents](stellar_decomposition.md) result supplies its selected positions, velocities, IDs and frame provenance. Its axis is metadata. The orbital z-axis remains the field's z-axis. Transform the field and stars together. The first-stage classification and particle masses stay untouched. A fitted weight is the mass assigned to a basis function of a discrete distribution, even if a particle supplied the initial conditions.

**Without a six-dimensional catalogue.** Specify figure-frame sites and energy levels. The following illustrates the rotating convention on the simple spherical field above. Supply your own barred expansion for a non-axisymmetric experiment.

```python
sites = [[1., 0., 0.1], [2., 0., 0.1]]
bar_starts = sc.start_space(field, sites, [-6000., -4000.], lz=[30., 55.],
                            pattern_speed=20., phase=0.3, start=5.,
                            dither=4, jitter=0.01, seed=7)
bar_library = sc.build_library(field, bar_starts, dt=0.125, steps=2048,
                               method="yoshida4", classify=True)
print(bar_library.invariant, bar_library.status_counts)
```

The sampler solves for the speed on the energy or Jacobi surface. With `lz` supply initial inertial $L_z$ and optionally `angle` from outward radial motion toward +z. Otherwise it draws a uniform meridional angle. Without `lz` it draws an isotropic direction in rotating velocity space or uses `direction`. Coordinates broadcast row by row. Build products of grids explicitly. Forbidden sites raise an error.

`dither` groups nearby starts. `jitter` in kpc perturbs each coordinate before the speed is recomputed. With prescribed position and direction, zero jitter can repeat the same start. `azimuths>1` requires verified axisymmetric coefficients. `parent` records input rows. `duplicate_of` points to the first identical phase point, and `duplicates="error"` rejects duplicates. For equal mass per member within a group use `groups="parent"` in the fit. A rejected member excludes that entire bundle. Duplicating a column can otherwise change a smoothness preference.

## Measure and check the library

`build_library` accepts the existing integration options, including negative timesteps, output `stride`, leapfrog, fourth-order Yoshida and adaptive DOP853. It can also reduce an existing `OrbitTrack`, optionally with matching `OrbitStarts` to preserve IDs and tags. In a calculator graph the track can be shared.

The library records the request in `requested_backend` and the evaluator used for integration in `backend`. Inspect `component_backends` for the ordered choices in a mixed potential. A NumPy field prepared in advance accepts `auto` or `numpy`. A conflicting explicit request fails before integration. Callbacks report `external`. A supplied track retains its recorded evaluator, or reports `track` when that evidence is unavailable. The choices describe the original calculation on a cache hit.

DOP853 controls error jointly within an integration batch. The library records the exclusive ends of the final groups after failure isolation in `adaptive_batch_stops`. Use the same grouping for numerical replay. Independent workers may process those groups concurrently.

```python
from pynbodyext.calculate import Pipeline

expansion = p.PotentialExpansion(1., nmax=0, lmax=0)
track = p.OrbitIntegration([1, 0, 0], [0, 90, 0], dt=0.25, steps=2048, source=expansion)
graph = Pipeline({
    "field": expansion, "track": track,
    "frequencies": p.OrbitFrequencies(n_terms=2, classify=True, source=track),
    "library": p.OrbitOccupations(max_samples=512, source=track),
})
products = graph(sim)
```

The graph assumes a centred `sim` with nonzero mass. Use `products["library"]` with the same projection and fitting methods. Here the independent `OrbitFrequencies` result holds the detailed frequency evidence. Pass `classify=True` to the reduction for compact evidence on the library itself. The direct batch path avoids caching the entire track in a graph.

- Inspect `integration`, `time`, `duration`, `accepted_steps`, `min_step`, `max_step` and `force_evaluations`. The adaptive solver controls errors across one batch. Its internal step count is shared by those orbits. The occupation clock is the saved output grid.
- `energy` and `jacobi` are initial values. Inspect `max_absolute_error` as well as `max_relative_error`. A near-zero invariant and a change of potential zero affect relative errors. By default undefined drift or relative drift above $10^{-3}$ excludes the column. `max_drift=None` disables this fit cut. Family analysis still checks conservation.
- `cycles` estimates oscillations from half-crossings of the midrange per figure coordinate. `effective_cycles` takes the maximum. A fast axis can conceal a much slower one. `min_cycles` rejects short baselines. `escape_radius` flags an excursion beyond a chosen kpc radius at a saved time. This cut alone cannot establish escape to infinity.
- Inspect `status_counts`, `reason`, `valid`, minimum, mean and maximum radius. A domain exit, nonfinite trajectory or adaptive failure can invalidate one column while the remaining batch is retried. Unexpected field errors propagate. Invalid columns retain their indices and must have zero mass.
- With `classify=True` and at least 32 samples the existing frequency map seeks two lines per window. Examine `omega`, `diffusion_by_axis`, `possible_line_switch`, `circulation` and `circulation_axis`. The labels `tube`, `box` and `x1-related` are candidates. Keep `unclassified` in the budget. Short or ambiguous tracks, or disabling classification, can leave every column unclassified.

Trapezoidal node weights use the actual intervals, including the two end half-intervals, normalized by elapsed time. By default, above 256 nodes, each orbit retains one randomly selected node in each equal-probability stratum with equal weight. `seed` controls the draws. Use `max_samples=None` to retain every output node. In both cases diagnostics use the full saved clock. Test smaller integration steps, denser output, longer times, more retained nodes, different seeds and new starts separately.

## Build observables and constraints

Each contribution matrix has rows in C order and one column per input orbit. Coefficients multiply masses in `Msol`. `matrix("F")` returns CSC. For a luminosity block, supply a positive scalar or vector `mass_to_light` in solar masses per unit light. The default light unit `"1"` is a declared relative scale, for example a chosen solar band. Use `light_unit="W"` for powers in watts. Do not mix arbitrary photometric zero points. Separate blocks can use different filters or mass-to-light ratios on the same mass solution.

```python
import numpy as np
from pynbodyext.calculate import Bin1D

edges = np.linspace(-3, 3, 9)
grid3d = Bin1D("x", edges=edges) @ Bin1D("y", edges=edges) @ Bin1D("z", edges=edges)
cells = lib.intrinsic(grid3d)
reference = cells.predict([3., 1.])
light = lib.project(camera, mass_to_light=[2., 4.], psf=[[1, 2, 1]])
observed = light.predict([3., 1.])
data = [
    cells.constraint("density", reference, error=0.1),
    light.constraint("F", observed, error=0.01),
    light.constraint("Fv", observed, error=1.),
    light.constraint("Fv2", observed, error=100.),
]
joint = lib.fit(*data, total_mass=4.)
assert np.isclose(light.predict(joint).budget["total"], 1.75)
```

This second check uses synthetic raw targets. For independent targets use `cells.observe(sim.star)` or `view.observe(position, velocity, weight)`. Supply actual linear luminosities to a light block. A constant M/L can be applied to snapshot masses automatically. With varying orbit M/L, independent luminosities are required. Coordinates must already be in the figure axes, or specify `epoch` for inertial positions and velocities. An array target can come directly from another measurement with matching conventions.

| Block | Signals | Geometry |
| --- | --- | --- |
| `lib.intrinsic(grid)` | `F`, `density`, `Fvx`, `Fvx2`, `Fvxvy` and other Cartesian components | Fixed unscoped x, y, z bins, or three arrays of edges in kpc. Axis order is x, y, z. |
| `lib.project(camera)` | `F`, `brightness`, `Fv`, `Fv2`, optional `losvd` | Orthographic camera in the figure frame. Image order is y, x. The velocity channel is last. Positive LOS speed is along the normal, minus `systemic_velocity`. |
| Either | `Fage`, `Fmetallicity` if supplied | Extensive tracer sums. The prediction divides by `F` for physical means. |

`F` is the integrated mass or light in the cell. `density` and `brightness` divide it by cell volume or detector area. Set `moments=False` to omit velocity moments. Velocity bins integrate weight over each interval and include the final right edge. The camera includes its lower faces and excludes upper faces. With a PSF, each raw image and each LOSVD channel is convolved using the [projected kinematics](../pynbodyext/kernels/kinematics.py) stencil. Supply an odd, finite, nonnegative image kernel. Allow a guard region for incoming light before selecting the fitted aperture.

**No renormalization after cuts.** Per valid column, `inside + outside = 1` and `coverage + psf_loss = inside` up to roundoff. The integral of the histogram before the M/L factor is `coverage - velocity_loss`. A completely unseen orbit can carry weight under a global mass constraint. `prediction.budget` is in the output mass or light units. `view.family_budget(fit, mask=...)` reports fractions relative to detected weight in the selected cells. Compare this quantity with `fit.family_fractions` for the entire mass solution.

## Treat errors and nonlinearity explicitly

For cell weight $F$, mean $V$ and central dispersion $\sigma$, fit linear rows $F$, $FV$ and $F(V^2+\sigma^2)$ or use the full LOSVD. Derive $V$, $\sigma$, $V/\sigma$ and rms speed only after superposition. `prediction.kinematics([1., 2.])` evaluates the existing aperture statistics. Empty cells have undefined intensive fields. Inspect `dispersion_resolved` when subtracting nearly equal raw second moments. A variance within 64 machine epsilons of the raw second moment's scale is reported as unresolved with zero numerical width. Both pixel and aperture ratios are withheld when random energy is below this relative resolution. For cold streams with large velocity offsets, subtract a sensible systemic velocity **before** accumulation.

- `block.constraint(field, target, error=..., mask=...)` accepts a scalar standard deviation, a map or one error per selected row. A boolean True selects a cell. `covariance=` accepts a symmetric positive definite matrix in selected row order. Use the square of the row unit. Cross-block correlations need one jointly assembled `OrbitConstraint`.
- For **true moment** estimates use `view.kinematic_constraint(F, V, sigma, C, mask=keep, convention="moments")`. Use positive flux and dispersion and a full covariance in field-major order, all selected $F$, then all $V$, then all $\sigma$. Express it numerically in the chosen flux units and km/s. `raw_moments` propagates the covariance to first order as $J C J^T$ with the following per-cell derivatives.

$$
J_i=\begin{pmatrix}
1&0&0\\
V&F&0\\
V^2+\sigma^2&2FV&2F\sigma
\end{pmatrix}.
$$

The linearized likelihood can be poor at low signal or near zero dispersion. A Gaussian-fit parameter pair or a normalized Gauss–Hermite coefficient is not generally a raw moment. Fit a separately calibrated linear response if needed. Do not double count flux, integrated channels and moments of the same noisy photons as independent data.

## Weights and identifiability

The objective is $\|L^{-1}(Aw-b)\|^2+\lambda\|P(w-p)\|^2$ with $w\ge0$, $Ew=d$ and $LL^T=C$. The default soft scale is one in each row's numerical unit. Without a justified error model `chi2` is only a discrepancy. `fit.penalty` and `fit.objective` report the scaled penalty and full objective separately. For projected and SLSQP fits inspect [the stopping check](schwarzschild_performance.md#check-the-optimization-separately-from-the-fit) in `fit.solver_check`, especially when the error scales differ greatly.

| Choice | Contract |
| --- | --- |
| Exact requirements | `hard=True` for a block, `total_mass=` for all orbits or `block.total(value)` for the block's tracer. `block.total(value, error=s)` is soft. A hard row has no statistical error. |
| Solvers | `auto` uses dense NNLS for small materialized soft systems, a sparse projected iteration for larger ones or one strictly positive total, and feasibility plus SLSQP for general hard equations. An incompatible nonnegative system raises `InfeasibleConstraints`. Numerical failure is separate. Large soft residuals remain visible. |
| Custom rows and solvers | `sc.OrbitConstraint(A, b, name="...", unit="...")` accepts dense, sparse or linear operators. Include `library_signature`, `valid` and an operator `source_signature` for custom columns. A solver callable and versioned `solver_id` receive a `WeightProblem` and return one mass per independent bundle. Hard rows and signs are checked. |
| Regularization | Set `regularization=` to $\lambda$. The default $P$ is identity and $p=0$. Supply `prior=` in solar masses and `penalty=sc.smoothness(pairs, n)` for explicit neighbour differences, or a custom matrix. Penalties operate on the original mass columns. Scale the strength to the units, errors and sampling density. |

A one-row example exposes exact freedom that regularization can hide.

```python
c = sc.OrbitConstraint([[1, 0, 0]], [1.], name="inner")
first = sc.fit_weights(c, total_mass=4.)
alt = sc.fit_weights(c, total_mass=4., regularization=0.5, prior=[1., 3., 0.])
span = sc.fraction_bounds([False, True, False], c, total_mass=4.)
print(first.diagnostics["nullity"], span.lower, span.upper)
```

The inner orbit has mass 1 and the other two share mass 3. Nullity is one and the second orbit can hold between 0 and 75% of the total. The prior favours one endpoint. `fraction_bounds` solves two linear programs and returns witness weights. Pass a candidate label with `library=lib`, or an original-column boolean mask. `tolerance` bounds each Cholesky-whitened soft residual separately. This box depends on row order. It has no automatic confidence level and imposes no regularization cost.

Inspect `fit.residuals` and `fit.residual_map(name)`, then `fit.diagnostics`. The row-normalized SVD includes exact data and excludes the penalty. Null vectors and near-parallel or antiparallel columns refer to independent bundles before imposing positivity. `uncovered` and `weak` refer to the soft data. Large or streamed designs use dimensional bounds as detailed in the [cost guide](schwarzschild_performance.md). Positive weights, effective count and residual alone do not establish uniqueness.

Use `fit.score(*held_out)` on independent soft observations. `sc.compare_fits(*fits, validation=[held_out_block])` stores these scores on common columns. With a different library, remeasure each validation matrix and score separately. Compare costs only at fixed data, masks and errors. `compare_fits` withholds index-wise mass distances between different libraries. `view.compare(other, field="losvd")` instead checks identical starts and geometry and reports per-orbit total variation including losses. Compare new launch grids through predictions on the same detector.

## Reuse and interpretation

- `fit.distribution(radius_edges, circularity_edges)` retains outside and unresolved totals. The default bounded proxy is $\langle L_z\rangle/(\sqrt{\langle r^2\rangle}\sqrt{\langle v^2\rangle})$ in figure axes using inertial velocities. `coordinate="epsilon"` uses $\langle L_z\rangle/J_c(E)$ only for a static, directly supplied `PotentialModel` with a unique stable circular reference from the azimuthally averaged field. In triaxial fields use this as a reference only. It adds no integral of motion. A track alone or a rotating field gives no such reference.
- `lib.replay(fit)` expands positive mass into retained quadrature points. `inertial=True` restores each original epoch's orientation, which smears a rotating pattern if combined into one image. `lib.resample(fit, n, seed=7).snapshot()` draws equal-mass synthetic stars by fitted mass and residence time. Source IDs are provenance only. The new stars have no assigned persistent IDs.
- Use `viz.orbit_panels`, `viz.orbit_family_panels`, `viz.orbit_distribution` and `viz.orbit_sensitivity`. `model.difference(target)` preserves signed maps. `model.observation()` exposes the existing image and panel interfaces. `kinematic_mask` affects display only.
- Use `.save(new_path)` and `type(product).load(path)` for starts, libraries, contributions, maps, fits, comparisons, samples and materialized constraints. Libraries and contribution matrices can write directly via `path=` and reopen with `lazy=True`. Rebuild a streamed constraint from its source file and target. Treat detached arrays as read-only. Preserve field parameters, priors, masks and custom code with the run. Physical samples, units, controls, column order, response, data and solver settings contribute to the corresponding signatures. Never use a path alone as a cache key.

## Why these choices

[Schwarzschild (1979)](https://doi.org/10.1086/157282) motivates the time-weighted basis. [Vasiliev & Athanassoula (2015)](https://arxiv.org/abs/1505.03148) connect rotating figures, orbit sampling and live stability checks. [Vasiliev & Valluri's review](https://arxiv.org/abs/1909.03119) and [implementation study](https://arxiv.org/abs/1912.04288) motivate separating orbit generation, detector response and constrained fitting. The present calculation holds the potential, viewing geometry and pattern speed fixed for each experiment.

[Thater et al. (2022)](https://arxiv.org/abs/2205.04165) demonstrate the need to check velocity transformations when exploiting symmetry. [Tikhonenko et al. (2026)](https://arxiv.org/abs/2607.29406) test nearly face-on bars and motivate checking the velocity zero, Jacobi integral and alternative projections. Recovery in one simulated bar does not calibrate an arbitrary potential search.

[Zhu et al. (2018)](https://arxiv.org/abs/1711.06728) and [Rutherford et al. (2026)](https://arxiv.org/abs/2608.14012) motivate retaining radius, circularity, population information and explicit aperture budgets. Match their definitions and weighting before comparing numbers. [Reiter et al. (2025)](https://ucrisportal.univie.ac.at/en/publications/quantifying-biases-in-orbit-superposition-modelling-with-non-para/) show why counter-rotation warrants full velocity-distribution checks.

[Neureiter et al. (2021)](https://arxiv.org/abs/2009.08979) and [Lipka & Thomas (2021)](https://arxiv.org/abs/2104.10168) discuss entropy, prior choices and flexibility. Entropy depends on a reference measure. Here explicit quadratic penalties keep the same sparse linear operations and can be varied against held-out data. [Zhang et al. (2026)](https://arxiv.org/abs/2607.00117) explore accelerated parameter searches and [Khoperskov et al. (2026)](https://arxiv.org/abs/2612.26830) fit spectra directly. Those are separate extensions beyond the fixed-field raw-observable model.
