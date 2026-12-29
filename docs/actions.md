# Actions, angles and guiding centres

[简体中文](actions.zh-CN.md) · [Potential and orbit integration](orbits.md) · [Stellar migration](migration.md) · [Runnable example](../examples/actions_and_migration.py)

## Start from one orbit

```python
import numpy as np
from pynbodyext import properties as p

model = p.isochrone_potential(1e11, 3, vertical_scale=1)
x, v = [5, 0, 1], [30, -115, 40]
a = p.orbital_actions(model, x, v)
g = p.guiding_centre(model, x, v)
assert a.valid[0] and g.valid[0] and a.jphi[0] < 0
print(a.actions, a.angles, a.frequencies)
print(g.guiding_radius, g.epsilon, g.epsilon_local)
```

Give positions and velocities in the same centred inertial chart as the field. Bare vectors use physical kpc and km/s. A snapshot passed as the second argument supplies both vectors with units. A `StellarFeatures` result passed as the first argument already contains both, along with its model, pole and integer IDs. Preserve their row order. The three canonical columns are radial, azimuthal and vertical, even for a single row. Specific actions have units kpc km/s, phases are measured modulo $2\pi$ in radians and frequencies are angular rates in km/s/kpc. Multiply a rate by time in compatible units to advance a phase.

For a snapshot with stellar IDs, share a single kinematic measurement. The automatic potential fit uses the supplied mass distribution. Choose the physical centre, rest velocity, spin aperture and any wind exclusion first. A target-only sample needs an independent mass model.

```python
from pynbodyext.calculate import Pipeline

k = p.StellarKinematics()
plan = Pipeline({
    "targets": k,
    "actions": p.OrbitalActions(source=k, symmetrize=True),
    "circles": p.GuidingCentre(source=k, allow_average=True),
})
# out = plan(sim)
```

These two explicit choices answer different questions. `symmetrize=True` projects the entire field before computing actions and energies. `allow_average=True` retains the actual tracer energy and averages the reference rings. For identical reference energies, construct `model.axisymmetric(pole)` first and use the same aligned phase points for both calls. An even zonal projection of a multipole expansion works about any directed pole. Cylindrical grids require mirrored heights and an aligned pole. Flattened analytic components must also be aligned. The projected field suppresses torques about its axis. Save the original model for torque and orbit studies.

With `field = p.PotentialExpansion(2, nmax=6, lmax=0)`, use `p.OrbitalActions(x, v, source=field)` and `p.GuidingCentre(x, v, source=field)`. A measured `RotationCurve` also works as the latter source. `p.FitOrbitActions(source=integration)` accepts a stored `OrbitIntegration` calculation. Recipe settings, detached result classes and unit-bearing arrays survive portable replay.

## Choose a method

| Choice | Suitable reference | Cost and principal limitations |
| --- | --- | --- |
| `auto` | Spherical isochrone, other spherical, then flattened axisymmetric | Selects the first applicable method below. A fitted flattened field usually needs an approximation. |
| `isochrone` | Common spherical isochrone scale, including a point mass at zero scale | Closed form with no root search. The singular point mass excludes collision orbits. |
| `spherical` | Any covered, static spherical field | Bracket two radial roots and integrate the radial momentum and its derivatives. Independent of the analytic anomaly. |
| `staeckel` | Exact confocal oblate components or a smooth, even axisymmetric field | Two quadratures. For a general field the focal length and failure of separation often dominate the error. |
| `cylindrical` | Additive $\Phi_R(R)+\Phi_z(z)$, commonly a user-supplied force law | Two independent oscillators. A mixed potential defect above $10^{-7}$ rejects the row. |
| `adiabatic` | Thin, weakly coupled excursions with fast vertical motion | Solve vertically at fixed $R$, then radially in the plane with $|L_z|+\gamma J_z$. Returns actions only and keeps the actual signed $J_\phi$. Check sensitivity to `gamma`. |
| `fit_orbit_actions` | Long, resolved regular tubes in a static field | Integration plus two Fourier least-squares fits. Requires phase coverage, a suitable toy and small residuals. |

For external fields use the same vectorized potential and acceleration convention as [orbit integration](orbits.md) in the aligned chart. Declare the symmetry explicitly. The caller is responsible for symmetry and smoothness across the orbit. Probe points can only falsify some wrong declarations. A callable may have an arbitrary potential zero. For a finite-mass model $E\ge0$ is unbound. Neither code path extrapolates a measured grid or follows a rotating perturbation in action space.

The spherical definition is $J_\phi=L_z$, $J_z=L-|L_z|$ and

$$
J_R=\frac1\pi\int_{r_p}^{r_a}\sqrt{2[E-\Phi(r)]-L^2/r^2}\,dr.
$$

For the isochrone with mass parameter $\mu=GM$ and scale $b$, $J_R=\mu/\sqrt{-2E}-(L+\sqrt{L^2+4\mu b})/2$. The implementation rationalizes the inner root and cold action. The radial phase begins at pericentre. The vertical phase uses the upward equator crossing as origin. Planar and circular degeneracies remove the corresponding phase. A polar trajectory has no directed azimuthal derivative. A radial line in a finite core retains the radial phase. Use the per-coordinate masks.

For the [Kuzmin & Kutuzov (1962)](https://eprints.iliauni.edu.ge/8712/) family, let $a\ge b>0$ be the two scales and $\Delta^2=a^2-b^2$. With $x=\Delta\sinh u$, $R=x\cos w$ and $z=\sqrt{x^2+\Delta^2}\sin w$, the product $(x^2+\Delta^2\cos^2 w)\Phi$ is additive. A sum with the same focus retains that property. Integrate $p_u\,du$ and $p_w\,dw$ between turning points. Invert the Jacobian of the two actions with respect to energy and the separation constant to differentiate the Hamilton–Jacobi integral. `radial_bounds` and `eccentricity` refer to $x$ in this chart. Neither is a measured extremum of cylindrical radius. `vertical_limit` is a latitude here and a height for cylindrical motion.

For general fields, [Binney (2012)](https://doi.org/10.1111/j.1365-2966.2012.21757.x) motivates freezing two coordinate cuts through the observation. Estimate $\Delta^2$ from the second derivatives of the potential estimated from forces, probing at least $0.02R$ from the plane. Reject nonpositive, unresolved or inconsistent estimates. A positive `focal_length` in kpc selects a fixed alternative. Sample the turning points and midpoint of each separated coordinate. A coupling can vanish at both endpoints and remain substantial between them. Test all nine rectangles on this three-by-three grid. For each rectangle divide the absolute mixed difference by its own potential span times its maximum metric factor $x^2+\Delta^2\cos^2 w$ (unity in cylindrical coordinates). The largest ratio is `separation_error`. It is independent of the potential zero. The default `max_defect` is 0.1. A tighter limit can disproportionately exclude eccentric or low-momentum orbits. Report the retained fractions by orbital family. A collapsed rectangle cannot test coupling. For a nonzero adiabatic correction each order uses its own vertical action in the centrifugal barrier. Passing this finite test cannot prove integrability. For the adiabatic correction see [Binney & McMillan (2011)](https://arxiv.org/abs/1101.0747). [Sanders & Binney (2016)](https://arxiv.org/abs/1511.08213) compare the regimes of these approximations. Local series such as [Hadden (2024)](https://arxiv.org/abs/2404.16941) are attractive close to a guiding circle. Their domain and small denominators need separate control near resonances. They are outside this implementation.



## Read failures before interpreting changes

* `reason` indexes `reasons`. Use `valid` for action triplets, `frequency_valid` and `angle_valid` for individual components. Failed oscillation estimates are NaN. A measured signed angular momentum can still be available.
* Compare even `order` from 8 to 512 with half that order. The default accepts absolute differences no larger than $10^{-6}(|J_i|+10^{-8}\sum|J|)$. Phase differences wrap at $2\pi$. The derivative and phase checks use $\max(10^{-7},10\,\mathrm{rtol})$ as relative and absolute tolerances respectively. For an analytic expression a zero discrepancy contains no independent information.
* A sine-squared substitution resolves simple turning points. Extreme ratios use logarithmic spacing. The solver integrates force along very short chords to avoid subtracting nearly equal potentials. In a deep core, two force integrals at four and eight nodes check longer chords when the potential difference loses precision. The analytic solver resolves the excess of the transformed radius over the core scale before identifying a circular orbit. `harmonic_limit` flags stable double roots and radial amplitudes below $10^{-6}$ of the local coordinate treated by the limiting Jacobian. In this limit the two estimates compare curvatures. The root search assumes a single connected allowed interval around the observation. Resolve narrow extra wells independently.
* `low_momentum` marks $|L_z|\le0.1\sum|J|$ where a scale can be estimated. At exactly zero in the confocal oblate family the reduced momentum at the focal axis distinguishes crossing between the foci (box) from crossing beyond them (loop). The former reflects the radial coordinate at zero, the latter the latitude at $\pi/2$. `meridional_family` uses 0 for unclassified, 1 for box and 2 for loop. At the separatrix the diagnostic is ill-conditioned. Withhold it when the absolute normalized barrier is below $10^{-9}$. A general prolate approximation rejects zero or numerically unresolved $L_z$.
* [Wright & Binney (2026)](https://arxiv.org/abs/2512.06519) show why a shell-orbit focal length can misplace the inner barrier on eccentric orbits. Here `barrier` removes the azimuthal term and inspects the inner radial cut, including sampled local minima in a general field. Normalize by the sum of the magnitudes of the contributing terms. Reject an approximate low-momentum estimate with `near_transition` ($|\mathrm{barrier}|<0.05$). This is a local warning. It does not construct a global critical-action surface from surfaces of section.
* `near_resonance` tests primitive pairs through total order six using $|m\Omega_R+n\Omega_z|/(|m\Omega_R|+|n\Omega_z|)\le0.01$. Check missing frequencies separately. Inspect the candidate angle combination over many periods before suggesting trapping. A persistent libration needs a resonant treatment such as [Binney (2016)](https://arxiv.org/abs/1608.01633).

## Check a stationary orbit independently

```python
track = model.integrate(x, v, dt=1, steps=4096, method="yoshida4")
scan = p.scan_focal_lengths(model, track, [.5, 1, 2, 4])
fit = p.fit_orbit_actions(track, max_order=6, spectrum=True)
print(scan.choice, scan.valid, scan.coverage)
print([fit.reasons[i] for i in fit.reason])
```

Use the same aligned, nonrotating field throughout. The scan compares the automatic rule with fixed candidates using $\sqrt{\mathrm{var}(J_R)+\mathrm{var}(J_z)}$ divided by training RMS radius times RMS speed. `choice` is the training winner (0 for automatic, −1 for none). Validation on the second half can veto a choice. Check energy consistency, $L_z$ drift, radial minima, upward plane crossings and coverage in both halves. Lowering `min_coverage` can bias the comparison toward easy phases. Stability alone cannot measure bias.

Following [Sanders & Binney (2014)](https://arxiv.org/abs/1401.3600), use toy angles and fit cosine corrections to both toy actions and sine corrections to the unwrapped phases. Use one member of each $\pm\mathbf n$ pair, even vertical order, and no azimuthal harmonic. `coefficients` multiply $\mathbf n\cos(\mathbf n\cdot\boldsymbol\theta_\mathrm{toy})$ in the toy actions. The default toy is an oscillator with orbit-specific virial scales. Supply `toy=` a spherical or exact confocal model for another canonical chart. An inappropriate toy can cross its escape limit. Inspect energy and momentum spans, phase coverage and steps, condition number and both RMS residuals. Increase order only with adequate sampling. A short cadence can still alias very fast pericentre passages. Vary both duration and cadence and compare `fit.spectrum` from the [frequency map](orbits.md). Peaks can be harmonics or combinations.

An alternative is to iterate on invariant tori and interpolate between them. [Binney, Wright & Vasiliev (2026 revision)](https://arxiv.org/abs/2512.06512) discuss improvements for highly eccentric and nearly circular orbits. The fit above estimates frequencies and actions along a sampled orbit. It cannot generate arbitrary phase points given the actions.

## Follow a candidate resonant angle

From the repository root, reuse the track above. Try $\theta_R-2\theta_z$ without assuming this orbit is resonant.

```python
from examples.actions_and_migration import resonant_phase

psi = resonant_phase(model, track, (1, 0, -2))
print("Phase range (rad)", np.ptp(np.asarray(psi), axis=0))
```

The [example function](../examples/actions_and_migration.py) measures angles in a frozen axisymmetric reference. Use the same centre and axes as the integration. For an integer triple $(l,m,n)$ it unwraps $l\theta_R + m(\theta_\phi-\phi_p) + n\theta_z$ along time. The pattern phase $\phi_p(t)$ uses the recorded initial phase and rigid pattern speed. A missing required angle or a conservative phase-step bound of at least $\pi$ yields NaN for that orbit. Zero-coefficient components can be degenerate. Approximate coordinates can still miss rapid excursions between samples. Shorten the output interval and extend the baseline to look for repeated libration or circulation, as discussed by [Zozulia (2026)](https://doi.org/10.1016/j.ascom.2026.101163). A Kepler ellipse can also maintain a fixed apsidal direction. A small angular range alone cannot establish capture. The pendulum approximation has additional limitations near circularity, see [Binney (2020)](https://doi.org/10.1093/mnras/staa092).

## Solve for a guiding radius

Invert $J_c(R_g)=R_g v_c(R_g)=|L_z|$ on a unique stable branch. The radius is nonnegative for both senses of rotation. `omega` is signed. `hits` counts branch intersections, including unstable runs. Reversals, plateaus, zero speeds, disconnected bins and missing knots cannot be joined by sorting. Inspect `kappa` and `reason`. No solution is assigned at zero momentum or below `min_lz`. For a supplied speed curve, require positive increasing `radius`, nonnegative `v_circ` and optionally matching `r_min` and `r_max` boundaries. Use NaN at unsupported speeds.

| Field | Interpretation |
| --- | --- |
| `epsilon` | $L_z/J_c(E)$ at equal specific energy. Requires the tracer potential and a unique stable circular-energy match. |
| `epsilon_local` | $L_z/[R v_c(R)]$. Available from a speed curve. It can exceed unity and does not test escape. |
| `offset` | Instantaneous signed $R-R_g$. |
| `epicycle_amplitude` | $\sqrt{(R-R_g)^2+(v_R/\kappa)^2}$. Check `epicycle_fraction` before adopting the linear regime. |

The three masks `valid`, `circularity_valid` and `local_valid` address different measurements. A clear equal-energy match does not guarantee a resolved guiding radius. In a finite core the momentum curve may resolve a guiding radius even when circular energies round to the same value. Use the [stellar decomposition guide](stellar_decomposition.md) for population assignments and the [migration guide](migration.md) for cross-epoch comparisons.
