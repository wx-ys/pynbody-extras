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
| `adiabatic` | Thin, weakly coupled excursions with fast vertical motion | Solve vertically at fixed $R$, then radially in the plane with $\lvert L_z\rvert+\gamma J_z$. Returns actions only and keeps the actual signed $J_\phi$. Check sensitivity to `gamma`. |
| `fit_orbit_actions` | Long, resolved regular tubes in a static field | Integration plus two Fourier least-squares fits. Requires phase coverage, a suitable toy and small residuals. |

For external fields use the same vectorized potential and acceleration convention as [orbit integration](orbits.md) in the aligned chart. Declare the symmetry explicitly. The caller is responsible for symmetry and smoothness across the orbit. Probe points can only falsify some wrong declarations. A callable may have an arbitrary potential zero. For a finite-mass model $E\ge0$ is unbound. Neither code path extrapolates a measured grid or follows a rotating perturbation in action space.

For a declared additive force law (`method="cylindrical"`), an off-axis point with exactly $L_z=0$ can cross a regular centre. When $v_R^2+2[\Phi(R,0)-\Phi(0,0)]$ is resolved and positive, reflect $R$ at zero. Keep the radial and vertical phases on their own support. The signed azimuthal frequency and phase are undefined there. An inaccessible centre, a central separatrix or a point on the axis stays outside this zero-spin construction. Nonzero values below the angular resolution floor are never rounded onto that branch.

The spherical definition is $J_\phi=L_z$, $J_z=L-|L_z|$ and

$$
J_R=\frac1\pi\int_{r_p}^{r_a}\sqrt{2[E-\Phi(r)]-L^2/r^2}\,dr.
$$

For the isochrone of [Hénon (1959)](https://ui.adsabs.harvard.edu/abs/1959AnAp...22..126H/abstract) with mass parameter $\mu=GM$ and scale $b$, $J_R=\mu/\sqrt{-2E}-(L+\sqrt{L^2+4\mu b})/2$. The implementation rationalizes the inner root and cold action. Choose the origin of the two oscillation phases at pericentre on the ascending node. In a coupled system the canonical vertical phase can be nonzero at other upward equator crossings. Planar and circular degeneracies remove the corresponding phase. A polar trajectory has no directed azimuthal derivative. A radial line in a finite core retains the radial phase. Use the per-coordinate masks.

For the [Kuzmin & Kutuzov (1962)](https://eprints.iliauni.edu.ge/8712/) family, let $a\ge b>0$ be the two scales and $\Delta^2=a^2-b^2$. With $x=\Delta\sinh u$, $R=x\cos w$ and $z=\sqrt{x^2+\Delta^2}\sin w$, the product $(x^2+\Delta^2\cos^2 w)\Phi$ is additive. A sum with the same focus retains that property. Integrate $p_u\,du$ and $p_w\,dw$ between turning points. Invert the Jacobian of the two actions with respect to energy and the separation constant to differentiate the Hamilton–Jacobi integral. `radial_bounds` and `eccentricity` refer to $x$ in this chart. Neither is a measured extremum of cylindrical radius. `vertical_limit` is a latitude here and a height for cylindrical motion.

For nonzero $L_z$ integrate in $y=\operatorname{asinh}(\tan w)$, with $dw=\operatorname{sech} y\,dy$. Near the pole, rounding a latitude to $\pi/2$ would erase the centrifugal barrier. The transformed coordinate resolves that barrier directly. At exactly zero $L_z$ keep the latitude and reflect at the crossing. The one-sided limits differ. A box has $\Omega_\phi\to\operatorname{sgn}(L_z)\Omega_R/2$ and loses $|L_z|/2$ of radial action to first order. A loop has $\Omega_\phi\to\operatorname{sgn}(L_z)\Omega_z$ and loses $|L_z|$ of vertical action. These limits apply away from the transition, holding the other initial coordinates fixed.

### Keep the field fixed when changing quadrature nodes

A potential at a given point must be independent of the other points in the query. The fast multipole method can share a local expansion among several targets ([Dehnen 2014](https://arxiv.org/abs/1405.2255)). Adding a star or doubling the quadrature order can move the expansion centre and change the answer at an existing point. A small force tolerance alone gives no guarantee of identical potentials.

For prepared [particle fields](../pynbodyext/gravity/README.md), use `block_size=1` to evaluate each target independently or `theta=0` to open the cells. Both can cost more. Action quadrature rejects a callable that declares `batch_dependent=True`. The native example below uses one point mass to check the independent spherical integral against the Kepler solution.

```python
import numpy as np
from pynbodyext import properties as p

field = p.particle_field(
    [[0, 0, 0]], [1e11], method="fmm", block_size=1, threads=1,
)
x, v = [5, 0, 1.1], [18, 135, 18]
numerical = p.orbital_actions(field, x, v, method="spherical")
exact = p.orbital_actions(p.isochrone_potential(1e11, 0), x, v)
assert numerical.valid[0]
np.testing.assert_allclose(numerical.actions, exact.actions, rtol=1e-8)
```

Test symmetry and smoothness over the full orbital range. General particle snapshots and periodic images can violate these assumptions. For a disc, fit a symmetric reference or use a midplane `RotationCurve` for guiding radii alone. A curve cannot supply the three-dimensional energy.

### Check the exact oblate limit

For each component set $U^2=x^2+a^2$ and $V^2=b^2+\Delta^2\sin^2w$. Then $U^2-V^2=W$ is the common metric and $W\Phi=-\sum GM(U-V)$. The exact solver uses divided differences of these single-coordinate terms. Near the focal line the radial and latitude cuts use opposite signs of one separation constant. If its terms nearly cancel and the centrifugal barrier is weak, the solver evaluates this constant alone with 50 decimal digits from the supplied phase point. This protects arithmetic on the given coordinates. It cannot restore lost precision in a measured position, velocity or pole.

A single component also allows a separate check. At an upward equator crossing put $I=[(R^2+\Delta^2)v_z^2+L_z^2]/2-\Delta^2 E+GM b$. Form

$$
F(q)=2[E(q^2-a^2)+GM\,q-I]\,(q^2-a^2)-\Delta^2L_z^2.
$$

In the nondegenerate case with four simple real roots, integrate $q\sqrt{F(q)}/(\lvert q^2-a^2\rvert\sqrt{q^2-b^2})$ between the two roots above $a$ for $\pi J_R$ and from $b$ to the root in $(b,a)$ for $\pi J_z/2$. Differentiate these integrals in $(E,I,L_z)$ and invert the action Jacobian for frequencies. A [regression](../tests/test_action_angles.py) fixes the near-transition input and reference values from this construction. Compare at order 128 for very small nonzero $L_z$. The generic field-only path remains available by passing a compiled aligned field, an explicit method and a focal length. Its diagnostics are those of an approximation.

### Estimate the separation error

For general fields, [Binney (2012)](https://doi.org/10.1111/j.1365-2966.2012.21757.x) motivates freezing two coordinate cuts through the observation. Infer $\Delta^2$ from local force gradients, probing at least $0.02R$ from the plane. Reject nonpositive, unresolved or inconsistent estimates. A positive `focal_length` in kpc selects a fixed alternative.

Use subscripts for partial derivatives of the potential. The prolate separability condition gives

$$
\Delta^2=z^2-R^2+\frac{3(z\Phi_R-R\Phi_z)+Rz(\Phi_{RR}-\Phi_{zz})}{\Phi_{Rz}}.
$$

For a separable prolate potential this value must be constant wherever the ratio is defined. See [An (2013)](https://arxiv.org/abs/1307.6933) for the coordinate dependence of the separation test. In a general field use the local value only as a candidate. A small mixed derivative makes the ratio sensitive to force errors.

Sample the turning points and midpoint of each separated coordinate. A coupling can vanish at both endpoints and remain substantial between them. Test all nine rectangles on this three-by-three grid. For each rectangle divide the absolute mixed difference by its own potential span times its maximum metric factor $x^2+\Delta^2\cos^2 w$ (unity in cylindrical coordinates). The largest ratio is `separation_error`. It is independent of the potential zero. The default `max_defect` is 0.1. A tighter limit can disproportionately exclude eccentric or low-momentum orbits. Report the retained fractions by orbital family. A collapsed rectangle cannot test coupling.

For a nonzero adiabatic correction each order uses its own vertical action in the centrifugal barrier. Passing this finite test cannot prove integrability. For the adiabatic correction see [Binney & McMillan (2011)](https://arxiv.org/abs/1101.0747). [Sanders & Binney (2016)](https://arxiv.org/abs/1511.08213) compare the regimes of these approximations. Local series such as [Hadden (2024)](https://arxiv.org/abs/2404.16941) are attractive close to a guiding circle. Their domain and small denominators need separate control near resonances. They are outside this implementation.

## Read failures before interpreting changes

* `reason` indexes `reasons`. Use `valid` for action triplets, `frequency_valid` and `angle_valid` for individual components. Failed oscillation estimates are NaN. A measured signed angular momentum can still be available.
* Compare even `order` from 8 to 512 with half that order. The default accepts absolute differences no larger than $10^{-6}(|J_i|+10^{-8}\sum|J|)$. Phase differences wrap at $2\pi$. The derivative and phase checks use $\max(10^{-7},10\,\mathrm{rtol})$ as relative and absolute tolerances respectively. For an analytic expression a zero discrepancy contains no independent information.
* A sine-squared substitution resolves simple turning points. Extreme ratios use logarithmic spacing. The solver integrates force along very short chords to avoid subtracting nearly equal potentials. On narrow radial intervals it retains the displacement of each node from a known turning point. It integrates the net radial acceleration in spherical and cylindrical coordinates. In prolate coordinates the zero momentum at the turn fixes the kinetic energy on the separated cut. These forms preserve the time integral even at low radial speeds. In a deep core, two force integrals at four and eight nodes check longer chords when the potential difference loses precision. The analytic solver resolves the excess of the transformed radius over the core scale before identifying a circular orbit. `harmonic_limit` flags stable double roots and radial amplitudes below $10^{-6}$ of the local coordinate treated by the limiting Jacobian. In this limit the two estimates compare curvatures.
* The root search assumes a single connected allowed interval around the observation. Resolve narrow extra wells independently.
* `low_momentum` marks $|L_z|\le0.1\sum|J|$ where a scale can be estimated. At exactly zero in the confocal oblate family the reduced momentum at the focal axis distinguishes crossing between the foci (box) from crossing beyond them (loop). The former reflects the radial coordinate at zero, the latter the latitude at $\pi/2$. `meridional_family` uses 0 for unclassified, 1 for box and 2 for loop. At the separatrix the diagnostic is ill-conditioned. Withhold it when the absolute normalized barrier is below $10^{-9}$. A general prolate approximation rejects zero or numerically unresolved $L_z$.
* [Wright & Binney (2026)](https://arxiv.org/abs/2512.06519) show why a shell-orbit focal length can misplace the inner barrier on eccentric orbits. Here `barrier` removes the azimuthal term and inspects the inner radial cut, including sampled local minima in a general field. Normalize by the sum of the magnitudes of the contributing terms. Reject an approximate low-momentum estimate with `near_transition` ($|\mathrm{barrier}|<0.05$). This is a local warning. It does not construct a global critical-action surface from surfaces of section.
* `near_resonance` tests primitive pairs through total order six using $|m\Omega_R+n\Omega_z|/(|m\Omega_R|+|n\Omega_z|)\le0.01$. Check missing frequencies separately. Inspect the candidate angle combination over many periods before suggesting trapping. A persistent libration needs a resonant treatment such as [Binney (2016)](https://arxiv.org/abs/1608.01633).

### Check field accuracy separately

A small integration error can coexist with a poor force fit. This [smooth sphere](../examples/adaptive_potential.py) has an independent analytic force and separate validation points. The fitted monopole also supplies an integrable toy for the orbit fit.

```python
from examples.adaptive_potential import recipe, sources
from pynbodyext.calculate import calculator_from_signature

field_plan = recipe(particles=False)
fit = field_plan(sources())
xyz = [[2, 0, 0], [9, 0, 1]]
vel = [[5, 86, 4], [16, -61, 32]]
acts = p.orbital_actions(fit, xyz, vel)
circles = p.guiding_centre(fit, xyz, vel)
passed = acts.potential_quality["passed"]
use = passed & acts.valid & acts.in_sample_bounds & acts.turning_in_sample_bounds
use &= circles.valid & circles.guiding_in_sample_bounds
print(use, circles.circle_in_sample_bounds, circles.local_circle_in_sample_bounds)

track = p.OrbitIntegration(xyz, vel, dt=1, steps=512, source=field_plan)
plan_fit = p.FitOrbitActions(source=track, toy=fit)
saved = plan_fit.to_signature(inline_array_bytes=1_000_000)
restored = calculator_from_signature(saved)
assert restored.to_signature().same_identity(plan_fit.to_signature())
```

Both action estimates and guiding radii are numerically valid. The second estimated orbit reaches beyond the validation envelope, so `use` selects only the first row. Inspect `potential_quality` for the force decision and `fit_settings_id`. The geometric flags apply in the original fit coordinates.

| Flag | What must fit inside the sampled radial and height extrema |
| --- | --- |
| `in_sample_bounds` | The current point, or the start, completed steps and saved samples for an integrated track |
| `guiding_in_sample_bounds` | The whole circle at the inferred guiding radius |
| `circle_in_sample_bounds` | The whole circle at the same energy |
| `local_circle_in_sample_bounds` | The whole circle at the current cylindrical radius |
| `turning_in_sample_bounds` | A conservative enclosure of the estimated turning range on a valid row |

For spherical motion use the orbital inclination in the original chart. For prolate separation convert the latitude to a height before comparing bounds. This screen can reject correlated extrema that never coincide. A pass does not test every location inside the envelope or bound the action error. For a [fitted field](adaptive_potential.md), use `symmetry="axisymmetric_even"` in an explicit expansion candidate to assess the equatorially symmetric field directly. Ordinary `"axisymmetric"` retains odd degrees. If you project a fitted field afterwards, `symmetrize=True` carries only `source_potential_quality` and `source_in_sample_bounds`. Fixed fields and bare curves have no fitted decision.

An integrated fit and a focal scan keep the input track's decision and sample mask. `toy_potential_quality` and `toy_in_sample_bounds` refer to an adaptive toy. `scan_potential_quality` and `scan_in_sample_bounds` test the supplied scan field on all saved points before subsampling. A large measured toy can exceed the short recipe's array limit. For trusted recipes, choose `inline_array_bytes` large enough for the largest array and compare signatures at the same setting.

## Check a stationary orbit independently

```python
track = model.integrate(x, v, dt=1, steps=4096, method="yoshida4")
scan = p.scan_focal_lengths(model, track, [.5, 1, 2, 4])
fit = p.fit_orbit_actions(track, max_order=6, spectrum=True)
print(scan.choice, scan.valid, scan.coverage)
print(scan.frequency_coverage[:, :, 1], scan.frequency_scatter[:, :, 1])
print([fit.reasons[i] for i in fit.reason])
```

Use the same aligned, nonrotating field throughout. The scan compares the automatic rule with fixed candidates using $\sqrt{\mathrm{var}(J_R)+\mathrm{var}(J_z)}$ divided by training RMS radius times RMS speed. `choice` is the training winner (0 for automatic, −1 for none). Validation on the second half can veto a choice. Check energy consistency, $L_z$ drift, radial minima, upward plane crossings and coverage in both halves. Lowering `min_coverage` can bias the comparison toward easy phases. Stability alone cannot measure bias.

Inspect `scan.mean_frequencies`, `scan.frequency_coverage` and `scan.frequency_scatter` separately on the validation half (window 1). The final axis follows the three canonical coordinates. Each rate uses its own valid points. Its scatter is the population standard deviation divided by the magnitude of the mean, undefined below two samples or for a zero mean. Choosing a focal length uses only action scatter on the training half. A small spurious turning interval can add very little to $\int p\,dq$ but dominate $\int dq/p$ in its derivatives. [Wright & Binney (2026, section 3.3)](https://arxiv.org/html/2512.06519v2) find that improving the radial action near the box–loop transition need not stabilize the frequencies. Check the sign and size of $\Omega_\phi$ in particular.

Following [Sanders & Binney (2014)](https://arxiv.org/abs/1401.3600), use toy angles and fit cosine corrections to both toy actions and sine corrections to the unwrapped phases. Use one member of each $\pm\mathbf n$ pair, even vertical order, and no azimuthal harmonic. `coefficients` multiply $\mathbf n\cos(\mathbf n\cdot\boldsymbol\theta_\mathrm{toy})$ in the toy actions.

The default toy is an oscillator with orbit-specific virial scales. Supply `toy=` a spherical or exact confocal model for another canonical chart. An inappropriate toy can cross its escape limit. Inspect energy and momentum spans, phase coverage and steps, condition number and both RMS residuals. Increase order only with adequate sampling. A short cadence can still alias very fast pericentre passages. Vary both duration and cadence and compare `fit.spectrum` from the [frequency map](orbits.md). Peaks can be harmonics or combinations.

Compare `fit.max_phase_step` for the observed harmonics with `fit.toy_phase_step` for the three fundamental rates. The latter multiplies the largest absolute natural toy rate sampled for each coordinate by the output interval. A nominal advance of $\pi$ or more rejects the fit. A Kepler orbit sampled every $33/32$ of its period visits the same phase points as one sampled every $1/32$, so unwrapping and residuals alone can return precise but aliased rates. A poorly matched toy can also trigger the screen. Passing it provides no guarantee about unobserved motion.

An alternative is to iterate on invariant tori and interpolate between them. [Binney, Wright & Vasiliev (2026 revision)](https://arxiv.org/abs/2512.06512) discuss improvements for highly eccentric and nearly circular orbits. The fit above estimates frequencies and actions along a sampled orbit. It cannot generate arbitrary phase points given the actions.

Exact action–angle coordinates also preserve Poisson brackets. For $X=(\mathbf q,\mathbf v)$ and $Y=(\boldsymbol\theta,\mathbf J)$ per unit mass, the Jacobian $D=\partial Y/\partial X$ must satisfy $DSD^{\mathsf T}=S$ with $S$ the canonical symplectic matrix. A [finite-difference check](../tests/test_action_angles.py) perturbs all six inputs and wraps angle differences. Use several step sizes away from singular charts. A local approximation can remain nearly constant along one orbit while failing this test across neighbouring trajectories, especially when the focal length varies between evaluations.

### When the strongest line is a harmonic

In a spherical field let $i$ be the inclination and $\psi$ the in-plane angle from the node. Then $R^2=r^2(1-\sin^2 i\,\sin^2\psi)$. Even a circular tilted orbit has two cylindrical minima per revolution. In this nearly circular example the largest line of $R$ is $2\Omega_z$.

```python
sphere = p.isochrone_potential(1e11, 2)
q = [5., 0., 0.]
vc = np.sqrt(-5 * float(sphere.acceleration(q)[0]))
u = .99 * vc * np.array([0., np.cos(.75), np.sin(.75)])
orbit = sphere.integrate(q, u, dt=1, steps=4096, method="dop853")
xyz = np.asarray(orbit.position)[:, 0]
peaks = p.naff(np.hypot(xyz[:, 0], xyz[:, 1]), dt=1, n_terms=3)
radial = p.naff(np.linalg.norm(xyz, axis=1), dt=1)
print(p.orbital_actions(sphere, q, u).frequencies)
print(peaks["omega"], radial["omega"])
```

The leading cylindrical peak is 77.39 km/s/kpc. The second peak and the leading line of three-dimensional radius both recover $\Omega_R=53.20$ km/s/kpc. A [regression](../tests/test_action_fit.py) checks that the generating-function fit keeps the canonical frequencies while its spectrum retains the observed lines for both senses of rotation. Counting minima of $R$ can confirm the harmonic too. In a general flattened field neither radius has a privileged peak. Compare multiple lines with the orbital phases over a separate interval.

## Follow a candidate resonant angle

From the repository root, reuse the track above. Try $\theta_R-2\theta_z$ without assuming this orbit is resonant.

```python
from examples.actions_and_migration import resonant_phase

psi = resonant_phase(model, track, (1, 0, -2))
print("Phase range (rad)", np.ptp(np.asarray(psi), axis=0))
```

The [example function](../examples/actions_and_migration.py) measures angles in a frozen axisymmetric reference. Use the same centre and axes as the integration. For an integer triple $(l,m,n)$ it unwraps $l\theta_R + m(\theta_\phi-\phi_p) + n\theta_z$ along time. The pattern phase $\phi_p(t)$ uses the recorded initial phase and rigid pattern speed. A missing required angle or a conservative phase-step bound of at least $\pi$ yields NaN for that orbit. Zero-coefficient components can be degenerate. Approximate coordinates can still miss rapid excursions between samples. Shorten the output interval and extend the baseline to look for repeated libration or circulation, as discussed by [Zozulia (2026)](https://doi.org/10.1016/j.ascom.2026.101163). A Kepler ellipse can also maintain a fixed apsidal direction. A small angular range alone cannot establish capture. The pendulum approximation has additional limitations near circularity, see [Binney (2020)](https://doi.org/10.1093/mnras/staa092).

### Compare independent section areas

In a static, even axisymmetric potential, sample a regular tube every time it crosses $z=0$ upwards. If the points trace one simple radial cycle in $(R,v_R)$, the enclosed area is $2\pi J_R$ per unit mass. See [Binney (2012), lectures on secular evolution](https://arxiv.org/abs/1202.3403). The [section example](../examples/action_sections.py) uses only one stored orbit and its energy. Use the symmetry axis as $z$.

```python
from examples.action_sections import section_actions

reference = p.isochrone_potential(1e11, 3, vertical_scale=1)
start, speed = [5, 0, 1], [30, -115, 40]
long_track = reference.integrate(start, speed, dt=1.0, steps=32768, method="yoshida4")
areas = section_actions(long_track)
target = p.orbital_actions(reference, start, speed).actions[0, ::2]
np.testing.assert_allclose(areas, target, rtol=0.001)
```

For the vertical cycle, $v_R=0$ leaves the one-form $v_z\,dz$ at fixed azimuth. Check the area in $(z,v_z)$ at both cylindrical turns. Independently use spherical turns, where the remaining canonical pair is latitude $b=\arctan(z/R)$ and $p_b=R v_z-z v_R$. A projected oscillation can add turns. Require consistent counts and all four areas to agree.

The example interpolates stored positions and velocities, checks drift and compares opposite crossings and two time windows. It requires at least 120 points per directed loop and samples in all four quadrants. The thresholds are illustrative. The result above is about 83.777 and 37.284 kpc km/s, against 83.790 and 37.291. Run the script to change step and duration separately. A long integration in this frozen field tests a numerical identity.

A closed ellipse can revisit a few points indefinitely. An island displaced from the midplane can agree in area across sections while enclosing a different cycle. Near a 1:1 resonance, the slow angle can librate while the individual oscillation actions exchange. The area about that island cannot be assigned to the ordinary vertical action. See [Binney (2016)](https://arxiv.org/abs/1608.01633). Missing support gives NaN in this example. Inspect the sections before interpreting a finite value. Multiple islands, unobserved turns and changes of orbital family can evade these screens.

## Solve for a guiding radius

Invert $J_c(R_g)=R_g v_c(R_g)=|L_z|$ on a unique stable branch. The radius is nonnegative for both senses of rotation. `omega` is signed. `hits` counts branch intersections, including unstable runs. Reversals, plateaus, zero speeds, disconnected bins and missing knots cannot be joined by sorting. Inspect `kappa` and `reason`. No solution is assigned at zero momentum or below `min_lz`. For a supplied speed curve, require positive increasing `radius`, nonnegative `v_circ` and optionally matching `r_min` and `r_max` boundaries. Use NaN at unsupported speeds.

For a spherical or axisymmetric model with the pole exactly along either direction of its z axis, the midplane potential and radial force are constant around a ring. The direct guiding calculation uses one azimuth on such rings. Tilted or asymmetric fields retain the requested `nphi` quadrature. The angular resolution check applies before this optimization.

In a model the sign of the mean radial acceleration matters. Where it changes, $J_c^2=-R^3 a_R$ vanishes. At a simple zero $R_0$, $J_c$ grows as $|R-R_0|^{1/2}$ on the inward side. A coarse grid can miss the only solution or hide another branch. The sampler retains every input knot, brackets each detected transition in the field and evaluates extra rings spaced logarithmically in distance from the zero. It never fills holes in measured speed data. A stored stellar result keeps its recorded curve. Recompute stellar features if earlier sampling missed an edge.

Check `momentum_floor` before interpreting low spin. It includes the largest of `min_lz`, a relative roundoff bound and the first resolved circular momentum at each detected force reversal. Below this resolution an apparently unique root can have a competitor. The grid can still miss an entire inward or outward interval. Change the base knots, inspect the force and vary the model resolution. Check $\kappa^2=R^{-3}dJ_c^2/dR$ independently when the slope matters. A resolved force reversal can itself arise from a truncated expansion.

| Field | Interpretation |
| --- | --- |
| `epsilon` | $L_z/J_c(E)$ at equal specific energy. Requires the tracer potential and a unique stable circular-energy match. |
| `epsilon_local` | $L_z/[R v_c(R)]$. Available from a speed curve. It can exceed unity and does not test escape. |
| `offset` | Instantaneous signed $R-R_g$. |
| `epicycle_amplitude` | $\sqrt{(R-R_g)^2+(v_R/\kappa)^2}$. Check `epicycle_fraction` before adopting the linear regime. |

The three masks `valid`, `circularity_valid` and `local_valid` address different measurements. A clear equal-energy match does not guarantee a resolved guiding radius. In a finite core the momentum curve may resolve a guiding radius even when circular energies round to the same value. Use the [stellar decomposition guide](stellar_decomposition.md) for population assignments and the [migration guide](migration.md) for cross-epoch comparisons.

### Measure the disc-plane curve from particles

A curve already fixes the plane, selection and sampling. Set `nphi` on [the measurement](fields_and_dynamics.md) before solving for guiding radii. Use the same centred frame for sources and tracers, with the disc in the xy plane. This example uses the compiled gravity solver and the reproducible particle sphere above.

```python
from examples.adaptive_potential import sources
from pynbodyext.calculate import Bin1D, Pipeline

rings = Bin1D("rxy", edges=np.linspace(0, 12, 49).tolist())
config = dict(method="midplane", softening="200 pc", nphi=32)
curve = p.RotationCurve(rings, **config)
speed = rings[rings.queries.rotation_curve(**config).v_circ]
test = p.GuidingCentre([[2, 0, 0], [7, 0, 1]], [[0, 80, 0], [0, -60, 5]], source=curve)
out = Pipeline({"curve": curve, "speed": speed, "guide": test})(sources())
np.testing.assert_allclose(out["curve"]["v_circ"], out["speed"])
assert out["guide"].valid.all() and not out["guide"].circularity_valid.any()
print(out["guide"].guiding_radius)
```

Start with the four cardinal directions and double the number of samples at fixed radii, force solver and softening. A fourfold pattern can appear constant at four probes. Compare radii on the intersection of valid rows and count gained and lost roots separately. Check radial spacing and solver settings independently. For a strong bar this azimuthal average defines a reference curve. It cannot establish that a tracer follows a circular orbit.

### Compare phases in an orbit library

In a static axisymmetric model, $L_z$ is constant. Compare the initial `epsilon` with the [orbit library](schwarzschild.md) value $\langle L_z\rangle/J_c(E)$.

```python
field = p.isochrone_potential(1e11, 2)
q0, v0 = [5, 0, 1], [30, -115, 40]
starts = p.orbit_starts(q0, v0)
lib = p.build_library(field, starts, dt=0.5, steps=512, method="yoshida4")
g0 = p.guiding_centre(field, q0, v0)
assert lib.valid[0] and g0.circularity_valid[0]
np.testing.assert_allclose(lib.epsilon, g0.epsilon, atol=1e-7)
sample = lib.replay(inertial=True)
phases = p.orbital_actions(field, sample.position, sample.velocity)
print(g0.epsilon, g0.epsilon_local, lib.circularity)
```

For this retrograde orbit both equal-energy estimates are about −0.783. The local speed normalization gives −0.601 at launch. The library's `circularity` is $\langle L_z\rangle/\sqrt{\langle r^2\rangle\langle v^2\rangle}$ over the saved clock, about −0.738 here. It uses three-dimensional radius and speed. The library withholds `epsilon` for a rotating figure. Compare phases only on valid orbits, using `sample.orbit_index` to find the launch row. Repeated phases of one orbit cannot supply independent stellar IDs for a migration history.
