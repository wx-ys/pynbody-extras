# From a snapshot to a frequency map

[简体中文](orbits.zh-CN.md) · [Measurement index](../pynbodyext/properties/README.md) · [Numerical choices](adr/0073-snapshot-orbits.md)

To reuse these trajectories for density, line-of-sight velocity distributions or nonnegative weights, see [orbit superposition](schwarzschild.md).

For a complete run without simulation data, execute
`uv run --no-sync python examples/orbits.py --output .cache/orbits-demo`.
The [example](../examples/orbits.py) builds a triaxial galaxy, writes `model.npz`,
then reloads it and writes `lines.csv` and `map.png`. Choose a fresh directory.
The table includes a second measurement at half the timestep. With native
gravity available, add `--direct` to check the initial accelerations.

Use an [adaptive expansion](adaptive_potential.md) to compare resolutions on
chosen physical targets. A failed decision or a track outside the tested
envelope withholds a family label. Inspect `lines.relation_stability((1,-1,0), repeat)`
for the range of detuning across time windows and a repeated measurement.
The [oscillator control](adaptive_validation.md) separates phase and energy errors.

## Start with a centred snapshot

Prepare `sim` in one physical frame. Unwrap periodic positions around the galaxy,
subtract its centre and bulk velocity, and align the disc normal with +z.
Select the gravitating mass, including any gas, separately from the test particles.
The examples assume the stellar selection already excludes wind tracers.
Keep the centre, velocity subtraction, orientation, aperture and tracer IDs with
your analysis. The model stores only the potential in the supplied coordinates.

```python
import numpy as np
from pynbodyext import properties as p

field = p.fit_potential(sim)
field.save("galaxy.npz")
field = p.PotentialModel.load("galaxy.npz")
stars = sim.star[:32]
track = field.integrate(stars, dt=1, steps=4096, method="dop853")
fm = track.frequency_map(n_terms=3)
print(track.max_relative_error, fm.omega, fm.diffusion)
points = fm.plot()
```

Arrays work too. Pass `p.fit_potential(positions, masses)` and
`field.integrate(q, v, dt=1, steps=4096)`. Bare lengths, masses, velocities,
times, angular speeds and angles use kpc, Msol, km/s, Myr, km/s/kpc and radians.
Snapshot columns need units. The routines convert attached units including the
available cosmological factors and leave source arrays unchanged.

## Choose and check the field

| Choice | Use and limitations |
| --- | --- |
| `fit_potential` | Global spherical expansion with real angular modes, including non-axisymmetric structure. The default `basis="hernquist"` has a central cusp. Try `basis="plummer"` for a finite-density core. |
| `fit_cylindrical_potential` | Sample a softened potential on rings, retain azimuthal modes and interpolate them with bicubic splines. Useful for a thin disc or for the full mass in a bounded region. |
| `direct_field` | Direct sum for small sets of independent test points or short integrations. Accepts a common or per-source softening length. Cost grows with the product of source and target counts. |
| `particle_field` | Reuse a fixed particle solver. Choose `method="fmm"` for an isolated field or a periodic method with an explicit box for a complete repeating mass model. |

Both particle helpers return a callable. For example, prepare
`field = p.particle_field(sim, method="fmm", softening="100 pc", multipole_order=5)`,
then use `phi, acc = field(q)` or pass it to `integrate_orbit`. Bare
lengths are physical kpc. A bare force tolerance is in (km/s)²/kpc. No
particle is removed at a test point. Choose positive softening when a
coincidence is possible. A periodic solver repeats the specified source
model and cannot supply the surroundings of a cutout. The frame stays
fixed in physical coordinates. Check the field and step size separately.
See [particle gravity](../pynbodyext/gravity/README.md) for gauges and
the limitations of mesh force interpolation.

With [orbit libraries](schwarzschild.md), pass this same field to
`start_space` and `build_library`. Both `particle_field` and `direct_field`
supply a content identity. For FMM, set `block_size=1` when changing
tracer batches must leave the launch potential unchanged. A group of
tracers can otherwise share a different local expansion on each call.

For a static mesh field, try `assignment="pcs", gradient="potential"`
to differentiate one cubic potential interpolant. Converge the time step
against the energy range along an orbit. Check the instantaneous force
against a reference as well. Interpolation errors can bias an orbit even
when its energy in that approximate potential is constant. For self gravity
the default mesh gradient preserves pair antisymmetry.

For a fitted model, `field.evaluate(q)` accepts (..., 3) and returns specific potential in (km/s)²
and acceleration in (km/s)²/kpc. Use `field.potential(q)` or `field.acceleration(q)`
for a single quantity. For repeated calls, run `evaluate = field.compile()` once.
Its weights are independent of later edits. Integration prepares the field once
per run. Compiled kernels are optional for spherical fitting and for evaluating
saved models. Use `backend="numpy"` or `backend="native"` on `compile` to check
the two implementations. Direct summation and cylindrical fitting need native
gravity. The versioned coefficient archive accepts no object data. Saving
creates a new file and refuses to overwrite an existing path.

### Spherical orders and normalization

For a scale `a`, the lowest potential is −GM/(r+a) or −GM/√(r²+a²).
By default `a` matches the selected discrete half-mass radius multiplied by
1/(1+√2) or √(2^(2/3)−1), respectively. Set `scale_radius` explicitly to test
sensitivity. The fitted monopole coefficient can differ from the selected mass.
These projections apply no particle softening. At the cusp use a symmetric
derivative for the monopole and retain any regular dipole force.

The inclusive defaults `nmax=8, lmax=4` give 9 × 25 mass coefficients.
Column ℓ² starts degree ℓ with the zonal mode, then cosine and sine pairs
for m=1 through ℓ. The real harmonics have mean square one on a sphere.
Choose `symmetry="axisymmetric"` for m=0, including odd degrees. For
[actions](actions.md), `"axisymmetric_even"` keeps only m=0 of even degree,
imposing midplane reflection as well. Choose `"triaxial"` for reflection
symmetry in each coordinate plane. The default `"none"` keeps every mode.
High orders can amplify particle noise. Check several scales and orders.

### Disc and halo together

In this two-component example the selection contains only dark matter and stars.
Add any other required mass once, in the same frame. A cylindrical component
restricts the entire sum to its grid, including intermediate integration stages.

```python
r = np.r_[0, np.geomspace(0.06, 40, 72)]
z = np.geomspace(0.04, 40, 42)
grid = dict(radii=r, heights=np.r_[-z[::-1], 0, z], softening=0.25, mmax=4, nphi=32)
halo = p.fit_potential(sim.dm, nmax=12, lmax=4)
disc = p.fit_cylindrical_potential(sim.star, **grid)
combined = halo + disc
```

The default `theta=0` uses direct sums. With many sources try a tree
opening angle such as `theta=0.35` and recheck forces, especially near the
axis. Small variations between neighbouring potential samples can cause large
derivative errors. Increase `nphi` at fixed `mmax` to check angular aliasing,
refine both knot arrays and check the boundaries. The grid includes R=0,
spans both signs of z and requires at least four increasing knots on each axis.
Angles are uniform and `nphi > 2*mmax`. No extrapolation is performed.
Explicit grids support orders up to 128. With a large order, also increase
the sampling in downstream circular curves and check forces on fresh rings.
See the [angular resolution checks](adaptive_potential.md).

For cylindrical sampling, `fit_cylindrical_potential` and `CylindricalExpansion`
support `method="direct"`, `"tree"` or `"fmm"`. Omitting the method preserves
the original rule, direct sampling at zero or omitted `theta` and tree
sampling at a positive angle. With an explicit tree or FMM the default
angle is 0.5. The implicit choice with order 3 preserves the original recipe keys
and component layout. Recipes and archives record explicit methods and nondefault orders.

### Match the softening law

Use the same `kernel` and `softening` in `direct_field` and
`fit_cylindrical_potential`. Both use `kernel="plummer"` by default.
For `kernel="spline"`, give the **full support radius** h. The cubic
spline becomes Newtonian at h and gives −2.8 GM/h at the centre.
If a snapshot reports a Plummer-equivalent length ε defined by the
central potential, use `softening=2.8 * eps`. Check the convention
before converting. The two laws still differ in their force profiles.

For example, if ε is 0.3 kpc for every source, use the following settings.

```python
law = dict(kernel="spline", softening=2.8 * 0.3)
compact = p.fit_cylindrical_potential(sim, **(grid | law))
direct = p.direct_field(sim, **law)
```

The cylindrical fit uses a common length for each component. For multiple
lengths, fit disjoint source groups and add their fields. Each saved grid
must specify the sampling law. The bicubic interpolant and the spherical
`basis="plummer"` are independent of this choice.

### Check against direct gravity

Compare the same mass and physical frame at independent points. Include the
expected pericentres and off-plane excursions. For instance, probe a short
radial line before building a wider validation set.

```python
probe = np.geomspace(0.1, 20, 32)[:, None] * [1.0, 0.0, 0.0]
reference = p.direct_field(sim, softening=0.25, threads=2)
_, truth = reference(probe)
norm = np.linalg.norm(np.asarray(truth), axis=1)
error = np.linalg.norm(np.asarray(field.acceleration(probe) - truth), axis=1)
print(np.percentile(error[norm > 0] / norm[norm > 0], [50, 95]))
```

A softened reference tests one force convention. Its difference from an
unsoftened expansion also includes the smoothing choice. A cutout omits
external mass and cosmological evolution. Near a force zero also inspect
the absolute errors.

## Set the clock and the reference frame

The integrator stores both endpoints and returns inertial `position` and
`velocity` with shape (T, N, 3), even for one tracer. A positive `stride`
must divide `steps`. The signed output cadence is `dt * stride`.
Negative `dt` integrates backwards. Use `start=track.time[-1]` with the
final positions and velocities when continuing a rotating orbit.

- `leapfrog` uses two half kicks and a drift. Halve `dt` and double `steps`
  to check convergence at fixed duration.
- `yoshida4` composes three symmetric steps, including a negative substep.
- `dop853` limits internal steps to |dt| and interpolates to the requested
  output times. `accepted_dt` records signed internal steps. Defaults are
  `rtol=1e-9` and `atol=1e-11` in numerical kpc and km/s. One error norm
  covers the ensemble. Separate difficult orbits for an independent check.

A rigid field rotates as a whole about +z through `phase + pattern_speed * t`,
with the physical time conversion applied. A snapshot already contains the bar
orientation. Keep `phase=0` at the initial epoch and pass the measured direction
as `bar_angle` during analysis. Only the diagnostic axes change.

```python
bar = p.DehnenBar()(sim.star)
if bar.detected:
    rotating = field.integrate(stars, dt=1, steps=4096, method="dop853",
                               pattern_speed=bar.pattern_speed)
    q_bar, v_bar = rotating.in_frame(bar_angle=bar.angle)
    candidates = rotating.frequency_map(bar_angle=bar.angle, classify=True, n_terms=3)
```

Rotating velocities subtract Ω × r before rotation. Angular momentum can vary.
Inspect `energy` for a static potential or `jacobi` = E − Ω Lz for a rotating one.
`invariant_error` is signed. `max_relative_error` uses the largest absolute
change over all outer steps, including accepted adaptive endpoints and stored
samples, divided by the initial invariant magnitude. A zero denominator gives
NaN. Also check `max_absolute_error` and `force_evaluations`. Small errors
cannot establish phase accuracy. A rigid snapshot does not predict later live evolution.

For a custom field use `p.integrate_orbit(callback, q, v, dt=1, steps=4096)`.
The callback receives a batch (N, 3) in kpc and returns potential (N,) and
acceleration (N, 3) in the units above without modifying the input. The direct
reference follows this same contract.

## Read the frequency map

`p.naff(signal, dt=1, n_terms=3)` accepts real or complex uniform samples.
It reports `frequency` in cycles/Myr and `omega` in km/s/kpc. Reconstruct
a complex signal from its offset and the sum of `coefficient * exp(2π i f t)`
at elapsed time t. Take the real part for real input. Complex input preserves
the sign of rotation. For example, use `x + 1j*y` in the chosen frame.
A padded Fourier peak seeds a continuous, windowed projection. The fit refines
frequencies and jointly solves for all amplitudes and the constant term.

`p.frequency_map({"time": t, "position": q})` accepts a uniform series in the
inertial frame, with q shaped (T, 3) or (T, N, 3). Add `velocity` for classification
and include `pattern_speed` and `phase` for a rotating field. Keep at least 32
samples and more than three samples per requested line in each half. Use many
more for close frequencies. Check both the output cadence and total duration.
Aliasing above Nyquist cannot be diagnosed from the stored samples alone.

- `fm.omega` contains the first resolved line extracted for each axis, shape
  (N, 3). Near a tie, the joint fit can give a later line a larger amplitude.
  Lines can be harmonics or combinations. `fm.ratios` uses Ωx/Ωz and Ωy/Ωz.
  For planar orbits use `fm.plot(plane="xy")`. Colour shows log₁₀ of the
  fractional drift with a numerical floor. Missing frequencies remain NaN.
- `fm.diffusion_by_axis` compares two disjoint halves, dropping the middle
  sample for odd T. It records |Ωlast − Ωfirst|/Ωfirst. `fm.diffusion` is the
  maximum over axes resolved in both halves and the full window. The default
  `min_cycles=3` requires three bins in each measurement window.
- Use `n_terms` greater than one to inspect `lines_first`, `lines_last`,
  `amplitudes_first` and `amplitudes_last`. `possible_line_switch` flags
  leading peaks separated by more than one bin if each also matches a weaker
  peak in the other half within one bin. It leaves the measured drift unchanged.
  Beating, noise, numerical errors and changes in line rank can mimic diffusion.
- `fm.resonances[i]` lists primitive triples k up to the requested sum of
  absolute integers. `fm.detuning[i]` gives |k · Ω|/Σ|kᵢΩᵢ|. A missing
  axis must have coefficient zero. Check stability across windows and
  integration settings before interpreting a small mismatch.

### Inspect a bar in cylindrical coordinates

Use `fm = track.frequency_map(cylindrical=True, n_terms=3)` and
`fm.plot(plane="cylindrical")` to inspect Ωφ/ΩR and Ωz/ΩR. The corresponding
`fm.cylindrical_ratios` need only positions and times. Classification also
includes these measurements. The colour still represents Cartesian drift.

ΩR is the first resolved line extracted from cylindrical radius. Nearly
constant radius gives missing ratios. Ωφ is the signed line of x + i y
in the selected axes. For a rigidly rotating field the automatic frame
already follows the pattern. Subtracting the pattern speed again would
shift the line twice. Ratios near +0.5 can be useful for inspecting prograde
two-to-one motion in this frame. Check the actual line identities and
the orbit shape. A peak in the complex signal can differ from the mean
azimuthal rate, and a ratio alone cannot establish trapping.

### Check one source of uncertainty at a time

Keep the tracer order, initial conditions, duration, axes and frequency
options identical. For the first static example, test the error tolerance
without changing the output cadence.

```python
tighter = field.integrate(stars, dt=1, steps=4096, method="dop853", rtol=1e-10, atol=1e-12)
repeat = tighter.frequency_map(n_terms=3)
comparison = repeat.compare(fm, tolerance=0.01)
agree = comparison["agree"]
print(agree.sum(), len(agree))
print(comparison["possible_line_switch"].any(axis=1))
```

Here `repeat` is the reference for each fractional change. All three axes
must agree to 1%. Use `axes="xy"` for a planar sample. A missing line
cannot pass. Check tracer identities and order before calling `compare`.
The method checks the orbit count and frame. Its `possible_line_switch`
flags reciprocal matches between the two full spectra, using the wider
frequency bin. The raw changes are preserved. If both maps include families,
`comparison["family"]` withholds inconsistent or ambiguous candidates.

To test output sampling, analyse every second point of the **same** trajectory.
To test the potential, refit with a different radial scale, order, knot spacing
or number of azimuths and rerun the same tracers. Small invariant errors alone
cannot rule out sensitivity to the force model. These checks measure differences
between runs. The split-window drift measures changes within one run.

### Optional family candidates

Use `classify=True` for kinematic candidates. An orbit needs at least two
extended directions and at most 5% split-window drift on every varying axis.
Possible line switches withhold the label. Request multiple lines for that check.
For integrated orbits, a nonfinite relative invariant error or one above
`max_drift=0.001` withholds the label. External series without this diagnostic
receive only kinematic checks.

- A `box` has absolute circulation |ΣL| / Σ|L| ≤ 0.3 on each axis.
- A `tube` requires at least 0.95 in absolute circulation on its principal
  circulation axis and agreement of the two perpendicular frequencies to 2%.
- An `x1-related` candidate is a prograde z tube in the rotating axes.
  Its projected RMS axis ratio is at most 0.7, the major axis is within
  15° of x, and the dominant radial line agrees with twice the absolute
  signed line of x + i y to 2%. These lines can differ from true fundamental
  frequencies. The azimuthal line also needs the sign of the bar speed.

Ambiguous cases remain `unclassified`. The cuts are operational diagnostics.
They cannot establish chaos, resonant trapping or membership of a periodic
orbit family. See [Valluri et al. (2016), Appendix B](https://arxiv.org/abs/1512.03467)
for the role of circulation and shape, and [Laskar (2003)](https://arxiv.org/abs/math/0305364)
for frequency analysis.

## Reuse the calculator graph

`PotentialExpansion` and `CylindricalExpansion` fit the active selection.
`OrbitIntegration` and `OrbitFrequencies` are single-source postprocessors.
For example, reuse `grid` from the two-component setup.

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter

h = p.PotentialExpansion(nmax=12, lmax=4).filter(FamilyFilter("dm"))
d = p.CylindricalExpansion(**grid).filter(FamilyFilter("star"))
total = h + d
orbit = p.OrbitIntegration([4, 0, 0], [0, 110, 10], dt=0.5, steps=8192, source=total)
analysis = p.OrbitFrequencies(source=orbit, n_terms=3)
plan = Pipeline({"model": total, "track": orbit, "map": analysis})
```

Run `plan(sim)` after choosing an initial condition inside the grid for the
whole integration. The recipe records the explicit initial conditions.
For large ensembles, store the model once and integrate tracer batches directly.
The three products support the existing portable result store. See the
[workflow tests](../tests/test_orbit_workflow.py) for recipe and storage replay.
