# Tensor virial analysis

[简体中文](tensor_virial.zh-CN.md) · [Reproducible example](../examples/tensor_virial.py) · [Derivation and papers](adr/0092-tensor-virial.md) · [Torque](torque.md)

A bar can rotate at constant pattern speed while its second mass moment changes in fixed axes. A steady gas stream can carry momentum across a stationary boundary. In both cases a small scalar virial ratio can obscure the dynamics. Start by choosing what is being followed.

| Question | Measurement | Diagnostic |
| --- | --- | --- |
| Which forces support or compress a component now? | `TensorVirial` or `tensor_virial` | Inspect `K`, each `W`, their axes and signed projections. |
| Do these forces explain the deformation of the same particles? | `virial_history` | Compare `I_ddot/2` to the instantaneous right hand side in common axes. |
| What happens inside a fixed physical surface? | `GasVirial` or `eulerian_virial`, then `eulerian_history` | Inspect missing terms and area coverage before comparing derivatives. |

## Start with one snapshot

The examples use a loaded pynbody snapshot `sim` in a common physical chart. Use native gravity for live particle sources. NumPy reductions and supplied accelerations work without a new solver.

```python
import numpy as np
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import TensorVirial

stars = FamilyFilter("star") & Sphere("5 kpc")
op = TensorVirial(target=stars, softening="100 pc", check=32)
v = op(sim)
print(v.count, v.mass, v.center, v.frame_velocity)
print(v.sources, v.gravity.source_count, v.gravity.uncovered_sources)
print(v.traces.W, v.projected.K, v.relative_residual)
axes = v.principal.I.directions
along_shape = axes.T @ np.asarray(v.W) @ axes
```

The aperture is centred on the origin of the input coordinates. Choosing a measurement `center` changes the lever arms, leaving the filter and the coordinates of a fitted potential unchanged. Set the chart before applying the filter. The target limits receivers. An outer view or filter also removes sources. The default sources split the entire active view by family. To measure named contributions use `sources={"stars": "star", "halo": "dm"}` or map labels to masks, filters or fitted [potential models](orbits.md).

A target may feel its own group. Self forces are excluded. Particle sources may not overlap. Repeated fitted components are also rejected when identifiable. A smooth model carries no reliable parent particle IDs. Before mixing it with another source, exclude the fitted matter from other terms, then pass `independent_sources=True`. The same explicit assertion is required for multiple supplied fields. Counts describe the active view only. A smooth-source count of −1 or unknown coverage does not imply absent mass. Inspect `gravity.errors` from the optional direct subsample, the softening range and the receiver/source overlap. These checks cannot measure missing matter outside a cutout.

| Output | Meaning | Unit |
| --- | --- | --- |
| `I` | $\sum m\,rr^\mathsf{T}$ | Msol kpc² |
| `I_dot` | $2\,\mathrm{sym}\sum m\,ru^\mathsf{T}$ at fixed individual masses | Msol kpc km/s |
| `K` | $\tfrac12\sum m\,uu^\mathsf{T}$ including ordered and random motion | Msol (km/s)² |
| `W[s]` | $\mathrm{sym}\sum m\,ra_s^\mathsf{T}$ for `sources[s]` | Msol (km/s)² |
| `W_total`, `residual` | Sum of force moments and the full instantaneous right hand side $R=2K+\sum_s W_s+\sum_j F_j$ | Msol (km/s)² |

Here $\mathrm{sym}(A)=(A+A^\mathsf{T})/2$. All tensors are symmetric with final shape `(3, 3)`. For fixed masses with the stated forces, $R=\ddot I/2$. The observer terms $F_j$ are in `frame_terms`. `relative_residual` is $\lVert R\rVert_F$ divided by $\lVert2K\rVert_F+\sum_s\lVert W_s\rVert_F+\sum_j\lVert F_j\rVert_F$. Zero scale gives NaN. Splitting a source can change the denominator. Keep the partition fixed in comparisons.

`traces`, `principal` and `projected` contain diagnostics for each moment and the residual. Eigenvalues ascend. Columns are unit directions, with arbitrary signs. `resolved` flags axes separated above roundoff only. Test stability to sampling near degeneracy. `axis` sets the unit direction for the quadratic forms and defaults to +z. Use the same basis for different terms. Do not sum separately sorted eigenvalues.

`InertiaTensor` returns $\mathrm{tr}(I)\mathbf{1}-I$. The trace of `W` agrees with isolated self potential energy for a complete Newtonian pair sum. Softening changes the force derivative. A restricted aperture, one-way tracer force, periodic chart or external field generally breaks the identification. Use `SelfBinding` for the separate energy question.

The [virtual work test](../tests/test_gravity_virial.py) changes only the receiver coordinates, including their positions as sources. Keep the masses, softening lengths and box fixed. For $x_{ib}\mapsto x_{ib}+t r_{ia}$, the negative derivative of $U=\frac12\sum_i m_i\Phi_i$ at zero gives $B_{ab}=\sum_{i\in R}m_i r_{ia}a_{ib}$. Its symmetric part is $W$. For example, $B_{xy}-B_{yx}$ is the torque about $z$. This checks both reductions against potentials from direct and Ewald sums. The default mesh force preserves pair antisymmetry and has a finite interpolation error in this derivative test. The [array solver](../pynbodyext/gravity/README.md) can also differentiate a cubic grid potential for fixed probes.

For an [adaptive potential](adaptive_potential.md), inspect `v.gravity.potential_quality[name]`. The recorded `passed` applies to the fit's own targets and tolerances. `in_sample_count` and `in_sample_mass` describe the current receivers inside the coarse radial and vertical bounds, evaluated in the model chart before recentering. The counts follow ID subsets of a new torque result. Fixed fits and older records without this information have no entry. The raw force moments remain available for failed fits and outlying receivers. The history's `valid` flag tests the comparison, leaving the quality of the adopted field to be checked in `gravity_samples`.

Test the fitted field on separate receivers. Compare each $W_s$ with a direct sum for the same particles, centre and force law. Check its trace and its traceless part $W_s-\mathrm{tr}(W_s)\mathbf{1}/3$ separately. A small trace error can hide a large error in the anisotropy. If a reference norm is near zero, report absolute differences. Comparing an unsoftened expansion with a softened reference also measures a change of force law.

## Coordinates and external acceleration

Positions are physical kpc, velocities km/s and accelerations (km/s)²/kpc. Unit-bearing inputs are converted. Bare arrays to `tensor_virial` already use these units. Supply true physical velocities even for rotating observers. No velocity is imputed. Converting a comoving length unit alone does not convert a peculiar velocity into the derivative of physical separation. Add the appropriate expansion term for the simulation convention only once. The acceleration must describe the same physical equation of motion. Resolve image seams before following a history. For one live measurement, choose the gravity boundary and chart together.

- With no box, `method="tree"` (default), `"direct"` and `"fmm"` evaluate isolated gravity. With `box_size`, these methods require sources and receivers to share a chart spanning less than half a period on each axis. Direct summation uses the nearest image.
- For a compact receiver in a full cubic box, pass its mask as `target`, keep the source rows in the view, and use e.g. `TensorVirial(target=mask, method="treepm", box_size=L, center=x0, mesh=128, kernel="spline", softening=h, check=8)`. Choose `x0` so the receiver levers occupy less than half a period along each axis. Supply the physical period and full spline support. Each [periodic solver](../pynbodyext/gravity/README.md) repeats the selected component and removes its mean density. A cutout omits the exterior mass. A periodic force moment alone does not give the complete physical equation of motion of an expanding system.
- Check `gravity.boundary`, `gravity.solver_info` by source and `gravity.check_method`. The reference for a periodic method is Ewald, including when measuring mesh errors. `gravity.compact` describes the original joint selection. A compact ID subset of a periodic torque archive can give valid moments even with this flag false. Force checks still refer to the parent sample. Earlier archives may omit the solver details.
- `GasVirial` needs an unwrapped fixed physical volume. For histories, unwrap trajectories and keep the physical axes continuous before measuring. Recompute live and torque-derived virial measurements to use signature version 2.

| `frame` | Origin and velocity | Additional terms |
| --- | --- | --- |
| `"com"` (default) | Target mass centre, mass-mean velocity, parallel axes | Subtract the mass-mean acceleration of each source. A uniform field contributes zero. |
| `"inertial"` | Specified `center` and constant `frame_velocity`, both zero by default | None |
| `"translating"` | Also specify `frame_acceleration` | Subtract the origin acceleration once. |
| `"rotating"` | Specify `omega` in km/s/kpc and optionally `omega_dot` in (km/s/kpc)² | Use $u=v-V-\Omega\times r$. Include translation, Coriolis, centrifugal and Euler terms. |

`center`, `frame_velocity` and `frame_acceleration` report the physical observer at this instant. `gravity.chart_center` records the starting chart. A change of basis alone does not subtract pattern motion. For an environmental acceleration $a=a_0+Tr$ about the mass centre, $W=\mathrm{sym}(IT^\mathsf{T})$. The acceleration gradient $T$ has units of inverse time squared. Its extensive directions give positive force moments along those directions. Evaluating the actual accelerations also retains nonlinear tides.

```python
from pynbodyext.properties import tensor_virial

x = np.array([[-2., 0, 0], [2., 0, 0]])
u = np.array([[0, -1., 0], [0, 1., 0]])
gradient = np.diag([0.2, -0.1, -0.1])
env = tensor_virial(x, u, [1, 1], x @ gradient.T + [4, 5, 6], axis=[1, 0, 0])
np.testing.assert_allclose(env.projected.W_total, 1.6)
```

## Share the force calculation

Use `GravitationalTorque(id_field="iord")` to retain positions relative to its centre, masses, velocities, IDs and accelerations. A torque vector alone cannot recover the symmetric force moment. `TensorVirial` streams the sources when those particle arrays are unnecessary.

```python
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.properties import GravitationalTorque, VirialFromTorque, VirialResult

forces = GravitationalTorque(id_field="iord", softening="100 pc")
both = Pipeline({"torque": forces, "virial": VirialFromTorque(source=forces)})
result = both(sim)
bins = Bin1D("r", edges=[0, 2, 5, 10])(sim.star)
parts = [
    VirialResult.from_torque(result["torque"], ids=bins.particles_at_bin[i]["iord"],
                             frame="inertial")
    for i in range(3) if len(bins.particles_at_bin[i])
]
```

The same exact `ids` option on `VirialFromTorque` accepts fixed component queries. Keep a common origin, velocity, axes and force fields for additive budgets. Separate mass-centre reductions remove each group's bulk motion and do not generally add. Reusing a subset preserves parent force checks. Missing IDs, duplicated IDs and missing velocities fail explicitly. If different families reuse IDs, track one namespace at a time or use a unique stored identifier. Use direct target masks for changing apertures.

A signature can store only a digest for a large mask or a fitted model's validation arrays. In that case `signature_key` cannot reproduce the inputs. For a stable file-backed snapshot and an open [database](database.md), save the result with `ref = forces.run(sim).save(db)`. Recover the moments with `VirialResult.from_torque(db.fetch(ref).value)` even when the calculator cannot be rebuilt. Keep the original selection and use `model.save(path)` to preserve a fitted field.

### Recover the motion between components

For a component of mass $M$, let $d$ and $u$ be its mass-centre position and velocity relative to a shared inertial observer. Let $A_s$ be its mass-weighted mean acceleration from source $s$ (`source_acceleration`). To express its mass-centred moments in the shared frame, add these terms before summing components.

| $I$ | $\dot I$ | $K$ | $W_s$ |
| --- | --- | --- | --- |
| $M dd^\mathsf{T}$ | $2M\,\mathrm{sym}(du^\mathsf{T})$ | $M uu^\mathsf{T}/2$ | $M\,\mathrm{sym}(dA_s^\mathsf{T})$ |

Use parallel axes and the same force samples. Normalized residuals are nonlinear. Recompute the ratio after adding tensors. The [component test](../tests/test_virial_gravity.py) also reconstructs the full $\sum m ra_s^\mathsf{T}$ from its symmetric part and the measured torque about that origin.

## Time and membership

```python
from pynbodyext.properties import virial_history

# rows maps snapshot numbers to tracked measurements. Missing snapshots use None.
history = virial_history(rows, times_gyr, max_step_gyr=0.25)
print(history.missing_count, history.extra_count, history.changed_mass_count)
print(history.stencil_size, history.valid, history.relative_residual)
```

Use physical ages in Gyr keyed by snapshot number. `rows` can also be a branch StudyTable with `label=...`. Saved result receipts and missing reasons remain on the time axis. Use one tracked product throughout. For `TensorVirial` set `id_field`. With `ParticleSample(ids, fields={"mass": "Msol"})` or assembled trajectories the entire query is the reference. Samples without force data still give kinematic derivatives. To compare forces, sample three acceleration columns with units and pass their names as `acceleration_fields=(ax, ay, az)` in xyz order.

- For tracked virial and torque results the first measured ID set defines membership. Each ID's mass must remain exactly constant. Different particles may have different masses. An aperture exit, missing file, replacement and changing mass have different implications. None by itself measures a boundary flux.
- Use fixed inertial axes or parallel mass-centre axes. `basis[i]` holds the rows mapping common coordinates into the measured axes. The history applies $Q^\mathsf{T} I Q$ and the same conversion to every term. An active transform recorded by current live force measurements requires an explicit basis. Use the identity only for unchanged axes. Transforms already baked into files, samples and old products cannot be inferred. A basis cannot undo moving origins or co-rotating velocities. Inertial origins must follow one constant boost.
- A local polynomial on three neighbouring epochs estimates both derivatives. Five valid epochs give a quartic fit and absolute three-versus-five differences in `I_dot_error` and `I_ddot_error`. Check `condition`, `I_dot_difference` and `I_ddot_from_rate`. Endpoints, missing members, ill-conditioned windows and gaps are never silently filled. Set `max_snapshot_gap` and `max_step_gyr` for the dynamics of interest. A short stencil has no error contrast.
- `history.lhs` is $\ddot I/2$ and `history.rhs` is the instantaneous budget $R$. Their difference is `history.residual`. The denominator `history.comparison_scale` adds $\lVert\ddot I/2\rVert_F$ to `history.scale`. `valid` means the numerical comparison is supported. The error contrast is sensitive to cadence and unresolved evolution. It supplies no confidence interval or stability threshold.

## Fixed physical gas volume

Use one stationary control volume in a fixed, unwrapped inertial chart with zero boost. Select cells inside it while retaining gravity sources outside it. Use the same fixed `center` for volume and boundary terms. `GasVirial(internal_energy_field="u")(sim)` measures volume terms on all gas in the view even if no boundary is available. The detached function `eulerian_virial` accepts an inertial `VirialResult`. For supplied accelerations it requires `gravity_only=True`. Never feed a total hydrodynamic acceleration into this calculation. Measure in fixed axes. `eulerian_history` rejects recorded active snapshot transforms.

```python
from pynbodyext.properties import GasVirial, eulerian_history, virial_surface

# mesh is an outward triangular_surface. Each grid covers both sides of the boundary.
surface = virial_surface(mesh, velocity_grid, density_grid,
                         pressure=thermal_grid, magnetic_field=magnetic_grid)
gas = GasVirial(target=inside_gas, boundary=surface, pressure_field="pth",
                magnetic_field="B", softening="100 pc")(sim)
print(gas.terms.keys(), gas.missing, gas.volume_ratio)
print(surface.coverage.advection["coverage"])
# For a stationary mesh repeated at several epochs
series = eulerian_history(gas_rows, times_gyr)
```

`inside_gas` is a gas-only mask on the full active view or a filter. Use `VirialSurface(source=inputs)` for a Pipeline of `surface`, `velocity`, `density`, `pressure` and `magnetic_field`. As for [surface transport](gas_dynamics.md), supply physical constants, per-face data or Cartesian grids in common axes. The grid defaults are `density` for the mass density and `values` for the others. Use `fields` to override names. Sample gas on a padded shared grid, using mass-weighted velocities and explicitly chosen pressure and magnetic weights. Products of interpolated fields omit unresolved stress correlations.

With outward normal $n$, define $\sigma=-P\mathbf{1}+(BB^\mathsf{T}-B^2\mathbf{1}/2)/(4\pi)$ in Gaussian cgs units and $\Phi=\oint \rho\,rr^\mathsf{T}(v\cdot n)\,dA$. In the absence of mass sources, the fixed-volume first derivative subtracts $\Phi$ from the material rate. Add the following signed terms to $2K+W$ for the comparison with $\ddot I/2$.

| Terms | Signed contribution |
| --- | --- |
| `pressure_volume`, `magnetic_volume` | $-\int\sigma\,dV$ |
| `pressure_surface`, `magnetic_surface` | $\mathrm{sym}\oint r(\sigma n)^\mathsf{T}\,dA$ |
| `advection` | $-\mathrm{sym}\oint \rho\,rv^\mathsf{T}(v\cdot n)\,dA$ |
| `flux_term` in the history | $-\dot\Phi/2$ |
| `feedback` | Symmetric moment of independent extra forces |

Whole cells give volumes $m/\rho$ using positive stored `rho`. Thermal pressure defaults to stored `p`. Alternatively `internal_energy_field="u"` integrates $(\gamma-1)\sum m u$ with default $\gamma=5/3$. Check effective equations of state and unresolved gas phases. Do not include magnetic pressure in the thermal column. A raw magnetic field needs an explicit `magnetic_unit`. Convert cosmological magnetic conventions before use. Choose `magnetized=False` only when omitting magnetism is physically justified.

Inspect `missing` and `partial_rhs`. Supply an independent `feedback_field` or explicitly declare `no_feedback=True`. Confirm `mass_conserved=True` only when there are no internal mass sources or sinks. Flow across the boundary is allowed. Missing faces contribute only on supported area, without rescaling. No comparison uses an incomplete flux. The geometric integral of $rr^\mathsf{T}$ is exact for a constant mass flux per triangle. Field sampling still uses centroids. For a closed mesh each edge-connected shell must have positive signed volume. The reported volume sums these shell volumes independently of the origin used for moments. Check intersections, nested cavities and correspondence to the target separately. Compare `volume_ratio` with unity and refine both grids and faces. Moving boundaries and changing meshes require a different transport equation.

Inspect `series.count`, `series.mass` and `series.boundary_coverage.advection` alongside the separate area fractions for `pressure_surface` and `magnetic_surface`. An unmeasured fraction is NaN. A sampled, nonempty surface with no supported faces has fraction zero. Even without internal sources the enclosed mass can change by boundary flow. The [free expansion test](../tests/test_gas_virial.py) uses $v=x/(t+t_0)$ and $\rho\propto(t+t_0)^{-3}$. The material acceleration vanishes while $\ddot I/2=6I/(t+t_0)^2$.

## Reproduce and challenge the result

```shell
uv run --no-sync python examples/tensor_virial.py --output .cache/virial
uv run --no-sync python benchmarks/compare/tensor_virial.py --particles 200000 --repeats 5
uv run --no-sync python benchmarks/compare/tensor_virial.py --particles 10000 --targets 256 --repeats 3
```

Use a new output directory. The [example](../examples/tensor_virial.py) writes a PNG and an NPZ with units. It checks a rotating harmonic figure, shared stellar and halo forces, and uniform gas accelerating through a tetrahedron. The last case has constant $I$ and nonzero body force exactly offset by the flux derivative. The [benchmark](../benchmarks/compare/tensor_virial.py) checks an independent outer-product sum and the tidal identity, then optionally times gravity and force reuse.

For a simulation, vary the target aperture, source extent, softening and force accuracy separately. Compare fixed cohorts with aperture-selected samples. Repeat on faster outputs and on several surface and volume resolutions. A [linear pressure gradient](../tests/test_gas_virial.py) gives a spatial convergence control. [Rotating figures and gap tests](../tests/test_virial_history.py) check time resolution. Report the supported terms, unmeasured physics and sensitivity alongside every dimensionless residual.
