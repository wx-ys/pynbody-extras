# FEAT-0044: Compose typed bin measurements and value postprocessors

[中文](zh-CN.md) · [Decision](../../adr/0033-bin-measurements-and-posts.md) · [Guide](../../../pynbodyext/calculate/bins/README.md) · [Verification](handoff.md)

## Goal

Implement the approved [third proposal](../SPIKE-0006/en.md) in the existing calculator DAG.
A user can start with `Bin1D`, inspect a value, and turn the same selection into
a replayable calculator by moving the simulation argument to the end.

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", 0, "10 kpc", 40)
grid = rings(sim)
a2 = grid.star["A2"]
q = grid["toomre_q_star"]
peak = rings.profile.bar(pattern_speed=True)(sim.star)

x = Bin1D("x", "-8 kpc", "8 kpc", 128)
y = Bin1D("y", "-8 kpc", "8 kpc", 128)
mass = (x @ y)["mass.sum"]
gini = mass.image.psf(fwhm=0.5).gini()
value = gini(sim.star)
```

The sample is centred and in the disc rest frame. Family selection after binning
retains the existing edges. Passing a family to a recipe determines the edges
on that family. The distinction matters for equal-count bins.

## Acceptance criteria

- [x] A configured `Post` supports `op(source)(sim)` and `op.apply(value)`.
  Binding snapshots static parameters. Operation and dependency versions participate in replay.
- [x] `x @ y` and `x @ y @ z` share the BinND executor. Field types restrict
  `.profile` and `.image`. Test with and without the mypy plugin.
- [x] `@statistic` reduces one bin. `@derived` declares axes, dependencies,
  particle fields and version. Registered names work on existing grids, parameterized queries
  are immutable, and SPH requires an explicit strategy.
- [x] Field recipes materialize their dependencies before the frame is restored.
  Portable columns, profiles, images and records retain the geometry and units needed
  by downstream operations. Saved grids report missing fields.
- [x] Check the shared scientific kernels against existing calculators and the
  independent windowed estimator against patternSpeed 0.6.3.

## Migration

| Existing interface | Additional interface and meaning |
| --- | --- |
| `FourierModes` | `A1` through `A6`, `phase2`, `angle2`, `pattern_speed2` and `queries.fourier(m=...)` on `rxy`. Velocity is optional for photometry |
| `RotationCurve` | `v_circ`, `omega`, `kappa`, `kappa_squared` on `r` or `rxy`. The spherical interior includes mass inside the first edge. Keep `vcirc` and cumulative `enclosed_mass` distinct |
| `VelocityAnisotropy` | `beta` and spherical dispersion components on `r` |
| `ToomreQ` | `toomre_q_star`, `toomre_q_gas` and `toomre_q_rw` on `rxy`. Gravity follows the current selection. Keep the old external-curve dependency |
| `BarStructure` | `.profile.bar()` prepares `A2` and `angle2`. With `pattern_speed=True` the optional `peak_pattern_speed` comes from the strongest annulus |
| `ImageClumps` and image processing | `.image.clumps(...)` shares the segmentation kernel. PSF, smoothing, seeded noise, Gini and M20 use existing image operations |

The [two-fluid thin-disc approximation](https://arxiv.org/pdf/1101.4519#page=4) uses
π for both terms, hence stellar Q is rescaled by 3.36/π. The gas term uses mass-weighted
RMS sound speed. Controlled tests and an AGORA check use prescribed sound speeds.
For the AGORA check only, we supply ideal-gas `cs` with γ = 5/3 from internal energy.
The independent `DehnenBar` property reweights particles inside the selected region.
Its [sampling errors](https://arxiv.org/pdf/2211.00674#page=7) condition on a fixed window.
A supplied `region` bypasses detection.

## Scope

Existing property constructors remain supported. Particle reselection, external gravity
and specialized projection algorithms keep their particle-level entry points.
Linear fitting uses all finite samples with equal weights. New models and classifiers
can declare a `ProfilePost`. Imported plugins appear at runtime. Explicit plugin classes
provide static typing. No general volume processing API is exported.

## Follow-up property migration

The [migration guide](../../../pynbodyext/calculate/bins/MIGRATION.md) covers every package
export and gives executable examples for angular momentum, chemical budgets and projected
velocity moments. Existing constructors share the numerical kernels where the input
definitions match. The optional `select(*keys)` step materializes several named or
parameterized columns with common axes, versions, units and cosmological conversion factors.

- Radial queries include spin, abundances, stellar light and colours, Jeans scales, lensing,
  free fall, gas phases and hydrostatic support. Use continuous half-open spherical
  shells for free fall, CGM and equilibrium. Gravity includes the selected interior mass.
- Maps include LOS kinematics, gas projection, column density and spectroscopic temperature.
  Star formation laws support annuli and Cartesian projections. Scalar particle deposition
  and extrema use the grid dimension appropriate to each algorithm.
- Detached analyses include spin direction, abundance gradients, PSF and aperture
  kinematics, covering fractions, conditional distributions, isophotes and PPV collapses.
  X-ray bands and gas projections can select a physical image from an existing product.
- Keep dynamic upstream inputs, particle reselection, extra coordinate systems and
  multi-object products in their original APIs. Static checks cover dimension-specific
  access, query arguments and result types. Physical applicability remains a runtime check.

## Review criteria

- [x] Reuse `calculate.ImageClumps` across the image plan, plugin view and existing source adapter.
  Give the particle estimator a descriptive `bar_pattern_speed` module and retain `DehnenBar`.
- [x] Replay parameterized profile selections, resolve public hints without eager plotting
  imports and preserve physical image thresholds, kernel widths and fit units offline.
- [x] Check integer and floating boundaries, near-rigid rotation errors, cold spectra,
  mutable weights, plugin versions and read-only SPH transform inputs. Document when to
  [recompute historical values](../../../pynbodyext/calculate/bins/MIGRATION.md).

## Outcome

Typed bin queries and value postprocessors shipped together. See the [migration guide](../../../pynbodyext/calculate/bins/MIGRATION.md) for saved columns.

[PR #84](https://github.com/wx-ys/pynbody-extras/pull/84) merged on 2026-12-20 (`0fd87a8`). [Verification](handoff.md)
