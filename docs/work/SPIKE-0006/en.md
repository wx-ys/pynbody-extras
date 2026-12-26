# SPIKE-0006 · BinND measurements and postprocessing

[中文](zh-CN.md) · [Runnable examples and checks on the current version](handoff.md) · [Current calculator contracts](../../../pynbodyext/calculate/REFERENCE.md)

**The third proposal was approved.** This page preserves the design at review time. See [FEAT-0044](../FEAT-0044/en.md) and the [bin guide](../../../pynbodyext/calculate/bins/README.md) for the implemented scope.

Importing `Bin1D` alone should suffice for profiles, image morphology and batch execution. Three conventions underpin the API.

- `bins[key]` selects a measurement. Each column follows the original grid.
- `.profile` works with a curve or a set of profiles. `.image` works with a selected 2-D map. The object exposing the operation indicates its input requirements.
- Pass `sim` first for measured data or last to run a reusable Calculator.

## Outcome

The design led to [ADR-033](../../adr/0033-bin-measurements-and-posts.md) and [FEAT-0044](../FEAT-0044/en.md). The proposal below records the original alternatives.

[PR #84](https://github.com/wx-ys/pynbody-extras/pull/84) merged on 2026-12-20 (`0fd87a8`). [Verification](handoff.md)

## 1 · First use

Assume a centred, rest-frame, face-on sample containing stars and gas with sound speed `cs`. The four positional arguments remain field, minimum, maximum and bin count.

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", 0, "10 kpc", 40)
r = rings(sim)
r["toomre_q_star"].plot()
r["toomre_q_gas"].plot()
r["toomre_q_rw"].plot()
r.star["A2"].plot()
bar = r.star.profile.bar(min_bins=3)
fit = r["v_circ"].profile.fit(model="linear")
```

`r.star` keeps the original edges. `A2` is a single curve with an axis. Bar detection also needs orientations and annulus boundaries, so start from `r.star.profile`. A fit needs only the selected circular-speed curve, so start from `r["v_circ"].profile`. For Q the key identifies the tracer and the current selection of `r` supplies gravity.

### Select a column for imaging

```python
x = Bin1D("x", "-8 kpc", "8 kpc", 128)
y = Bin1D("y", "-8 kpc", "8 kpc", 128)
xy = x @ y

image = xy(sim.star)["mass.sum"].image
print(image.gini(), image.m20())
blurred = image.psf(fwhm=0.5)
clumps = blurred.clumps(threshold="1e5 Msol", min_pixels=5)
blurred.display.draw()
```

This measures stellar mass morphology. Use the corresponding band flux for photometry and set `surface_brightness=True` for surface brightness. Both axes are in kpc, so `0.5` means 0.5 kpc. `image` remains an `ImageData`. Existing calls such as `image.process.morphology.gini()` and `image.process.psf.convolve(...)` continue to work.

### Move sim to the end for a batch

```python
mass = xy["mass.sum"]
p = mass.image.psf(fwhm=0.5).gini()
g = p(sim.star)

detect = rings.profile.bar(min_bins=3)
bar = detect(sim.star)
q = rings["toomre_q_star"](sim)
```

`p` is a Calculator. Use it in a Pipeline or inspect receipts with `p.run(sim.star)`. `rings(sim).star` selects stars after fixing the edges. `rings(sim.star)` selects first. Edges are fixed here, but equal-count bins can differ.

## 2 · The underlying Post contract

Use `p = PostType(**settings)(upstream)`. Like a decorator, it wraps a Calculator in another node. Wrappers can be chained. `p(sim)` runs the existing DAG. The same image operation can be expressed explicitly.

```python
from pynbodyext.calculate import Gini, PSF

blur = PSF(fwhm=0.5)
score = Gini()
p = score(blur(mass.image))
g = p(sim.star)

g_now = score.apply(blur.apply(image))
```

| Expression | Meaning and return value |
| --- | --- |
| `op = PSF(fwhm=0.5)` | Immutable reusable `ImagePost[ImageData]` configuration with no source bound yet |
| `op(source)` | Accept a Calculator with a compatible public output. Construct a single-source node without executing |
| `op.apply(value)` | Evaluate on a measured value. Share validation and `process(value)` with the bound path |
| `op(source)(sim)` | Return the public value. `op(source).run(sim)` returns the full Result |
| `mass.image.psf(...).gini()` | A shortcut constructing the same nodes with identical normalized signatures and dependencies |

**Configuration and execution.** [Calculator](../../../pynbodyext/calculate/nodes/mixins.py) already uses `__call__` to run on a snapshot. [PostprocessorBase](../../../pynbodyext/calculate/nodes/postprocessors.py) requires a single dynamic `source=` at construction. Keep both contracts. Introduce `Post[In, Out]` with static settings and `process(value: In) -> Out`. Binding creates a generic `BoundPost(PostprocessorBase[Out])` adapter holding the source, operation ID, version and normalized parameters. For `op(value)` suggest `op.apply(value)` to avoid guessing intent from callability.

**Permitted data.** Read only declared, materialized values, boundaries, units, validity masks and provenance. Produce scalars, records, labels, curves, new images or other encodable products. Fits can span bins and output geometry can change. Postprocessors may not modify inputs, reach particles through `.bins.sim`, trigger lazy measurements, run upstream calculators, access storage or draw. Raw `Result` and `RecordRef` are invalid sources. Combine dynamic inputs with a named Pipeline. Keep the scope, cleanup and receipt rules of [ADR-014](../../adr/0014-dag-value-postprocessors.md).

```python
from pynbodyext.calculate import Pipeline

both = rings.with_active(["toomre_q_star", "toomre_q_gas"])
obs = mass.image.psf(fwhm=0.5)
shape = Pipeline({"gini": obs.gini(), "m20": obs.m20()})
values = shape(sim.star)
```

Both metrics use the same `obs`, so a common scope needs one convolution. Explicit `with_active` saves several columns or shares a grid and retains its replacement semantics. Independent projections need not be fused. `both(sim)` shares the rotation curve on one grid.

## 3 · Dimension, field types and completion

Keep one [BinND executor](../../../pynbodyext/calculate/bins/executor.py), one grid cache and one archive format. If exported, `Bin2D(x, y)` and `Bin3D(x, y, z)` are typed constructors for `x @ y` and `x @ y @ z`. Retain `BinND` signatures and runtime identity. Use existing classes for runtime type checks and count actual axes for dimensionality.

| Construction | Public grid type | Scalar field type | Completion |
| --- | --- | --- | --- |
| `Bin1D(...)` | `Bin1DResult` | `Field1D` | Multi-column operations such as `.profile.bar` on the grid, curve operations such as `.profile.fit` on a field |
| `x @ y` | `Bin2DResult` | `Field2D` | `.image` on a selected field. No default map on the grid |
| `x @ y @ z` | `Bin3DResult` | `Field3D` | Neither of the preceding capabilities. Reserve `.volume` until volume operations exist |
| `BinND(dynamic_axes)` | General `BinNDResult` | General field | Common capabilities until a checked narrowing such as `as_1d()` or `as_2d()` |

1. **Static views.** Carry the scalar field type through generics. Overload `@` for 1+1, 2+1 and 1+2. Retain dimension through grids, subselections, archives and field Calculators. `grid[key]` returns a field and `plan[key]` a field Calculator with matching methods. `BinQuery[T]` specifies output T. Preserve concrete types through `filter`, `transform`, `with_active` and geometry-preserving `in_units`. Live grids and archives have different capabilities. Archives cannot select particles with `.star`.
2. **Strict completion.** The current [BinsArray](../../../pynbodyext/calculate/bins/arrays.py) base already exposes `image` and grids forward attributes to snapshots. Adding `Literal[1]` alone leaks completions. Use narrow protocols or shipped declarations for query results. Preserve NumPy operations, units, geometry and `plot`. Only a 2-D field declares `image`. Keep the runtime `BinsArray.image` property and existing bridge annotations. Prevent `__getattr__ -> Any` from hiding mistakes. Test interoperability with explicit `BinsArray` parameters and distribute `py.typed` with the wheel.
3. **Runtime.** Check `shape_bins`, axis count and order, complete scalar fields, physical axes and units. `(nr, nmodes)` contains mode vectors. Slices, transposes and reductions losing grid geometry cannot be used as the original map. `ndim=1` does not imply `rxy`. `Bin1D("r", alias="rxy")` still gives spherical shells. Filter the catalog and validate at execution. Completion promises dimension. Physical eligibility depends on actual geometry.
4. **Acceptance.** The [type example](handoff.md) demonstrates expressibility only. Verify mypy and editor completion on the installed package including legacy annotations, arithmetic, scopes, dynamic axes and offline loading. Arbitrary named Pipeline dictionaries currently lose branch-specific types.

## 4 · Discoverable derived keys

A derived measurement is a reusable field on the same grid. It may depend on measured columns or declare selected particles, cell members or gravity from the entire selection. Grid correspondence and explicit dependencies matter more than matching `nbins` by coincidence. Each key identifies one column. One numerical kernel can produce related columns.

| Proposed default key | Conditions | Definition |
| --- | --- | --- |
| `A2`, `phase2`, `angle2` | 1-D `rxy`, current selection | Second-harmonic amplitude, coefficient phase and physical orientation. Keep `exp(−imφ)`, hence `angle2 = −phase2 / 2` |
| `pattern_speed2` | Same, plus velocities | Fixed-membership annulus rate. Amplitude and orientation alone need no velocity |
| `v_circ`, `omega`, `kappa` | 1-D `r` or `rxy` | Default spherical RotationCurve model. The existing `vcirc` retains its own definition |
| `beta`, `sigma_r`, `sigma_theta`, `sigma_phi` | 1-D `r` | Spherical dispersions and anisotropy after subtracting shell means. Exclude the origin. Zero radial dispersion makes β undefined |
| `toomre_q_star` | 1-D `rxy`, stars | Classical stellar Q with factor 3.36 |
| `toomre_q_gas` | 1-D `rxy`, gas | Mass-weighted RMS sound speed, default `cs`, with factor π |
| `toomre_q_rw` | 1-D `rxy`, both components | Proposed two-component thin-disc approximation pending review. Name the method to avoid automatic formula changes |

**Two components.** Start with [Romeo & Wiegert 2011, equations 1 and 6–7](https://arxiv.org/pdf/1101.4519#page=4). Use common radii and κ from the same gravitational selection, with separate surface densities. Both components use `qᵢ = κσᵢ/(πGΣᵢ)`, hence `q★ = (3.36/π) × toomre_q_star`. Set `W = 2σ★σg/(σ★²+σg²)` and `1/Q = 1/min(q★,qg) + W/max(q★,qg)`. The suggested first implementation uses RMS sound speed as a thermal gas support proxy and records that choice. Turbulence, thickness and other models need explicit choices and separate validation. Missing required fields raise errors. Undersampled or zero-mass components and undefined κ yield NaN. Do not silently substitute another key.

**Tracers and gravity.** `r["toomre_q_star"]` uses gravity from the current full selection with stellar kinematics and surface density. `r.star["toomre_q_star"]` uses only stellar gravity. Preserve explicit Calculator dependencies for independent rotation curves.

**Defaults first.** `r.queries.names()`, `r.stat.keys()` and interactive bracket completion share the catalog. `describe` explains axes, required particle fields, units, defaults, eligibility and dependencies without measuring anything. Register a finite set of Fourier shortcuts for modes 1…6. Use named arguments to construct non-callable query values for other modes or settings.

```python
mode = rings.queries.fourier(m=4, min_particles=20)
r.star[mode.amplitude].plot()
a4 = rings[mode.amplitude](sim.star)

mid = rings.queries.rotation_curve(method="midplane", softening="0.1 kpc")
r[mid.v_circ].plot()
r.queries.describe("toomre_q_rw")
```

`mode.amplitude` describes a typed query without binding particles. `r.star[mode.amplitude]` and recipes resolve the selection at use. Equivalent defaults and shortcuts share definitions and cache entries. Select by physical mode number and restore each curve as a contiguous axis-aware array. Retain the legacy multi-mode layout.

## 5 · Profile and image Post extensions

| Entry | Public value prepared for the operation | Examples |
| --- | --- | --- |
| `r["v_circ"].profile` | Single-curve `ProfileData` with x, y, bounds, units, mask, gaps and provenance | Fitting, extrema, slope, shape classification |
| `r.star.profile` | Multi-column `ProfileData` with named fields on the same grid and selection, prepared from declared requirements | Peak-ring detection, joint classification |
| `xy(sim)["mass.sum"].image` | Single `ImageData` with orientation, bounds, units and history | PSF, smoothing, Gini, M20, segmentation, clumps |

**Profiles.** `.profile.fit(model="linear")` operates on a single field. Define valid samples, fit interval, weights and gap handling for a linear baseline. Return slope, intercept, units, validity mask and status. Indicate why covariance is unavailable. Version model and classifier definitions. Anonymous callbacks cannot be part of replayable recipes. `.profile.bar()` is available on 1-D grids only. `PeakBar` declares `axis="rxy"` and `requires=("A2", "angle2")`. Add `pattern_speed2` only with `pattern_speed=True`. Expand the shortcut to `PeakBar(...)(rings.profile.select(...))`, deriving selection from requirements. For live data use the same selector to prepare inputs before `apply`. Missing offline angles produce a missing-key error. Every ProfilePost declares whether it consumes one curve or named columns.

**Images.** On a field recipe `mass.image` is an `ImagePlan` producing `ImageData`. Image transforms such as `psf` allow further image operations. `gini`, `m20` and `clumps` produce distinct types with their own consumers. Reuse [image processing](../../../pynbodyext/plot/image/REFERENCE.md) through common low-level functions. `plot.image` works with values and [never imports calculate at runtime](../../../tests/test_image_boundary_contract.py). Adapters in `calculate.bins` lazily import image functions. Keep drawing in `image.display`.

[ImageClumps](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/clumps.py) already extends PostprocessorBase. Preserve `source=`, `field=` and projection dictionary support. Extract a shared lower-level segmentation function. `.image.clumps(...)` directly consumes a selected map and returns `labels/count/gini/m20`. Zero marks the background, label i corresponds to row i−1, and threshold units, 4/8 connectivity and minimum size are preserved. Keep `ParticleClumps` at the particle level.

**Geometry and masks.** Convert binned fields and matching masks from `(x,y)` to `(row=y,column=x)` once, including square grids. Keep ordinary images in row order. Gradually support replay for smoothing, PSFs, seeded noise, segmentation and adaptive partitioning. Convert physical widths to the respective axis units, then apply `(dy,dx)` pixel scales once. Reject unsupported nonuniform or gapped geometry. Record kernels, normalization, boundary policies, masks and seeds explicitly. `ImageOp` history alone is insufficient.

Gini uses absolute flux. M20 needs nonnegative flux and comparable coordinate units. Retain ties at the 20% boundary. Exclude nonfinite values and retain finite zeros. In the [measured example](handoff.md), Gini changes from 0.1875 to 0.675 if three empty cells count as zeros. Filling before convolution requires `count` on the same grid and selection. Fill only where `count == 0`. Use a named Pipeline to carry both inputs for a batch.

**Types after composition.** Share the same execution logic. The general binding type of `Post[In, Out]` is `Calculator[Out]`, where Calculator describes the public value. For PSF and custom image transforms, specialize binding to `ImagePlan` through `ImageTransform(ImagePost[ImageData])`. Use the same pattern for curve transforms. `Gini` returns `Calculator[float]` with no image methods. Adapt geometry at `.image` or `.profile` entry and pass the resulting value downstream.

### Authors implement process

```python
from dataclasses import dataclass

import numpy as np
from pynbodyext.calculate import ImagePost, ProfilePost, ProfileData
from pynbodyext.plot.image import ImageData

@dataclass(frozen=True)
class FinitePixels(ImagePost[int], name="finite_pixels", version=1):
    def process(self, image: ImageData) -> int:
        return int(np.isfinite(image.data).sum())

@dataclass(frozen=True)
class IsRising(ProfilePost[bool], name="is_rising", version=1):
    def process(self, curve: ProfileData) -> bool:
        y = np.asarray(curve.y)
        return bool(y.size >= 2 and np.isfinite(y).all() and (np.diff(y) > 0).all())

n = FinitePixels().apply(image)
n_job = FinitePixels()(mass.image)
flag = IsRising()(rings["v_circ"].profile)(sim)
```

- Register concrete subclasses as candidates in `__init_subclass__` when their module is explicitly imported. This precedes `@dataclass` processing, so defer validation of settings and signatures until first resolution after class decoration. Skip abstract classes. Deduplicate by input type, stable ID and version. Reject short-name conflicts. Import trusted plugins explicitly in execution and replay processes. Never load code from recipe paths.
- `ImagePost.available()` and `ProfilePost.available()` expose names, parameters, input requirements and result types at runtime. A third-party class such as `FinitePixels()(...)` is usable directly with static types. Declare built-in shortcuts explicitly and check them against the catalog. Runtime registration alone cannot give an editor arbitrary new methods. Optional plugin namespace stubs can cover that use case without modifying every array.
- For discovery on the object, reserve a single `.post` namespace for extensions. After loading the plugin, `image.post.finite_pixels()` evaluates immediately and `mass.image.post.finite_pixels()` constructs a node. List applicable names with `dir(image.post)`. Use `.profile.post` for curves. Install the bridge through the existing view registry from the upper layer on first third-party image post registration. Preserve default views on bare image imports. The shortcut and class share one operation ID.
- Preserve `ImageData.register_ops` for image views and `ImageOp` for history. Neither implies an executable plugin. Interactive operations without a stable identity may not enter replayable recipes.

## 6 · Separate extension points for statistics and derived fields

```python
from pynbodyext.calculate import derived, statistic

@statistic(version=1)
def spread(values):
    return np.ptp(values)

@derived(version=1, requires=("count",), ndim=1, axis="rxy")
def populated(grid, *, minimum: int = 10):
    return grid["count"] >= minimum

r["mass.spread"].plot()
r["populated"].plot()
r[populated(minimum=20)].plot()
```

`@statistic` handles one-bin reductions. This example preserves input units, returns NaN on empty bins and rejects undeclared weights. `@derived` declares geometry and dependencies. Defaults supply a string key, while explicit arguments build a frozen query value. Keep `@BinNDResult.derived`, `@Bin1D.derived` and `BinStatisticBase` compatible. Legacy decorators return the original function. The current `Bin1D.derived` forwards registrations, so existing callbacks cannot all be presumed one-dimensional.

| Location | Change |
| --- | --- |
| [Registries](../../../pynbodyext/calculate/bins/registries.py) and [extensions](../../../pynbodyext/calculate/bins/extensions.py) | Unify default definitions across lookup, discovery, dependencies, signatures and preflight. Isolate test catalogs. Registering the same definition is idempotent. Reject collisions and ambiguities such as `p16` |
| [Result](../../../pynbodyext/calculate/bins/result.py) and [queries](../../../pynbodyext/calculate/bins/query.py) | Move built-ins into statistics, geometry, dynamics and Fourier modules in `calculate/bins/builtins/`. Explicitly load a lightweight manifest after core types are ready. Delay heavy imports. Legacy properties call down to the same kernels. A fresh process importing only Bin1D discovers all built-in keys |
| [Statistics](../../../pynbodyext/calculate/bins/statistics.py) and [SPH](../../../pynbodyext/calculate/bins/sph_render.py) | Preserve `field.transform.stat@weight` and `.density`. Declare units, weights, empty values, vectorization, chunk merging and SPH kernels separately. Multiply a weighted sum and its units by the weight once. Inheritance alone cannot enable SPH |
| [Bin nodes](../../../pynbodyext/calculate/bins/nodes.py) | `plan[key]` accepts only strings and query descriptions. Disable implicit integer iteration. Preserve existing live selections and per-bin callbacks. Distinguish query descriptions from callables and filters |
| [Postprocessors](../../../pynbodyext/calculate/nodes/postprocessors.py) | General Post and binding live in nodes. Geometry-specific ProfilePost and ImagePost adapters belong in bins. Existing properties keep signatures and reuse pure functions. Enforce [package boundaries](../../../tests/test_package_layers_contract.py) |

### From keys to replayable results

1. Resolve and normalize defaults, parameters, algorithms and dependency versions. Validate dimensions, actual `axis.prop`, geometry, units, particle columns and membership scope. Report dependency cycles with paths. Exclude −1 from bin indices. Use explicit full-selection inputs for gravity. Explain missing inputs through the catalog.
2. `rings[key]` and multi-column `select` retain existing `active` order on a clone, append missing dependencies and materialize before transform rollback. Live results may evaluate lazily. Prevent reverted particles from masquerading as the original frame. `saved[key]` only reads archived fields. A bare `rings(sim, store=...)` can hit an archive missing new fields. Put required fields in the recipe.
3. Cache by selection, geometry revision, backend settings, normalized parameters and dependency versions. Commit a shared group only after all shapes and units validate. Measure changes invalidate dependent subselections and held SPH views. Cache optional rates separately from default fields.
4. [ValueCodec](../../../pynbodyext/calculate/store/codec.py) currently encodes standalone BinsArray values as ordinary arrays. Recognize grid-aware fields before normal arrays. Round-trip isolated fields, ProfileData, ImageData and records with versions. Save required columns, edges, units, masks and provenance without particle references. Encode inner arrays normally. Full archives follow [ADR-025](../../adr/0025-readable-keys-and-bin-values.md). Display names and `#2` suffixes never define identity. Do not infer geometry lost from old arrays.
5. Preflight the adapter and operation IDs, versions and dependencies across the graph. Unknown plugins may leave readable data but cannot execute. Keep arbitrary functions and instances out of signatures. Preserve unchanged legacy keys, `bin_query_version=1` and historical receipts. Include dependency versions for new queries and custom statistics. Version scientific changes separately.

## 7 · Scientific migration inventory

| Existing API | Proposed split and invariants |
| --- | --- |
| [FourierModes](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/bars.py) | A 1-D `rxy` derived group. Keep exact azimuths, positive-mass counts, axis exclusion, complex coefficients, amplitude, phase, orientation and the two optional rates. `pattern_speed=False` never reads velocities. Mode zero has no direction |
| [ToomreQ](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/dynamics.py) | Separate tracer surface density and kinematics from the mass model. Default same-grid Q is one column derived from the tracer and rotation curve. Stars use σR κ/(3.36 G Σ), gas uses mass-weighted RMS sound speed and π. Include central mass in density and exclude undefined radial motion. Keep `ToomreQ(..., rotation_curve=curve)` for external curves. Check physical bounds and frame. Never differentiate across gaps |
| RotationCurve, VelocityAnisotropy | Strict spherical mass inside each 3-D midpoint includes the interior below the first bin. Midplane gravity uses four signed inward force samples. Preserve distinct definitions of `vcirc` and cumulative `enclosed_mass`. Derive spherical dispersions and β on `r` only |
| [SpinProfile](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/spin.py), [AbundanceProfile](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/abundance.py) | Expose binned angular momentum and element budgets. Postprocess known vector angles and abundance gradients. Retrograde fraction still requires individual projections. Keep integrated measurements |
| [ProjectedKinematics](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/kinematics.py), ColumnDensity, GasProjection | Extract reusable weights, velocity moments and projected fields. Postprocess apertures, covering fractions and observations. Mix flux and both velocity moments together under a PSF and preserve cold-stream precision |
| EllipsoidProfile, LensingProfile, FreeFallProfile, ParticleDeposit | Preserve specialized particle steps for iterative membership, extra inner mass, global gravity and deposition across cells. Move only operations with complete inputs |
| ImageClumps, ConditionalDistribution, CoveringFraction | Already postprocessors. Extract common validation first. Preserve lazy access in legacy recipes. Bind the required measurements explicitly for new recipes and keep the additive input requirement for conditional distributions |
| PPVCube, ChunkedProfile, RadialTransport | Preserve spectral deposition, chunk merging and shell endpoint conventions. Reuse lower-level reductions and geometry first. Postprocess integrated spectra, position–velocity maps and summaries |

## 8 · Inside the two bar methods

**Use an independent PropertyBase for DehnenBar.** It builds a specialized profile of overlapping radial windows and returns to particles after region selection. A conventional `Bin1D("rxy")` is unnecessary as a prerequisite. Keep distinct names and method metadata.

```python
from pynbodyext.properties import DehnenBar

peak = rings.profile.bar(pattern_speed=True)(sim.star)
window = DehnenBar()(sim.star)

if peak.detected:
    print(peak.peak_pattern_speed)
if window.detected:
    print(window.pattern_speed, window.pattern_speed_error)
```


Reuse the m=2, modulo-π, gap and minimum-ring rules of [bar_structure](https://github.com/wx-ys/pynbody-extras/blob/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771/pynbodyext/properties/bars.py). The old `BarStructure(source=FourierModes(...))` keeps all fields and defaults. The proposed `profile.bar()` returns `detected=False` on non-detection. It measures morphology by default and names the optional rate `peak_pattern_speed`.

**Independent Dehnen path.** [Appendix A](https://arxiv.org/pdf/2211.00674#page=7) describes windowed statistics and uncertainty propagation. Appendix B detects bars using A₂. The [0.6.3 reference implementation](https://github.com/WalterDehnen/patternSpeed/blob/b869f301ed93d2d0d09ca479dfb2603584e3ab75/patternSpeed.py#L911-L1116) changed the detector. Use that version as a numerical reference for independent implementation without a pandas runtime dependency.

The four steps are testable functions inside a single Calculator. Save intermediates on diagnostic requests. The second and fourth steps could later be exposed as independent Posts if needed.

1. `analyse_disc` sorts the selected particles by R². Retain overlapping index intervals, physical bounds, representative radii, surface density, mode amplitudes and orientations, the sample median radius and frame and selection metadata. To repeat detection offline, store `R²[j-1]` and `R²[j]` for each possible endpoint `j = (i0 + i1) // 2`. BinND assigns one cell per particle and cannot express overlapping membership. Keep this step distinct from ordinary annuli. Verify both default azimuthal FFT and `oldCode=True` direct harmonics with per-window errors.
2. `find_region` reads the window table only. S is the Euclidean norm of even amplitudes minus that of odd amplitudes. Use the search radius, strength, phase spread, minimum particle count and radial extent. Rm is the geometric mean of the radius at peak S and the radius at peak ΣRS inside the region. Use the integer index midpoints of the first and last accepted windows as endpoints of `[i0, i1)`. Count by index difference to avoid double counting. Check radial extent using `R[i0]` and `R[i1-1]`. Repeat detection offline.
3. `window_moments` is an explicit particle measurement dependent on the region. A fixed region is also allowed. Verify selection, frame and ordering. Revisit the chosen interval once. Use the reference convention for inferring boundaries from adjacent R² values. With Re the boundary on each side, `q=(R²−Rm²)/(Re²−Rm²)` and `W=2(1−q)²(1+2q)`. Include `dW/dt=(dW/dR²)·2(x vx+y vy)`. Store N, the mean and the full sample covariance of per-particle `(μW, C, S, dC/dt, dS/dt)`, with `C+iS=μW exp(i m φ)`. Distinguish the sine component here from the detection score.
4. `propagate_errors` reads only these moments. Compute `ψ=atan2(S,C)/m` and `Ω=(C·dS/dt−S·dC/dt)/(m(C²+S²))` from the means. Divide the sample covariance with denominator N−1 by N and propagate through the Jacobian. Return `detected`, `R0/Rm/R1`, `angle`, `angle_error`, `pattern_speed`, `pattern_speed_error`, `angle_speed_correlation`, method and version. The reference names are `psi/psi_e/Om/Om_e/corr`. Compare orientations modulo 2π/m and use rad and km s⁻¹ kpc⁻¹. Skip particle integration on non-detection. Distinguish weak signal, too few particles and zero variance. Errors are conditional on a fixed window and exclude region, centring and orientation systematics.

For 0.6.3 parity, use modes 1…6, primary window particle parameters 4,000 and 32,000, 0.05 dex and overlap depth 3. Search inside 2.4 times the median radius. Use a peak floor of 0.1, an extension threshold of 0.025, 10° spread, at least 0.2 dex and 50,000 particles. Match the [source defaults](https://github.com/WalterDehnen/patternSpeed/blob/b869f301ed93d2d0d09ca479dfb2603584e3ab75/patternSpeed.py#L288-L300). Include all scientific settings in signatures, especially FFT versus direct harmonics. Compare angles, rates, both errors and correlation with identical bounds before testing automatic detection.

The [synthetic comparison](handoff.md) has identical Fourier outputs to tolerance and two peak-ring rates of 10. The windowed rates are 9.939296 and 10.060704. The existing profile loses this information. Stored joint moments suffice for the same window and mode. A different window or mode requires corresponding moments or particles.

## 9 · Delivery order and acceptance tests

1. **Contract tests and review record.** Turn the [handoff](handoff.md) counterexamples for duplicate registries, stale number density, algorithm overrides and SPH subclasses into failing tests. Check Bin1D alone in a fresh process, external registration and [import cost](../../../tests/test_bins_import_weight.py). Unify the catalog and separate built-in definitions before broad property migrations.
2. **First working chain.** Implement Post binding, typed views, projections, portable encoding and 2-D mass → PSF → Gini. Compare direct evaluation, execution, archive reads and recipe reconstruction. Cover square, rectangular and uneven grids, masks, orientation and fixed seeds. Test custom ImagePost and invalid inputs.
3. **Profiles.** Prioritize Fourier → peak ring, single-field fitting and multi-column ProfilePost. Check one measurement per group, morphology without velocities, missing saved columns, incorrect axes and gaps. Migrate RotationCurve, VelocityAnisotropy and both existing Q measurements. Compare all fields against [dynamics](../../../tests/test_disc_dynamics.py) and [bar tests](../../../tests/test_bar_modes.py). Check RW component exchange, equal dispersions and missing components separately.
4. **Independent Dehnen validation.** Compare fixed-window finite differences, both reference paths, automatic regions, correlations, retrograde motion, non-detections and degeneracy. Add a real disc comparison. Preserve legacy peak-ring field names.
5. **Migrate incrementally.** Preserve constructors, exports, legacy layouts and reconstructible signatures. Test [signatures](../../../tests/test_bin_signature.py), [archives](../../../tests/test_saved_bins.py), transform cleanup, [postprocessors](../../../tests/test_postprocessors.py) and third-party upgrades. Run `make check` and `make test-all` for public changes. Compare particle passes, cache memory and file sizes. Review any removal of compatibility APIs separately.
