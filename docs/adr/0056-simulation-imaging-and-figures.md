# ADR-056 · Simulation imaging and Matplotlib figures

[简体中文](0056-simulation-imaging-and-figures.zh-CN.md) · SPIKE-0007 · [Evidence](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/SPIKE-0007/handoff.md) · [Issue #118](https://github.com/wx-ys/pynbody-extras/issues/118)

**Accepted · 2026-12-23** for FEAT-0068.
The maintainer approved the layer order, the single deferred display import
and the pixel convention. During development the old implementation submodule
paths may be removed. Preserve useful package exports and measurement identities.
Historical Python pickles or imports of relocated files have no compatibility guarantee.

## Decision

Keep `pynbodyext.viz` as the user entry point. Split work at a **measured image**.
A simulation workflow should be able to stop at an array, save it or run a PSF.
A figure should be drawable from those saved values with no snapshot, ray tracing
or calculator execution. One orthographic view spanning 40 × 20 kpc at 800 × 400
samples yields 50 pc per pixel along both axes, whatever the figure size or DPI.

```mermaid
flowchart LR
    P["Particles"] --> B["Bin2D or direct SPH"]
    B -->|Field2D.image| I["ImageData"]
    P -->|3-D deposition| V["Volume"]
    V --> C["Camera + View"]
    M["Voronoi or leaves"] --> C
    C --> O["Observation"]
    O -->|image or band| I
    A["Array + edges or saved image"] --> I
    I --> D["data[y, x] or processing"]
    I --> F["Panels and artists"]
```

The diagram shows value flow. A Calculator supplies a plan until evaluated.
A multi-output `Observation` carries its camera and projections alongside
the maps. Preserve it when world positions, detector links or replay matter.

### How the same figure consumes different measurements

This is **current API** for an already selected gas sample in a common frame.
The [worked check](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/SPIKE-0007/en.md) supplies the inputs.

```python
bins = (x @ y)(gas)
maps = {
    "Binned": viz.image(bins, key="mass.sum.density"),
    "SPH": viz.image(bins.sph_render(wrap=False)["mass.density"]),
}
request = viz.view(camera).integral("rho", name="column")
scene = viz.scene(gas).voronoi(fields=("rho",))
obs = scene.observe(request)
maps["Voronoi"] = obs.image("column")
array = maps["Voronoi"].data
grid = viz.panels(maps, shared=True, unit="Msol kpc^-2")
```

Sharing a scale requires compatible quantities. It makes no assertion about
matching particles, depths, sampling measures or spatial registration.

## 1 · What fixes the numbers

| Input and owner | Geometry and statistic | Product |
| --- | --- | --- |
| [BinND](../../pynbodyext/calculate/bins/README.md) | The selected axes and their edges define membership. Axes can be uneven or non-spatial. A 2-D sum divided by area is a surface density only for spatial axes. | `Field2D.image` or `MapJob.image` → `ImageData` or `ImagePlan`. Use three axes for a volume. |
| [Direct SPH](../../pynbodyext/calculate/bins/sph_render.py) | A live bin result supplies distinct, uniform spatial axes in one length unit. Include kernels reaching the grid from outside. The default uses centre samples. Keep `sampling="pynbody"` explicit. | Batch `sph_render.query`, then adapt the selected fields. A 2-D kernel projection has no camera depth cut. |
| [Cartesian deposition](../../pynbodyext/viz/scenes.py) | `viz.scene(gas).grid(method="sph", ...)`, NGP or CIC fixes a 3-D box and spacing. A subsequent camera defines a second sampling grid. | A volume followed by a slice, projection or observation. Preserve both resolutions. |
| [Shared rays](../../pynbodyext/imaging/volume/_observation.py) | Cartesian cells, Voronoi cells and measured adaptive leaves supply ordered segments. Integrate by length, or form moments with `weight × length`. Share crossings within a batch. | `project` gives one map. `observe` gives named maps and optional linear bands. Preserve eager-only leaf support. |
| [Transfer](../../pynbodyext/imaging/volume/transfer.py) | Gas emission, absorption and foreground stellar attenuation depend on ordering. Transfer settings affect linear bands and the request signature. | `RenderResult` or named linear channels. Opacity never truncates scalar integrals. Display stretch is terminal. |

Preserve [the weighted query contract](0054-weighted-query-contract.md).
Particle `p50` uses historical interpolation, particle `icdf50` and ray `p50`
use inverse distributions over their respective measures. Keep field-specific
finite support and zero denominators. Reject unsupported requests before work.
For oblique particle maps require an explicit frame transform and selection, or
choose a volume and a camera. Never infer a finite slab from 2-D bins or crop
Voronoi generators to the visible rectangle.

- `Camera` owns the world centre or observer, normal, north, projection, width
  or angular field, depth, applicable near distance and `(nx, ny)`. `View` owns
  names, fields, weights, reductions, vectors and optional transfer. Use the
  existing [camera](../../pynbodyext/util/camera.py) and [request](../../pynbodyext/calculate/bins/observations.py).
- `ImageData` holds a scalar `(ny, nx)` array, edges or extent, axis and value
  units, labels, conversion context and operation history. Convert bin orientation
  once by type, including masks on square bins. Raw images default to row order.
  Explicit edges win. Preserve NaN, field coverage, render coverage and
  transmittance separately. A bare array carries no world registration.
- Keep PSF, noise, smoothing, resampling and image measurements on the data
  side. Use the same functions for direct values and bound Posts. A style
  change must never alter a scientific array or its calculator signature.

## 2 · How to draw and zoom

Split [panels](../../pynbodyext/viz/_panels.py) and [layers](../../pynbodyext/viz/layers.py)
by responsibility. The `plot.panels` package receives named measured
images. `viz.panels` adapts observations, windows and mappings, validates camera
registration and delegates. Keep `Panel.ax`, `Panel.artist`, `PanelGrid.axes`
and caller-owned axes. Only explicit `link_ray` may query the supplied source.

| Module | Responsibility |
| --- | --- |
| `plot.panels.layout` | Resolve panel IDs separately from field names so a field can appear twice. Accept named axes or create a grid. Preserve caller limits, labels and reversed axes. |
| `plot.panels.scales` | Resolve `MapStyle`, display units and limits per group. Convert with each image's cosmological context. Share one fitted norm and colour map per group. Bind its bar to the actual artist. Keep `shared=True` as the single-group case. |
| `plot.panels.layers` | Axis labels, ticks, text, scale bars, apertures, boxes, contours and screen vectors. Use `imshow` on regular grids and `pcolormesh` on uneven grids. Return Matplotlib handles. |
| `plot.panels.insets` | Create inset axes with `Axes.inset_axes` or accept existing axes. Show a region, mark its footprint and connect the two axes. Reuse the parent scale by default. |
| `viz` adapters | Project world markers with the recorded camera, validate units and edges, translate tile indices and manage interactive queries, recordings and preview lifetimes. |

**Layout API.** Compare two epochs in rows and two quantities in
columns. Here `early` and `late` are mappings of measured `ImageData`.
The independent plotting entry point needs no calculator. Each group lists
panel IDs with compatible values and uses a single colour bar. Reject duplicate
memberships, incompatible units or conflicting per-panel styles before drawing.

```python
from pynbodyext.plot.panels import draw

grid = draw(
    {"s0": early["column"], "v0": early["velocity"],
     "s1": late["column"],  "v1": late["velocity"]},
    ncols=2, scale_groups=[("s0", "s1"), ("v0", "v1")],
)
grid["s0"].scalebar("5 kpc")
grid["s0"].aperture("1 kpc", center=(0, 0))
grid["v0"].ax.tick_params(direction="in", top=True, right=True)
```

Distinguish world xyz, detector coordinates, pixel indices, axes fractions and
figure fractions. A physical circle or scale bar needs registered length axes
in matching units and a suitable projection. Check the **visible** width for
a scale bar. Shape or matching edge numbers alone cannot establish orientation.

**Zoom and resampling** for a separate 40 × 20 kpc field. Assume `scene` is a measured
volume covering that field with a density column `rho`. The first inset reuses
measured pixels. The second asks the source for more samples before drawing.

```python
parent = viz.Camera((0, 0, 0), (0, 0, 1), (40, 20), 12, (800, 400))
request = viz.view(parent).integral("rho", name="column")
obs = scene.observe(request)
roi = (2, 6, -3, -1)                 # xmin, xmax, ymin, ymax in the parent
panel = viz.panels(obs)["column"]
panel.inset(roi, bounds=(.05, .62, .35, .30), indicator=True)

detail = scene.observe(request.subview(roi, resolution=(400, 200)))
panel.inset(roi, bounds=(.60, .05, .35, .30), detail=detail, indicator=True)
```

`bounds` uses axes fractions
`(left, bottom, width, height)`. `subview` accepts parent camera coordinates,
with bare lengths in kpc. Convert displayed units before passing a region.
For a co-oriented orthographic child, move the centre by
`4 × horizontal − 2 × vertical` kpc, preserve depth and original orientation
parameters, and set width to `(4, 2)` kpc. Its sampling is 10 pc per pixel.
Its local extent is `(−2, 2, −1, 1)`. Draw the indicator at **roi** on the
parent. The `viz` panel retains the selected output definition. Verify field,
statistic, weight, vectors, camera and footprint, convert units, then pass the
child image and both rectangles to `plot`. The caller must supply the same
source and frame. A detached observation cannot prove source identity. Reject
automatic rectangular correspondence for a changed orientation or radial lens.

| Change | Work allowed |
| --- | --- |
| Palette, ticks, annotations, DPI or display-only zoom | Reuse measured arrays. No new rays or file reads. |
| Explicit `read_tiles` window or level | Read stored samples. Keep the full camera, offset and stride for clicks. A decimated preview stays a preview. |
| PSF width or noise seed | Recompute that operation and its dependents from the input image. |
| Source, frame, camera, sampling, weight or statistic | Create a new scientific request. Reuse valid source geometry. Apply existing recipe and cache rules. |

## 3 · Calculation and import migration

Accepted **dependency order**, low to high, omitting unrelated layers.

```text
util  <  imaging  <  plot  <  calculate  <  properties  <  …  <  viz
```

| Previous owner | Destination and boundary |
| --- | --- |
| `util.camera`, `util.rays` | Keep geometry and common ray operations below both consumers. Add a pure orthographic subview calculation here. |
| `plot.image` | Move `ImageData`, array alignment, unit text, `ImageOp`, the operation registry and numerical families into `imaging.image`. Keep Matplotlib drawing, colour registration, `MapStyle` and RGBA composition in `plot.image`. |
| `plot.volume` | Move numerical traversal, reconstruction, interpolation, reduction, gas and star transfer and linear products together into `imaging.volume`. Pass arrays and geometry or a narrow protocol. Keep display-only frame drawing in `plot`. |
| `calculate.bins` | Retain BinND membership, SPH queries, query caches, measured record classes, `View`, Posts and Plans. Redirect `image_type()`, `_volume_plot()` callers, masks, projection and [value factories](../../pynbodyext/calculate/bins/_visual_values.py) to the numerical owners. Keep `BinPlotMixin` a call-time adapter. |
| `properties` and `viz` | Retain particle measurements and physical inputs in their owners. Redirect numerical consumers including photometry, leaf and tile adapters. Keep source selection, eager versus bound dispatch, storage and interactive controllers in `viz`. Defer presentation imports in its facade. |

Use one existing EvalEngine and the [Post contract](0033-bin-measurements-and-posts.md).
Preserve the internal [calculator order](../../tests/test_layering_contract.py).
`plot` and `imaging` may never import `calculate` or `viz` at runtime. A local
import counts. Moving numerical work directly into `viz` would reverse these
dependencies.

**Display compatibility.** Existing code can draw a binned
image without importing `plot` first. Keep lightweight typed display methods
and the registered `DisplayOps` in `imaging._display`. Allow exactly one deferred
edge from there to `plot._adapters` for explicit drawing, colour mapping or
composition. Route `AdaptiveMap.display`, `ProcessOps.compose`, `RenderResult.draw`
and named transfer colour resolution through it too. Numerical normalization,
`repr` and RGB triple replay stay independent. Test and record that edge and
all resulting deferred cycles in the [layer contract](../../tests/test_package_layers_contract.py).
No eager edge, package-wide exemption or dynamic import by string. Registration
only when users first import `plot` would break old calls.

Before migration `calculate` imports without Matplotlib, while `viz` loads Matplotlib but
leaves pyplot and SQLAlchemy unloaded. Importing `viz` and
measuring scalar maps must also leave `plot` and Matplotlib unloaded. Check fresh
processes, including both import orders. Keep one `OPERATIONS` registry and
one [view readiness notification](../../pynbodyext/util/_image_views.py).
Move `image_type()`, `_install_post_view`, annotation registration and
`image_views.ready()` with the class in step 3. Otherwise the existing
callback can reload `plot`. Verify `.post` on pre-existing images and
external `ImagePost` subclasses.

### Compatibility and release gates

1. **Freeze the baseline.** Capture old recipe JSON and full hashes, inline
   payloads, HDF5 products, discovery summaries, public exports, artist extents
   and the eager and deferred import graphs before moving definitions.
2. **Extract figure functions first.** Delegate existing panels to the new
   layout and scale code. Prove unchanged artist norms, caller axes, uneven
   edges and tile clicks. Fail a redraw test on any new ray. Add insets and
   grouped scales in separate changes.
3. **Move image values, then volume kernels.** Declare `imaging` and the exact
   permitted edge with the first move. Keep `plot.image` and `plot.volume` as
   package-level exports of identical objects. Test `__all__`, type hints, plugin
   registration and both native and fallback dispatch. Point implementation
   scans and kernel patches at the actual new owners so tests still exercise them.
4. **Switch remaining calculator and facade imports.** Compare direct, bound, tiled and
   restored results. Preserve `signature_name`, Post IDs and versions, camera
   recipe tuples and View dictionaries, including scalar v1 and vector v2 inside
   `view_v1`. Keep `value.as_volume` bound to `BoundPost` and `value.volume_plan`
   to `VolumePlan`. Preserve all codec tags, band order, map precedence and
   pinned reads. [Measurement](../../pynbodyext/calculate/store/measurements.py)
   keys include class paths. Keep `Observation`, `VolumeData` and `VoronoiData`
   defined in place. Assert exact restored types and methods. Re-exports alone
   cannot repair a missing record key.
5. **Review visible changes separately.** For edgeless images use
   `[0, nx] × [0, ny]` and centres `i + 0.5` everywhere. This shifts the former
   standalone default by half a pixel. Preserve explicit extents, document
   the old `extent=(-0.5, nx-0.5, -0.5, ny-0.5)` override and test contours,
   zoom and clicks together. Run repository checks and the full suite for each
   runtime migration.

Each stage must be independently reversible through the previous adapter.
Stop on a signature, unit, registration or numerical mismatch. Keep the old
reader and implementation available until parity passes. No file rewrite,
native ABI change, new dependency or removal schedule is part of this decision.

## Design references and alternatives

From yt at `642a8cfd0`, adopt the explicit sampling bounds and size in
[FixedResolutionBuffer](https://github.com/yt-project/yt/blob/642a8cfd0a2db6d709092236b5760e4f5620dd23/yt/visualization/fixed_resolution.py#L166-L223),
[separate data and drawing invalidation](https://github.com/yt-project/yt/blob/642a8cfd0a2db6d709092236b5760e4f5620dd23/yt/visualization/_commons.py#L109-L141)
and [explicit annotation frames](https://github.com/yt-project/yt/blob/642a8cfd0a2db6d709092236b5760e4f5620dd23/yt/visualization/plot_modifications.py#L229-L276).
A second field cache would compete with Calculator reuse. Dynamic annotation
methods would obscure typed panel APIs. A universal `render(method=...)` would
hide the different support of particles, kernels and ray segments. Keep the
existing paths and share their measured output.

This revises where numerical code lives in [ADR-033](0033-bin-measurements-and-posts.md),
[ADR-039](0039-cartesian-volume-rendering.md) and [ADR-044](0044-volume-posts-and-multiband.md).
Preserve the [scene boundary](0045-visualization-and-field-storage.md),
[shared traversal](0046-shared-rays-and-camera-time.md) and
[interactive observation rules](0055-interactive-observations.md).
