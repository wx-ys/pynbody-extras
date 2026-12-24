# pynbodyext: Extensions and Utilities for pynbody

[English](README.md) | [简体中文](README.zh-CN.md)

`pynbodyext` extends [pynbody](https://github.com/pynbody/pynbody) with composable
calculators, binned profiles and ready-to-publish 2-D maps.
Explore [simulation scenes, camera observations and large arrays](pynbodyext/viz/README.md) with `pynbodyext.viz`.
Use [numerical imaging](pynbodyext/imaging/README.md) to get an array or
[Matplotlib panels](docs/observation_panels.md) to compare maps, group colour bars and zoom.
[Rotate a synthetic disc and replay a velocity map](docs/interactive_observations.md) without a snapshot.

**Note: This project is under active development. Feedback and contributions are welcome!**

[Package map](pynbodyext/README.md) · [Import migration](docs/adr/0032-flat-packages-and-sql-backends.md) · [SQLite and PostgreSQL](docs/database.md#choose-a-backend)

## Repository map

| Task | Files and directories |
| --- | --- |
| Start an analysis | [Quick start](#quick-start), [runnable examples](examples/README.md), [science guides](docs/README.md) |
| Plan an analysis with an agent | [`pynbodyext.disclose()`](docs/agent/disclosure.md), [task navigation](docs/agent/README.md), [stellar bars](docs/agent/bars.md), [API audit](docs/agent/audit.md) |
| Find a measurement or extend the library | [Python package](pynbodyext/README.md), [measurements by topic](pynbodyext/properties/README.md), [C++ kernels](cpp/README.md) |
| Understand the design | [Vocabulary and contracts](CONTEXT.md), [architecture](docs/design/architecture.md), [decisions](docs/adr/) |
| Change and verify code | [Contributor guide](AGENTS.md), [tests](tests/README.md), [benchmarks](benchmarks/README.md), [maintenance scripts](scripts/README.md) |
| Build a distribution | [Core metadata](pyproject.toml), [native build](setup.py), [full installation metadata](packages/pynbodyext/pyproject.toml) |

## Save and reuse results

Given a loaded `sim` and a `calculator`:

```python
import pynbodyext as pe

with pe.Database("analysis.sqlite") as db:
    with db.use(mode="auto"):
        result = calculator.run(sim)
```

Or calculate first and call `result.save(db)`. Browse saved objects through
`db.snapshots`, `.results` and `.halos`; `.load()` restores their particles.
[Usage guide](docs/database.md) · [Runnable example](examples/save_results.py).

## Installation

Requires Python >=3.11 and pynbody >=2.8.0. Python 3.10 is no longer supported;
the pynbody floor includes the fix for non-cubic SPH grids (BUG-0002).

Full installation from a checkout includes SQLAlchemy and ORM support. Install
both local projects together so pip uses this checkout's core:

```bash
git clone https://github.com/wx-ys/pynbody-extras.git
cd pynbody-extras
python -m pip install -e . -e './packages/pynbodyext[image]'
```

For calculations without SQLAlchemy, use a fresh environment and install only
the root core project:

```bash
python -m pip install -e .
# Optional adaptive binning:
python -m pip install -e '.[image]'
```

`pynbodyext-core` owns all Python/native/CSS files, including the optional ORM
code. `pynbodyext` is a metadata-only full distribution requiring exactly the
same core version plus SQLAlchemy >=2.0. Imports remain `pynbodyext.*`.
The `postgres` extra adds SQLAlchemy and psycopg 3.
Both also expose `image`, `store`, `dev`, `bench` and `gpu` extras.
`gpu` adds wgpu for [optional display effects](docs/preview_effects.md).
`image` adds `powerbin` and the [yt colour maps](docs/plot_colors.md) from `cmyt`,
and core's `store` adds SQLAlchemy. Installing core in an existing full environment
does not remove SQLAlchemy. `--no-deps` is not the lightweight installation path.
The distribution names are approved but no registry publication is implied;
installing only `./packages/pynbodyext` can seek core on an index.

For local release artifacts, supply the matching core and full wheel paths in
one `python -m pip install` command. The same applies to both sdists with a local
`--find-links` directory containing their matching artifacts.
When migrating an older single-distribution `pynbodyext` installation, uninstall
the old distribution **before** installing the new pair: its old RECORD owns
import files now owned by core. A same-version `--upgrade` can be a no-op.
See [installation evidence and migration commands](docs/design/installation-matrix.md).

A C++17 compiler builds the optional native
extension (`pynbodyext._native`), which the gravity solver and `bins["vcirc"]`
need; without a compiler the extension is skipped and those features are
unavailable. The build uses OpenMP when the compiler supports it and is
single-threaded otherwise. On macOS, Apple clang needs Homebrew's OpenMP
runtime for a multi-threaded build:

```bash
brew install libomp   # found automatically; or set LIBOMP_PREFIX=/path/to/libomp
```

Set `PYNBODYEXT_OPENMP=0` to force a single-threaded build. The build prints
which OpenMP setup it used.

From the repository root, the same uv commands work in PowerShell, Ubuntu and macOS shells. They install SQLAlchemy and the development tools. If Windows uses a legacy code page, first run `$env:PYTHONUTF8 = "1"` in the current PowerShell session so pynbody 2.8 can read its UTF-8 configuration. These commands need no symlink privileges.

```sh
uv sync --frozen --all-packages --all-extras
uv run --no-sync python -c "from pynbodyext import Database"
uv run --no-sync python -m pytest -m "not data"
```

For development with Make on Ubuntu or macOS:

```bash
make setup      # uv-managed .venv (pinned by .python-version), all extras, git hooks
make check      # lint + typecheck + fast tests; no testdata download
make test-all   # full suite; downloads about 1.1 GB of pynbody testdata on first run
```

Install [uv](https://docs.astral.sh/uv/) first if it is not already available.
`make setup` also installs the pinned Python and Git hooks. For a
lightweight uv checkout environment use
`uv sync --locked --package pynbodyext-core --no-default-groups` without the store extra.
After changing the sole version source in `pynbodyext/__init__.py`, run
`python scripts/sync_distribution_versions.py`, then `uv lock`, and rebuild both
distributions; `make check` detects generated metadata or lock drift.
The architecture vocabulary and the invariants the tests enforce live in
[`CONTEXT.md`](CONTEXT.md).
Work items and cross-device handoffs live in [`docs/README.md`](docs/README.md);
the current queue is [`docs/work/INDEX.md`](docs/work/INDEX.md).

---

## Quick start

### Your first two bins

This example runs with the core installation and three particles in memory.
The first two stars fall in the same bin, so their masses add up to four.

```python
import pynbody
from pynbodyext.calculate import Bin1D

sample = pynbody.new(star=3)
sample["x"] = [0.2, 0.8, 1.5]
sample["mass"] = [1.0, 3.0, 5.0]

axis = Bin1D("x", edges=[0, 1, 2])
bins = axis(sample)
assert bins["mass.sum"].tolist() == [4.0, 5.0]
columns = bins.query("count", "mass.mean")
assert columns["count"].tolist() == [2, 1]
assert columns["mass.mean"].tolist() == [2.0, 5.0]
```

Use `bins["mass.sum"]` for one column and `bins.query(*keys)` for several.
To repeat the measurement on another snapshot, keep the recipe
`total = axis["mass.sum"]` and call `total(sample)`. Explore the
[query guide](pynbodyext/calculate/bins/README.md) or
[register a new measurement](pynbodyext/calculate/bins/README.md#add-a-measurement-or-postprocessor).

### Calculators

Start with a loaded, centred snapshot `sim` with periodic seams resolved. Select stars inside
30 kpc once so the stellar mass and three-dimensional half-mass radius use the same particles.
Without a snapshot, run the [complete example](examples/first_analysis.py) to measure principal
axes, make a projected mass map and replay the recipe as well.

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import ParamContain, ParamSum

stars = FamilyFilter("star") & Sphere("30 kpc")
mass = ParamSum("mass")
r50 = ParamContain(0.5, method="inverted_cdf")
job = Pipeline({"mass": mass, "r50": r50}).filter(stars)
result = job.run(sim)
print(result.value["mass"].in_units("Msol"), result.value["r50"].in_units("kpc"))
```

For a single number, use `mass.filter(stars)(sim)`. Call `job(sim)` for the output mapping
or `job.run(sim)` for a Result with an execution tree and diagnostics. Inspect
`job.dependency_tree` before running. Arithmetic such as `2 * r50` builds another recipe.

- **Radius definition**. `inverted_cdf` takes the first sampled radius reaching half of all
  selected mass, matching `r.icdf50@mass`. Use `cal_key="rxy"` for projected radii.
  The default `ParamContain(0.5)` preserves historical interpolation after subtracting the
  first weight. A massive central particle or unequal weights at tied radii can shift it substantially.
- **Dynamic apertures**. Two chained `.filter()` calls intersect conditions evaluated on the same
  input. To determine a radius from stars first, use `sim.star` or a [nested selection](pynbodyext/filters/README.md).
- **Temporary frames**. Bind reversible transforms to a [Pipeline](pynbodyext/transforms/README.md)
  to restore the frame on exit. A successful standalone property call leaves the transformation active
  even with the default `revert=True`. Use `axis.select(*keys)` inside the scope to capture binned values.
- **Reuse and extensions**. Build a new recipe when changing parameters. Explore
  [measurements by task](pynbodyext/properties/README.md), [bin queries and plugins](pynbodyext/calculate/bins/README.md)
  and [studies across objects](docs/database.md).

### Shell flux and particle IDs

For a snapshot already centred on the galaxy and in its rest frame, measure
gas flowing out through a shell and look up particles by ID.

```python
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import RadialMassFlux
from pynbodyext.util.arrays import match_ids

outflow = RadialMassFlux("9 kpc", "11 kpc", direction="outflow").filter(FamilyFilter("gas"))
rate = outflow(sim)  # Msol/yr
i, j = match_ids([42, 7, 18], [18, 99, 42, 18])
assert i.tolist() == [2, 0, 2] and j.tolist() == [0, 2, 3]
```

The shell includes its inner edge and excludes its outer edge. Inflow is
negative and outflow positive. The default `direction="net"` sums both.
`match_ids` requires unique reference IDs and returns paired indices in query
order, keeping repeats and omitting misses.

The [analysis guides](docs/README.md#find-a-worked-example) cover gas transport,
stellar feedback, disc dynamics, observational diagnostics, galaxy populations
and large simulations. Use the [measurement index](pynbodyext/properties/README.md)
to find the calculator and source file for each quantity.

### Galaxy structure and evolution

For a galaxy already centred on the origin, measure stellar inertia and
its principal frame together. Choose the aperture before measuring.

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import InertiaTensor, PrincipalAxes

tensor = InertiaTensor().filter(FamilyFilter("star"))
shape = Pipeline({"I": tensor, "frame": PrincipalAxes(source=tensor)})
result = shape(sim)
moments, axes = result["frame"]
```

Each particle contributes `m (|r|² Id − r rᵀ)` about the current origin.
`result["I"]` and the ascending principal moments have units of M☉ kpc².
Column `axes[:, i]` belongs to `moments[i]`. The axes form a right-handed
orthonormal frame. Signs are arbitrary and axes in a degenerate subspace
are non-unique. Apply any temporary centring transform to the whole pipeline.

For a segmented galaxy image, supply linear flux per pixel. Set
`surface_brightness=True` on either method to integrate over bin areas.

```python
import numpy as np
from pynbodyext.imaging.image import ImageData

image = ImageData(np.array([[1, 0], [0, 3]]))
segment = np.ones(image.shape, dtype=bool)
stats = image.process.morphology
print(stats.gini(mask=segment), stats.m20(mask=segment))  # 0.83333, -0.60206
```

True pixels with finite values enter the measurement. Gini uses absolute
fluxes and requires two pixels. M20 requires nonnegative fluxes and uses
pixel centres in compatible spatial units. It sums the brightest whole
pixels to at least 20% of the flux, including ties. Zero total flux or a
zero total second moment makes the respective measurement undefined.

Run [the four-particle example](examples/compare_galaxies.py) to compare two
[histories by redshift](docs/database.md#compare-two-histories-by-redshift),
set a particle budget on batches and plot a SubLink merger tree.

### Profiles

Use `Bin1D` for a profile or combine axes with `@` for a map.
A particle statistic has the form `field[.transform...].statistic[@weight]`.
For example, `vz.abs.mean@mass` gives the mass-weighted mean of |vz| in each bin.
Registered quantities such as `count` have their own names.

```python
from pynbodyext.calculate import Bin1D
from pynbodyext.filters import FamilyFilter, Sphere

# 20 equal-number bins in radius, out to 30 kpc (`mode` is "linear", "log" or
# "equaln"; `edges=`, `lows=`/`highs=` take explicit bins instead)
r = Bin1D("r", vmin="0 kpc", vmax="30 kpc", nbins=20, mode="equaln")
profile = r(sim)

profile["count"]              # particles per bin
profile["vz.mean"]            # the `mean` of the `vz` array
profile["vz.abs.mean@mass"]   # transform |vz|, then the mass-weighted mean
profile["vz.sum@mass"]        # line-of-sight momentum
profile["vz.disp@mass"]       # mass-weighted population dispersion
profile["enclosed_mass"]      # cumulative mass through each shell
profile["mass.sum"].plot()
(profile["mass.sum"] / profile["count"]).plot()  # arithmetic keeps the type: still a map

profile.star                  # the same bins, star particles only
profile[Sphere("30 kpc") & FamilyFilter("star")]  # the same bins, one subset

# two axes make a map: the same queries, one answer per cell
bins2d = (Bin1D("x", vmin="-30 kpc", vmax="30 kpc", nbins=128, alias="x")
          @ Bin1D("y", vmin="-30 kpc", vmax="30 kpc", nbins=128, alias="y"))(sim)
```

Use `profile.stat.keys()` to see example statistic names or
`profile.queries.describe("vz.disp@mass")` to inspect a query.
A weighted sum has the product units of the field and weight.
A mean or dispersion retains the transformed field units. Variance has
squared units and skewness is dimensionless. See the
[percentile conventions](pynbodyext/calculate/bins/README.md#compare-weighted-distributions)
before comparing particle and camera measurements. An empty shell
contributes zero to a 1-D `enclosed_mass` profile. Its own `mass.sum` stays
NaN, and an invalid mass in an occupied shell still propagates.

Transforms run on individual particle values. `abs` preserves units, and
`square` and `sqrt` use pynbody's unit arithmetic. `log` and `log10` give
dimensionless values relative to one current input unit. Convert fields to
the same units before comparing logarithms across snapshots.

To smooth a sparse map with the particle kernels, use the same queries on
`sph_render`.

```python
bins2d.sph_render["mass.sum"]         # per-cell mass, kernel-smoothed, same units
bins2d.s.sph_render["count"]          # stars only; fractional — it is a kernel count
bins2d.sph_render["vz.abs.mean@mass"] # transform |vz|, then the mass-weighted mean
bins2d.sph_render["vz.median"]        # a quantile: every particle the kernel reaches
bins2d.sph_render["mass.sum.density"] # a derived density, smoothed before the ratio
bins2d.sph_render["gas_fraction"]     # a derived property declared allow_sph=True
```

Use two or three distinct spatial axes with evenly spaced bins. The default
sampler evaluates each kernel at cell centres. Batch several maps with
`bins2d.sph_render.query("vz.mean@mass", "vz.disp@mass")` to reuse neighbours.
For historical comparisons, `bins2d.sph_render(sampling="pynbody")` uses
pynbody's pixel assignment for count, sum, mean and RMS.

Every particle needs a smoothing length. For mixed families without a common
field, use `bins2d.sph_render(smooth="kdtree")`. Configure `kernel`,
`smooth_floor` and `wrap` on the same view. The result caches each configured
view and its measurements.

### Image post-processing and visualization

Two axes make a map; `bins2d["query"].image` is the `ImageData` for one of them —
the values plus their bin edges, units and labels. `image.display.*` shows it,
`image.process.*` works on it.

```python
from pynbodyext.plot import image

bins2d.imshow("mass.sum", log=True, colorbar=True)           # the one-liner: binned array -> drawn map

mass = bins2d["mass.sum"].image
smoothed = mass.process.smooth.gaussian(fwhm=1.0)            # NaN-aware, fwhm in axis units
observed = smoothed.process.psf.convolve(fwhm=3.0)           # what a telescope would see
detected = observed.process.noise.poisson(exposure=0.05, rng=1)       # seeded, maskable
restored = observed.process.psf.wiener(image.gaussian_psf(fwhm=3.0))  # and back again

velocity = bins2d["vz.mean"].image                           # a velocity map
binned = velocity.process.adaptive.bin(bins2d["mass.sum"], target_nbins=200)
binned.display.imshow(cmap="sauron", symmetric=True, colorbar="bottom")
velocity.display.contour(levels=[-100, 0, 100], colors="w")  # on the same axes

gas, dm = bins2d.gas["mass.sum"].image, bins2d.dm["mass.sum"].image   # two maps, one figure
gas.process.compose.imshow(
    dm, style=image.MapStyle(cmap="inferno", stretch="log"), other_style=image.MapStyle(cmap="cividis")
)
```

Every step returns a new `ImageData` with the operation recorded in `.ops` (so
`repr` shows the chain), and the free functions (`gaussian_smooth`,
`compose_maps`, …) stay available for plain arrays. Obtain the two masks with
`mask1, mask2 = gas.process.compose.masks()`.

[Choose colours and check their sources](docs/plot_colors.md) with
`image.cmaps.ColorScheme`. Try `arepo_cubehelix` for density, Cappellari and
Emsellem's `sauron` with symmetric limits for velocity, and `twilight_shifted`
for a full period. Install the `image` extra for adaptive binning and `cmyt.*` maps.

---
