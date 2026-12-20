# pynbodyext: Extensions and Utilities for pynbody

[English](README.md) | [简体中文](README.zh-CN.md)

`pynbodyext` extends [pynbody](https://github.com/pynbody/pynbody) with composable
calculators, binned profiles and ready-to-publish 2-D maps.

**Note: This project is under active development. Feedback and contributions are welcome!**


[Package map](pynbodyext/README.md) · [Import migration](docs/adr/0032-flat-packages-and-sql-backends.md) · [SQLite and PostgreSQL](docs/database.md#choose-a-backend)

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
[Usage guide](docs/database.md) · [Runnable example](docs/database_quickstart.py).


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
Both also expose `image`, `store`, `dev` and `bench` extras, `image` adds `powerbin`,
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

## Quick Start

The examples assume `sim` is a loaded `pynbody` snapshot.

### Calculators

Properties, filters and transforms are lazily composed objects: build the graph
once, evaluate it on as many snapshots as you like.

```python
import numpy as np

from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import ParamContain, ParamSum
from pynbodyext.transforms import ShiftPosTo, WrapBox

# half-mass radius of the stars inside 30 kpc, in a wrapped, centre-shifted frame
re = ParamContain(0.5).filter(Sphere("30 kpc") & FamilyFilter("star")).transform(
    WrapBox().then(ShiftPosTo("ssc"))
)

re(sim)                              # evaluate: the half-mass radius
stellar_mass = ParamSum("mass").filter(FamilyFilter("star"))
stellar_mass / (4 * np.pi * re**2)   # arithmetic builds a new calculator, evaluated on call
```

Calling a calculator returns its value; `run(...)` returns the whole execution —
tree, timings, warnings:

```python
res = re.run(sim, progress="node", perf_memory=True)   # value + tree, timings, warnings
print(res.value, res.report_summary())
```

`re.dependency_tree` prints the graph itself, without running it:

```
ParamContain(0.5, "r", "mass")<prop>
├─ TransformChain<trans>
│  ├─ WrapBox(None, "minirange")<trans>
│  └─ ShiftPosTo("ssc")<trans>
│     └─ CenPos("ssc")<prop>
└─ AndFilter<filt>
   ├─ Sphere("30 kpc", (0, 0, 0))<filt>
   └─ FamilyFilter("star")<filt>
```

One calculator can be reused inside another: `re**2` above is a
calculator-valued input, resolved automatically at runtime, so you never order the
computation by hand.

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

### Gas transport, spin and self-binding

Use `RadialTransport` to compare gas, metal and kinetic energy flow by shell
and temperature. Use `SpinProfile` to measure gas or dark matter rotation
relative to stars. `SelfBinding` estimates the energy of an isolated selection.
The [galaxy analysis examples](docs/galaxy_diagnostics.md) combine the three
and track stellar disk flips along a recorded branch with `spin_flips`.

### Hot gas, projected signals and particle histories

Combine `CGMProfile` and `GasProjection` in one pipeline to compare gas
phases with X-ray and SZ maps. The [gas and history examples](docs/gas_and_histories.md)
also show how to bracket particle returns and compare scalar measurements
across threshold crossings and mergers.

### Star formation, winds and projected measurements

The [formation and feedback examples](docs/formation_and_feedback.md) connect
stellar birth masses to recent SFR, disk winds and mass loading. They also
cover aperture kinematics, ion columns, hot-gas temperature estimators
and comparisons around mergers or sustained changes in star formation.

### Particle blocks, adaptive grids and light cones

[Run the particle and grid examples](docs/grids_and_lightcones.md) to measure
fixed-bin profiles from HDF5 slices, exchange aligned fields with sky coordinates,
sample an adaptive volume and integrate snapshot shells with coverage maps.

### Projected observables, flows and statistics

[Run the analysis examples](docs/observations_and_flows.md) to measure X-ray fluxes,
weak lensing, disc magnetic geometry, cosmic ray pressure, streamlines, inclined
projections, shock jumps, density-weighted spectra and conditional distributions.

### Gas histories, cloud stability and transport

[Run the gas analysis examples](docs/gas_dynamics.md) to convert species and cooling
fields, integrate exposure along trajectories, check Jeans resolution, select
clumps, measure local pressure balance and integrate fluxes across surfaces.

### Fields and disc dynamics

The [worked example](docs/fields_and_dynamics.md) follows a disc from
radial stability and bar measurements to a population stack. It also builds
a gas grid, measures surface flux and reads part of a saved data cube.

### Galaxy environments and spectral lines

The [environment and spectroscopy examples](docs/environments_and_spectra.md)
measure abundances, halo pressure support, ram pressure and neighbouring
galaxies. Compare gas clumps, velocity gradients and magnetic fields with
velocity-resolved cubes, finite sightlines and multi-band X-ray maps.

### Simulation measurements

The [worked examples](docs/simulation_measurements.md) connect multi-band light
radii, gas apertures, directional winds and free-fall times to catalogue matching,
periodic clustering, black-hole power, absorption profiles and velocity spectra.

### Comparing galaxy populations

The [population examples](docs/galaxy_populations.md) connect stratified samples,
matched controls and periodic environments to mass functions, quenched fractions
and radial stacks. They also show how to measure ellipsoidal shape, co-rotation,
elemental abundances, main-branch assembly and particle infall.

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
from pynbodyext.plot.image import ImageData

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

Run [the four-particle example](docs/galaxy_quickstart.py) to compare two
[histories by redshift](docs/database.md#compare-two-histories-by-redshift),
set a particle budget on batches and plot a SubLink merger tree.

### Profiles

`Bin1D` (and `BinND`, for a second axis) bins a snapshot's particles; the result
answers per-bin queries by name. A query reads
`"<field>.<transform>.<stat>@<weight>"`, where everything but the field is
optional — so `"vz.abs.mean@mass"` is *the mass-weighted mean of |vz| per bin*.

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

The statistics are `sum`, `mean`, `median`, `rms`, `disp` and percentiles
(`pXX`). A weighted sum has the product units of the field and weight.
Normalized statistics retain the transformed field units. An empty shell
contributes zero to a 1-D `enclosed_mass` profile. Its own `mass.sum` stays
NaN, and an invalid mass in an occupied shell still propagates.

Transforms run on individual particle values. `abs` preserves units, and
`square` and `sqrt` use pynbody's unit arithmetic. `log` and `log10` give
dimensionless values relative to one current input unit. Convert fields to
the same units before comparing logarithms across snapshots.

Smoothing the particles with their SPH kernel instead of counting them in a cell
is the same queries again, for a map that stays smooth where the bins are sparse:

```python
bins2d.sph_render["mass.sum"]         # per-cell mass, kernel-smoothed, same units
bins2d.s.sph_render["count"]          # stars only; fractional — it is a kernel count
bins2d.sph_render["vz.abs.mean@mass"] # transform |vz|, then the mass-weighted mean
bins2d.sph_render["vz.median"]        # a quantile: every particle the kernel reaches
bins2d.sph_render["mass.sum.density"] # a derived density, smoothed before the ratio
bins2d.sph_render["gas_fraction"]     # a derived property declared allow_sph=True
```

It needs two or three distinct spatial axes with evenly spaced bins.
Pynbody's C renderer accumulates `count`, `sum`, `mean` and `rms`.
Dispersion and quantiles use kernel-weighted neighbours in blocks of rows.
Centering velocities in each cell preserves small dispersions at large bulk
speeds. This takes extra time and memory on densely sampled grids. Derived
densities (`mass.sum.density`) and properties declared `allow_sph=True`
(`gas_fraction`, `number_density`) are answered the same way, by re-running their
own definition against the smoothed queries. Every particle needs a smoothing
length; a snapshot whose families do not all carry one — gas plus collisionless
stars, say — renders as `bins2d.sph_render(smooth="kdtree")`, which derives them
the way pynbody's own `rho` does. The view is callable for that: pass any of
`kernel`, `smooth_floor`, `wrap`, `smooth` to get a configured view, and the
result caches it like the default one.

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
`compose_maps`, …) stay available for plain arrays. `cmap="sauron"` is the
Cappellari & Emsellem SAURON/ATLAS³D velocity map (green on zero); the masks
behind the stitching are exposed too (`mask1, mask2 = gas.process.compose.masks()`).
Adaptive binning needs the optional `powerbin` (`pip install pynbodyext[image]`);
everything else only needs `numpy`, `scipy` and `matplotlib`.

---
