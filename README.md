# pynbodyext · Galaxy simulation analysis and visualization

[简体中文](README.zh-CN.md) · [Installation](#installation) · [Quick start](#quick-start) · [Analysis guides](docs/README.md) · [Repository map](#repository-map)

Use [pynbody](https://github.com/pynbody/pynbody) snapshots to measure galaxies, build profiles
and make synthetic observations. Define a particle selection once, reuse it across measurements
and save versioned results for comparisons across snapshots.

## Installation

Use **Python 3.11+** in a fresh virtual environment. The core install includes pynbody 2.8.0+
and runs the [first analysis](examples/first_analysis.py) without a data download.
On Windows with a legacy code page, run `$env:PYTHONUTF8 = "1"` in PowerShell first.

```bash
git clone https://github.com/wx-ys/pynbody-extras.git
cd pynbody-extras
python -m pip install -e .
python examples/first_analysis.py
```

The example measures **100 M☉** of stars inside 30 kpc and a **1 kpc** half-mass radius.
It also checks the principal axes, projected mass and recipe replay.

| What you need | Install from the repository root |
| --- | --- |
| Calculations, profiles and images | `python -m pip install -e .` |
| Adaptive binning and additional colour maps | `python -m pip install -e ".[image]"` |
| SQLite and the ORM | `python -m pip install -e ".[store]"` |
| PostgreSQL with psycopg 3 | `python -m pip install -e ".[postgres]"` |
| Optional [GPU preview effects](docs/preview_effects.md) | `python -m pip install -e ".[gpu]"` |

For the full distribution with image tools, install both local projects together.

```bash
python -m pip install -e . -e "./packages/pynbodyext[image]"
```

Both distributions import as `pynbodyext`. The root `pynbodyext-core` owns the code.
The full `pynbodyext` package adds SQLAlchemy and pins the matching core version.
When [migrating from the old single distribution](docs/design/installation-matrix.md#supported-source-installation-and-migration),
uninstall it before installing the pair to avoid deleting shared files.

The [native extension](cpp/README.md) requires a C++17 compiler. Without it, gravity and
midplane rotation calculations, including `vcirc`, are unavailable. OpenMP is optional.
Use `brew install libomp` on macOS or set `LIBOMP_PREFIX` for a custom location.
Set `PYNBODYEXT_OPENMP=0` to build without OpenMP.

## Quick start

### Your first two bins

Run the following Python blocks in order. This three-star snapshot fits in memory.
The first two stars share an x bin and contribute 4 M☉ together.

```python
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D

sim = pynbody.new(star=3)
sim["pos"] = SimArray([[0.2, 0, 0], [0.8, 0, 0], [1.5, 0, 0]], "kpc")
sim["mass"] = SimArray([1.0, 3.0, 5.0], "Msol")

axis = Bin1D("x", edges=[0, 1, 2])
bins = axis(sim)
assert bins["mass.sum"].tolist() == [4.0, 5.0]
columns = bins.query("count", "mass.mean")
assert columns["count"].tolist() == [2, 1]
assert columns["mass.mean"].tolist() == [2.0, 5.0]
```

`axis["mass.sum"]` builds a recipe you can run on another snapshot.
`bins["mass.sum"]` retrieves a measured column. Use `bins.query` to get several columns together.

### Measure stellar mass and half-mass radius

For real data, centre the galaxy and resolve periodic boundaries first.
The two calculations below share a 30 kpc stellar selection.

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

For these three stars the total is **9 M☉**. The first two contribute 4 M☉,
so the enclosed mass first reaches half the total at **1.5 kpc**.
`inverted_cdf` selects that sampled radius, matching `r.icdf50@mass`.
The default interpolates after subtracting the first weight and can differ for unequal masses.
Use `cal_key="rxy"` for projected radii.

Use `job(sim)` for values or `job.run(sim)` for a result with diagnostics.
For apertures derived from a subset, read about [nested selections](pynbodyext/filters/README.md).
Bind [reversible transforms](pynbodyext/transforms/README.md) to the pipeline to restore the
input frame on exit. A successful standalone property call can leave its transform active.

### Image post-processing and visualization

Combine two axes with `@` to measure mass per pixel. The image stores rows along y and columns along x.

```python
from pynbodyext import viz

grid = axis @ Bin1D("y", edges=[-1, 1])
mass_map = grid["mass.sum"]
image = viz.image(mass_map(sim))
assert image.data.shape == (1, 2)
print(image.data)
```

Continue with [profiles, SPH and image processing](docs/particle_recipes.md#radial-profiles-and-two-dimensional-bins),
[interactive cameras](docs/interactive_observations.md) or [multi-panel figures](docs/observation_panels.md).

### Find a measurement

The [installed catalogue](docs/agent/disclosure.md) lists tool IDs and English summaries offline.
Filter by question, then inspect the signature or request a section such as `section="Notes"`.

```python
from pynbodyext import disclose

tools = disclose(kind="calculator", query="half-mass radius")
print(tools["calculator/ParamContain"])
print(disclose("calculator/ParamContain", level=2)["signature"])
```

## More examples

### Shell flux and particle IDs

[Measure outflow through a shell and match repeated IDs](docs/particle_recipes.md#shell-flux-and-particle-ids).
The shell includes the inner edge and excludes the outer edge. Inflow is negative.

### Galaxy structure and evolution

[Measure principal axes, Gini and M20](docs/particle_recipes.md#galaxy-structure-and-evolution)
or [compare two histories by redshift](docs/database.md#compare-two-histories-by-redshift).

### Save and reuse results

With the `store` extra or the full distribution, run `python examples/save_results.py`.
It creates a temporary snapshot and SQLite database, saves a result, refreshes it
and reopens the pinned version. See [database modes and studies](docs/database.md).

## Repository map

| Task | Start here |
| --- | --- |
| Choose a method | [Science guides](docs/README.md) · [Examples](examples/README.md) · [Analysis planning](docs/agent/README.md) |
| Find or add a calculator | [Package map](pynbodyext/README.md) · [Measurement index](pynbodyext/properties/README.md) · [Extensions](pynbodyext/extensions/README.md) |
| Make maps and figures | [Numerical imaging](pynbodyext/imaging/README.md) · [Scenes and observations](pynbodyext/viz/README.md) · [Colours](docs/plot_colors.md) |
| Check compatibility | [Import migration](docs/adr/0032-flat-packages-and-sql-backends.md) · [Supported inputs and saved results](docs/adr/0068-scientific-inputs.md#support-boundaries) · [Contracts](CONTEXT.md) · [Design decisions](docs/design/README.md) |
| Contribute | [Workflow](AGENTS.md) · [Tests](tests/README.md) · [Benchmarks](benchmarks/README.md) · [Scripts](scripts/README.md) |
| Track changes | [Open work](docs/work/INDEX.md) · [History](docs/history/README.md) |

### Development

From the repository root with [uv](https://docs.astral.sh/uv/), install all workspace extras
and run the fast tests.

```sh
uv sync --frozen --all-packages --all-extras
uv run --no-sync python -m pytest -m "not data and not slow"
```

For a core-only uv environment, run `uv sync --locked --package pynbodyext-core --no-default-groups` in a separate checkout.
On Linux and macOS, `make setup` also installs the pinned interpreter and Git hooks.
Run `make check` for the full development checks. `make test-all` includes data-backed tests
and may download about 1.1 GB on the first run. See the [distribution contract](CONTEXT.md#distribution-ownership-adr-019)
for versioning and packaging.
