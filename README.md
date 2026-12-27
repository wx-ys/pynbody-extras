# pynbodyext · Galaxy simulation analysis and visualization

[简体中文](README.zh-CN.md) · [Installation](#installation) · [Quick start](#quick-start) · [Analysis guides](docs/README.md) · [Repository map](#repository-map)

Measure galaxy structure and evolution from particle snapshots. Reuse one selection
across profiles and synthetic observations, then trace saved results to their inputs and recipes.

## Installation

Run from the checkout in a fresh **Python 3.11+** environment. On a legacy Windows
code page set `$env:PYTHONUTF8 = "1"` first.

```sh
python -m pip install -e .
python examples/first_analysis.py
```

The example needs no download. It finds 100 M☉ within 30 kpc and a half-mass radius of 1 kpc.
Use `".[image]"` for image tools, `".[store]"` for local storage or `".[postgres]"` for a server.
Install the full pair with `python -m pip install -e . -e ./packages/pynbodyext`.
Check [migration steps](docs/design/installation-matrix.md#supported-source-installation-and-migration)
before upgrading a single distribution. Gravity and `vcirc` require the
[native extension](cpp/README.md) and a C++17 compiler.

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

Reuse the x axis and add a y axis to make a mass map. Rows follow y and columns follow x.

```python
from pynbodyext import viz

grid = axis @ Bin1D("y", edges=[-1, 1])
mass_map = grid["mass.sum"]
image = viz.image(mass_map(sim))
assert image.data.tolist() == [[4.0, 5.0]]
```

## Next steps

| Goal | Start here |
| --- | --- |
| Turn particles into images | [2-D bins and projection](docs/particle_recipes.md) · [Observation panels](docs/observation_panels.md) |
| Compare snapshots and reuse results | [Studies and storage](docs/database.md) · `python examples/save_results.py` |
| Find a method and its assumptions | [Science guides](docs/README.md) · [Offline lookup](docs/agent/disclosure.md) · [Examples](examples/README.md) |

## Repository map

Use the [package guide](pynbodyext/README.md) for usage and the [contributor guide](AGENTS.md)
for workflow. [Locate a definition and its tests](docs/agent/locate.md) before extending a module.
Check the [contracts](CONTEXT.md) and [decisions](docs/design/README.md) for that area.
