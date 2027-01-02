# From three stars to a mass map

[简体中文](first_measurement.zh-CN.md) · [Analysis guides](README.md) · [Runnable example](../examples/first_analysis.py)

## Your first two bins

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

## Measure stellar mass and half-mass radius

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
For apertures derived from a subset, read about [nested selections](../pynbodyext/filters/README.md).
Bind [reversible transforms](../pynbodyext/transforms/README.md) to the pipeline to restore the
input frame on exit. A successful standalone property call can leave its transform active.

## Image post-processing and visualization

Reuse the x axis and add a y axis to make a mass map. Rows follow y and columns follow x.

```python
from pynbodyext import viz

grid = axis @ Bin1D("y", edges=[-1, 1])
mass_map = grid["mass.sum"]
image = viz.image(mass_map(sim))
assert image.data.tolist() == [[4.0, 5.0]]
```
