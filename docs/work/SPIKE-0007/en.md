# SPIKE-0007 · Separate simulation imaging from Matplotlib figures

[简体中文](zh-CN.md) · [ADR-056](../../adr/0056-simulation-imaging-and-figures.md) · [Issue #118](https://github.com/wx-ys/pynbody-extras/issues/118) · [Evidence](handoff.md)

## Outcome

[FEAT-0068](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0068/en.md) implemented the separation of numerical imaging and Matplotlib drawing described in this review.

[PR #119](https://github.com/wx-ys/pynbody-extras/pull/119) merged on 2026-12-23 (`bdb3692`). [Verification](handoff.md)

## Scope

Plan the numerical, calculator and import changes needed to turn a simulation
into arrays independently of arranging a figure. The deliverable is a decision
for review. Code moves, new public methods and changed plot defaults require
subsequent work.

## Acceptance criteria

- [x] Trace BinND, direct SPH, 3-D deposition and camera observations to a shared array contract. Demonstrate the different sampling measures.
- [x] Assign layout, labels, ticks, shared colour bars, scale bars, overlays and zoom to specific owners. Distinguish display, window reads and new measurements.
- [x] Record a dependency order, a compatibility option for display calls, the replay risks, a staged rollout and a way to stop each stage.
- [x] Compare relevant yt designs with existing contracts. Supply runnable baseline evidence and checks for later implementation.

The maintainer accepted ADR-056 on 2026-12-23. Implementation and updated
checks are tracked in [FEAT-0068](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0068/en.md).

## Reproduce the baseline at `1ff5ab9`

Run this block in the project environment with the Agg backend. The 24 sites
occupy unit cubes. At a fixed x and y the two unit-length chords make the
Voronoi integral equal to the binned mass per unit area. This equality depends
on the chosen geometry. With a 0.38 kpc smoothing length on a 1 kpc grid,
centre-sampled SPH can give a much larger value.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext import viz
from pynbodyext.calculate import Bin1D

gas = pynbody.new(gas=24)
ijk = np.indices((4, 3, 2)).reshape(3, -1).T
values = 1.0 + ijk @ [1, 10, 100]
gas["pos"] = SimArray(ijk + 0.5 - [2, 1.5, 1], "kpc")
gas["mass"] = SimArray(values, "Msol")
gas["rho"] = SimArray(values, "Msol kpc^-3")
gas["smooth"] = SimArray(np.full(24, 0.38), "kpc")
x = Bin1D("x", "-2 kpc", "2 kpc", 4)
y = Bin1D("y", "-1.5 kpc", "1.5 kpc", 3)
camera = viz.Camera((0, 0, 0), (0, 0, 1), (4, 3), 2, (4, 3))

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
assert all(m.shape == (3, 4) for m in maps.values())
np.testing.assert_allclose(array, maps["Binned"].data)
np.testing.assert_allclose(array[0], [102, 104, 106, 108])
grid = viz.panels(maps, shared=True, unit="Msol kpc^-2")
assert all(grid[k].artist.norm is grid["Binned"].artist.norm for k in maps)
grid.figure.canvas.draw()
```

## Review and verification

The first pixel was 102 for binning and Voronoi, and about 337.27 for SPH,
all in solar masses per square kiloparsec. Compare each algorithm with its
own reference. The shared norm is a presentation invariant.

Review the new `imaging` layer, its explicit lazy display edge and the
half-pixel change independently. The [handoff](handoff.md) includes two
probes for proposed behaviour. Both should fail on the baseline. For later
patches start with [imports](../../../tests/test_package_layers_contract.py),
[image orientation](../../../tests/test_plot_image_bins.py),
[overlays](../../../tests/test_viz_panels.py), [SPH](../../../tests/test_sph_multifield.py),
[shared rays](../../../tests/test_viz_shared_rays.py), [replay](../../../tests/test_volume_posts.py)
and [storage](../../../tests/test_viz_storage.py).
