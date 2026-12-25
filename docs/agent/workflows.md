# Seven independent measurement workflows

[简体中文](workflows.zh-CN.md) · [Disclosure guide](disclosure.md) · [Stellar bars](bars.md)

Each example builds synthetic inputs and runs independently. After `from pynbodyext import disclose`,
use `disclose("docs/agent/workflows.md", section="gas")["content"]` for the gas example.
Replace `gas` with another section heading to switch examples. Recheck selections, units and
coordinates for real data.

## dynamics

Select stars in a common physical frame and shift the origin to the chosen centre. Pass the classical inertia tensor from `InertiaTensor` to `PrincipalAxes` to recover the normal to this planar sample from the largest moment. Eigenvectors can change sign, and repeated moments leave individual directions undetermined.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.properties import InertiaTensor, PrincipalAxes

stars = pynbody.new(star=4)
stars["mass"] = SimArray([1., 1., 1., 1.], "Msol")
stars["pos"] = SimArray([[2., 0, 0], [-2., 0, 0], [0, 1., 0], [0, -1., 0]], "kpc")
principal = PrincipalAxes(source=InertiaTensor())
moments, axes = principal.run(stars).value
np.testing.assert_allclose(moments.in_units("Msol kpc^2"), [2, 8, 10])
assert np.isclose(abs(axes[2, 2]), 1) and np.isclose(np.linalg.det(axes), 1)
```

## gas

Use physical gas densities, a hydrogen mass fraction of 0.7 and the fraction of hydrogen nuclei bound in molecules. Two `GasSpeciesField` projections share a `GasSpecies` source in a `Pipeline` so the nucleus and molecule counts stay aligned. Each H₂ molecule contains two nuclei, and the input molecular fraction must come from the simulation or a specified model.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import GasSpecies, GasSpeciesField

gas = pynbody.new(gas=3)
gas["rho"] = SimArray([1e-24, 2e-24, 1e-24], "g cm^-3")
gas["molecular"] = SimArray([0., 0.5, 1.], "1")
species = GasSpecies(0.7, h2_fraction="molecular")
fields = Pipeline({k: GasSpeciesField(k, source=species) for k in ("nH", "nH2")})
out = fields(gas)
n_h = out["nH"].in_units("cm^-3")
n_h2 = out["nH2"].in_units("cm^-3")
np.testing.assert_allclose(2 * n_h2 / n_h, [0, 0.5, 1])
assert np.isclose(n_h2[1], n_h2[2])
```

## catalogues

Assume a complete catalogue of stellar masses in solar masses within 100 comoving Mpc³.
Draw one object per logarithmic mass bin, then pass the selected linear masses and inverse
inclusion probabilities to `mass_function`. Matching the bins recovers each original bin
total here, but the weights cannot correct for galaxies missing from the input catalogue.

```python
import numpy as np
from pynbodyext.properties import mass_function, stratified_sample

mass = np.array([1.2e8, 2e8, 4e8, 1.2e9, 3e9])
edges = [8, 9, 10]
draw = stratified_sample(np.log10(mass), edges, per_bin=1, seed=5)
sampled = mass_function(
    mass[draw.indices], edges, volume_mpc3=100, weights=draw.weights
)
full = mass_function(mass, edges, volume_mpc3=100)
assert sampled.counts.tolist() == [1, 1]
assert np.allclose(sampled.density, full.density)
assert np.allclose(sampled.density, [0.03, 0.02])
```

## histories

Track one gas particle by a stable ID in the same halo-centred physical frame at each
output. Assemble the samples into a trajectory and bracket first entry at 10 and 5 kpc.
The delay bounds assume no unobserved exit and re-entry between samples.

```python
import numpy as np
import pynbody
from pynbodyext.properties import ParticleSample, first_infall, particle_trajectories

frames = {}
for snap, x in enumerate([11., 8., 6., 4.], start=1):
    gas = pynbody.new(gas=1).gas
    gas["iord"] = np.array([42])
    gas["pos"].units = "kpc"
    gas["pos"][0, 0] = x
    gas["vel"].units = "km s^-1"
    frames[snap] = ParticleSample([42])(gas)
track = particle_trajectories(frames)
times = {1: 1., 2: 1.2, 3: 1.5, 4: 2.}
event, = first_infall(track, 10, times_gyr=times, inner_fraction=0.5)
assert event.outer.snapshots == (1, 2) and event.inner.snapshots == (3, 4)
assert np.allclose(event.delay_bounds_gyr, [0.3, 1.0])
```

## projection

Bin on sky coordinates x and y and rest-frame line-of-sight velocity. Pass the
same mass cube to `position_velocity` and `ppv_spectrum`. Check that integrating
over spatial bins recovers the velocity spectrum and total accepted mass. This
uses mass weighting and excludes particles outside the velocity window.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D
from pynbodyext.properties import PPVCube, position_velocity, ppv_spectrum

gas = pynbody.new(gas=2)
gas["pos"] = SimArray([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]], "kpc")
gas["vel"] = SimArray([[0., 0., -10.], [0., 0., 10.]], "km s^-1")
gas["mass"] = SimArray([2., 3.], "Msol")
sky = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
cube = PPVCube(sky, [-20, 0, 20])(gas)
pv = position_velocity(cube)
spectrum = ppv_spectrum(cube)
assert pv.shape == (2, 2) and spectrum.shape == (2,)
np.testing.assert_allclose(pv, np.diag([2., 3.]))
np.testing.assert_allclose(spectrum, pv.sum(axis=0))
np.testing.assert_allclose(spectrum.sum(), gas["mass"].sum())
```

## fields

Subdivide physical space by particle count and deposit mass on the same leaves.
Compare both mass assignments, then sample the density inside and outside the grid.
The occupied leaves have volume 1 kpc³ here. An out-of-bounds NaN gives no evidence
of zero density.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.properties import LeafGrid, leaf_deposit, leaf_sample

gas = pynbody.new(gas=2)
gas["pos"] = SimArray([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]], "kpc")
gas["mass"] = SimArray([2., 3.], "Msol")
grid = LeafGrid([0] * 3, [2] * 3, max_particles=1)(gas)
deposited = leaf_deposit(grid, gas["pos"], gas["mass"])
np.testing.assert_allclose(deposited["values"].in_units("Msol"), grid["mass"])
sample = leaf_sample(grid, [[1.5, 0.5, 0.5], [3., 3., 3.]])
assert sample["index"][1] == -1
np.testing.assert_allclose(sample["values"], [3., np.nan])
```

## statistics

Use a periodic line of length 4 kpc with uniform 1 kpc cells. Accumulate particle counts
in blocks and pass the complete grid to `power_spectrum`, then compare the summed mode
contributions with the population variance of the counts. The Fourier transform still
needs the full grid in memory, and these counts include sampling noise.

```python
import numpy as np
from pynbody.array import SimArray
from pynbodyext.properties import chunked_profile, iter_particle_chunks, power_spectrum

data = {"x": SimArray([0.2, 1.1, 1.4, 1.7, 2.5, 3.1, 3.3, 3.6], "kpc")}
blocks = iter_particle_chunks(data, ["x"], chunk_size=3)
edges = SimArray(np.arange(5.), "kpc")
grid = chunked_profile(blocks, {"x": edges})
spectrum = power_spectrum(grid, field="count")
assert grid["count"].tolist() == [1, 3, 1, 3]
assert np.isclose(spectrum["variance"].sum(), np.var(grid["count"]))
assert np.isclose(spectrum["variance"].sum(), 1.)
```
