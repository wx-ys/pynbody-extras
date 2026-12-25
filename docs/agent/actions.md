# Choose how to implement a measurement

[简体中文](actions.zh-CN.md) · [Agent guide](README.md) · [Stellar bar definitions](bars.md)

After `from pynbodyext import disclose`, find installed measurements with
`disclose(kind="calculator", query="Fourier")`. Read the composition example below with
`disclose("docs/agent/actions.md", section="compose Combine existing measurements")["content"]`.
The labels on these headings refer to sections in this guide. Choose the method that meets
the scientific requirement. Resolve missing data or ambiguous definitions before extending a method.

Each example assumes a prepared snapshot `sim`. In a checkout, try
`from examples.stellar_bars import synthetic_disc` and `sim = synthetic_disc()`.

## measure Use a dedicated measurement

Choose a public measurement matching the requested quantity, inputs and units.
For bar length, prepare a snapshot `sim` with the stellar disc centred in the xy
plane, finite positions and finite nonnegative masses in physical units.
Choose cylindrical annuli for the galaxy.
The four rings below suit the synthetic disc.

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4)
bar = rings.profile.bar()(sim.star)
length = bar.length.in_units("kpc") if bar.detected else None
```

On this disc the outer edge is 3.5 kpc. A failed detection leaves the length
undefined. For an archived one-dimensional `rxy` grid, check for `A2` and `angle2`
and use `grid.profile.bar()`. Velocities are unnecessary for shape. If the user
asks for speed, distinguish peak ring, Dehnen window and whole-sample inertia.
Stop if one method answers the question. Use `compose` for several related outputs.

## compose Combine existing measurements

Use `Pipeline` when one measurement can feed another or multiple outputs share
a selection. To retain the harmonic profile and peak-ring rate, prepare `sim`
with the stellar disc centred in xy and bulk velocity removed. Require finite
`pos`, `vel` and nonnegative `mass` convertible to kpc, km/s and Msol. The example bins span
0.5 to 4.5 kpc.

```python
from pynbodyext.calculate import Bin1D, Pipeline
from pynbodyext.properties import BarStructure, FourierModes

rings = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4)
modes = FourierModes(rings, modes=(2,), pattern_speed=True)
job = Pipeline({"modes": modes, "bar": BarStructure(source=modes)})
result = job.run(sim.star)
```

The same `modes` node supplies both outputs. Apply shared frame changes to
the pipeline. Check `result.value["bar"]["detected"]` and a finite `pattern_speed`
before reporting the rate (30 km/s/kpc on the synthetic disc). A saved
`FourierModes` dictionary goes directly to `bar_structure(data)`. A Dehnen
measurement needs particles. Stop if the outputs suffice. Use `derive` for a
new quantity expressible from measured values.

## derive Add a derived field or postprocessor

Use `@derived` for a column aligned with a grid. Declare its dependencies,
geometry and version. For a scalar from existing columns, a `PostprocessorBase`
can take one calculator as `source`. Here `sim` contains a centred xy stellar disc
with finite positions and nonnegative masses convertible to kpc and Msol.
Divide the mass in accepted rings by
all stellar mass in the four rings.

```python
import numpy as np
from pynbodyext.calculate import Bin1D, PostprocessorBase

@PostprocessorBase.dataclass
class CoherentRingMassFraction(PostprocessorBase[float]):
    min_bins: int = 2

    def process(self, grid):
        bar = grid.profile.bar(min_bins=self.min_bins)
        mass = grid["mass.sum"].in_units("Msol")
        total = mass.sum()
        return float(mass[bar.mask].sum() / total) if bar.detected and total > 0 else np.nan

rings = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4)
source = rings.select("A2", "angle2", "mass.sum")
job = CoherentRingMassFraction(source=source)
fraction = job(sim.star)
```

The synthetic fraction is 0.75. It includes every star in accepted annuli,
including possible non-bar stars. A non-detection or zero total gives NaN.
`process` can read only the supplied value. `source` takes a calculator,
so use `job.process(saved)` offline with a saved `rxy` grid containing all three columns.
Stop here if the columns suffice. Use `calculator` when the definition
requires individual particles absent from the measured products.

## calculator Build a particle calculator

Use `PropertyBase` when no existing measurement or combination retains the
necessary particle information. This illustrative second harmonic weights each
star by its mass times its own cylindrical radius. Ring centres cannot recover
these weights. Prepare `sim` with the stellar disc centred in xy and unit-bearing fields.

```python
import numpy as np
from pynbodyext.calculate import PropertyBase

@PropertyBase.dataclass
class RadiusWeightedA2(PropertyBase[float]):
    def calculate(self, sim, params=None):
        x, y, _ = np.asarray(sim["pos"].in_units("kpc"), dtype=float).T
        mass = np.asarray(sim["mass"].in_units("Msol"), dtype=float)
        if not np.isfinite([x, y, mass]).all() or (mass < 0).any():
            raise ValueError("Require finite x, y and finite nonnegative masses")
        weights = mass * np.hypot(x, y)
        total = weights.sum()
        if total == 0:
            return np.nan
        wave = np.exp(-2j * np.arctan2(y, x))
        return float(abs(weights @ wave) / total)

amplitude = RadiusWeightedA2()(sim.star)
```

On the synthetic disc the dimensionless amplitude is 0.215. Stars on the
axis carry zero weight. This statistic alone cannot identify a bar.
For reuse, put the class in an importable module, keep settings explicit,
and test units, empty selections, rotations and replay. Stop at a validated
Python implementation unless a specific performance target warrants `native`.

## native Consider a native implementation only for a measured bottleneck

Require an explicit time or memory goal and a representative benchmark.
For example, time the existing bar detector on a centred xy stellar disc in
`sim`, with finite positions and nonnegative masses in physical units and fixed annuli. This snippet
measures five warm calls in seconds. A small fixture checks the procedure only.

```python
from timeit import repeat
from pynbodyext.calculate import Bin1D

stars = sim.star
job = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4).profile.bar()
reference = job(stars)
times = repeat(lambda: job(stars), number=1, repeat=5)
```

Record particle counts, versions, hardware, thread counts, peak memory and
median time. Separate loading and cache hits from computation. If the existing
path meets the target, stop. Otherwise profile the hot operation and test
batching or vectorization first. For a native kernel retain a Python reference,
compare masks, units, NaNs, thresholds and numerical tolerances, then remeasure
end to end. A C++ architecture change in this repository needs a recorded
decision and human review.
