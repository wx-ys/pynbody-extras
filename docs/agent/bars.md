# Stellar bars in one snapshot

[简体中文](bars.zh-CN.md) · [Agent guide](README.md) · [Runnable example](../../examples/stellar_bars.py)

<a id="choose"></a>

## Choose the measurement

If the request says only “pattern speed”, ask which measurement the user wants.
The same stars can give different answers. Confirm the available inputs before
choosing an estimator.

| Goal | Minimum input | Route |
| --- | --- | --- |
| Strength, angle and length | Stellar positions and masses, or saved morphology | [Coherent annuli](#peak) |
| Speed at maximum $A_2$ | Add stellar velocities or a saved speed profile | [Peak ring](#peak) |
| Change detection thresholds offline | Saved `rxy` columns or a `FourierModes` dictionary | [Reuse a measurement](#saved) |
| Windowed speed with sampling errors | Individual stellar positions, masses and velocities | [Dehnen window](#dehnen) |
| Rotation of the entire sample's inertia axes | Individual stellar positions, masses and velocities | [Planar inertia](#inertia) |

<a id="inputs"></a>

## Check the selection and frame

Select one galaxy, resolve periodic boundaries, centre it and align the disc with
the xy plane. Subtract the bulk velocity for all speeds. Use the same stellar
membership and frame throughout. `sim.star` selects stars in the current view.
For inputs that include wind particles in this family, apply the simulation's
stellar membership rule first. Attach reversible [transforms](../../pynbodyext/transforms/README.md)
to the measurement or its `Pipeline` so all branches share the frame.

Check finite `pos` and nonnegative `mass` convertible to kpc and Msol. Rates also
need finite `vel` convertible to km/s. Retain the cosmological conversion context.
For annuli, check the physical axis before reading particles.

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4)
print(rings.queries.describe("A2")["particles"])             # ('pos', 'mass')
print(rings.queries.describe("pattern_speed2")["particles"])  # adds 'vel'
```

`available` here checks geometry only. A spherical `r` axis and an `x` axis
aliased to `rxy` both fail. Check snapshot fields and units separately.

<a id="peak"></a>

## Measure coherent annuli and the peak speed

With the prepared stars and `rings` above, use `rings.profile.bar()(sim.star)`
for shape. With velocities, request `peak = rings.profile.bar(pattern_speed=True)(sim.star)`
and check `peak.detected` before reading `peak.peak_pattern_speed`. For the full
harmonic table and a shared detection in one calculation, use the following.

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import BarStructure, FourierModes

modes = FourierModes(rings, modes=(2,), pattern_speed=True)
job = Pipeline({"modes": modes, "bar": BarStructure(source=modes)})
result = job.run(sim.star)
bar = result.value["bar"]
if bar["detected"]:
    print(bar["strength"], bar["length"], bar["pattern_speed"])
```

`FourierModes` requests speeds by default. Without velocities set
`pattern_speed=False` and omit the speed key. Each positive-mass star away
from the axis contributes at its own azimuth. In each annulus,

$$
C_2=\frac{\sum_j M_j e^{-2i\phi_j}}{\sum_j M_j},\quad
A_2=|C_2|,\quad \theta=-\arg(C_2)/2\pmod{\pi}.
$$

The instantaneous speed follows the change of this orientation at fixed
membership and mass. Positive rotation goes from +x to +y. Low counts can
make a ring unreliable. Set `min_particles` on `FourierModes` as needed.

The default detector starts at the strongest eligible ring and requires at
least two contiguous rings with $A_2 \ge 0.2$ and orientation within 10° of
the peak modulo 180°. A radial gap stops the interval. `length` is its outer
edge in kpc. Strength, angle (rad) and speed (km/s/kpc) describe the peak ring.
If `detected=False`, report the failed criteria and keep the NaNs. Inspect
spiral and tidal features before interpreting a detection as a physical bar.

<a id="saved"></a>

## Reuse a measurement without particles

- For `SavedBins`, check `saved.axes[0].prop` and `saved.keys()`. A one-dimensional
  `rxy` grid with `A2` and `angle2` supports `saved.profile.bar()`. The speed
  also needs `pattern_speed2`. Save all three with
  `rings.select("A2", "angle2", "pattern_speed2")(sim.star)` while in frame.
- For detached `ProfileData` from `grid.profile.select("A2", "angle2")`, use
  `pynbodyext.calculate.PeakBar().apply(profile)`. Include `pattern_speed2` and
  set `pattern_speed=True` for a rate. Check that the rate is finite even after detection.
- For the Fourier dictionary, pass `result.value["modes"]` to
  `pynbodyext.properties.bar_structure(data, min_bins=4)`. It needs `modes`
  containing 2 once, `r_min`, `r_max`, `amplitude` and `angle`. Arrays for
  the harmonics have shape `(ring, mode)`. `pattern_speed` is optional.
- Missing velocity information leaves the speed unavailable. Offer shape
  if supported. Changing particle selection, frame or window requires fresh
  particle measurements. Preserve the original selection and settings with
  the saved data.

<a id="dehnen"></a>

## Estimate a windowed speed and its errors

```python
from pynbodyext.properties import DehnenBar

window = DehnenBar(diagnostics=True)(sim.star)
if window.detected:
    print(window.pattern_speed, window.pattern_speed_error)
else:
    print(window.reason)
```

Automatic selection uses overlapping windows. `DehnenBar(region=(0.5, 3.5, 2.0))`
instead supplies inner, outer and central radii in kpc. Use this only with
an independently chosen window. The half-open interval selects particle ranks.
Read `R0`, `Rm` and `R1` for the actual window. A successful fixed-window
measurement indicates a measurable harmonic there. It cannot establish that
the automatic detector found a bar.

The final estimator weights individual particles smoothly and includes
radial flux. Ring averages cannot reconstruct it. The angle and speed errors
describe sampling at a fixed window. They exclude uncertainties in the
window choice, centre and orientation. If either error vanishes, the correlation
is undefined. Report `reason` on failure and keep the rate undefined.

<a id="inertia"></a>

## Measure rotation of the whole selection

`from pynbodyext.extensions.properties.generic import PatternSpeed` gives the planar
inertia estimator. Use `PatternSpeed()(sim.star).in_units("km s^-1 kpc^-1")`.
It uses radius-squared weighting and includes radial motion. Select the
aperture first. It performs no bar detection. Nearly circular samples can
give unstable or undefined rates. `FourierModes` also returns
`inertia_pattern_speed` per ring when speeds are enabled.

<a id="verify"></a>

## Check the synthetic disc

```sh
uv run --no-sync python -X utf8 examples/stellar_bars.py
```

The [example](../../examples/stellar_bars.py) places 32 stars in four rings
and excludes one gas particle. The strongest ring at 2 kpc has $A_2=0.40$,
orientation 30° and speed 30 km/s/kpc. The first three rings qualify, giving
3.5 kpc in length. Requiring four fails. The sample is too small for automatic
Dehnen detection. The chosen window gives $27.276 \pm 2.256$ km/s/kpc and
the whole stellar inertia gives 22.991 km/s/kpc. The peak ring rotates faster
than the others by construction. The [tests](../../tests/test_stellar_bars_example.py)
check the weighted rates, missing velocities and offline results.

[Bin queries](../../pynbodyext/calculate/bins/README.md) ·
[Harmonics](../../pynbodyext/extensions/properties/dynamics.py) ·
[Window and covariance](../../pynbodyext/extensions/properties/bar_pattern_speed.py)
