# Conserve cell mass and render stellar populations through dust

[简体中文](conservative_starlight.zh-CN.md) · [Gradients and time sequences](evolving_volumes.md) · [Example](../examples/render_stellar_dust.py) · [Numerical checks](https://github.com/wx-ys/pynbody-extras/blob/b06fdefa70d54fbc06ac57bb515a834eb210f6c8/docs/work/FEAT-0053/handoff.md)

## Reconstruct a cell average

```python
from pathlib import Path
import numpy as np
import pynbody
from pynbodyext.imaging.volume import VoronoiVolume

path = Path("testdata/arepo/agora_100.hdf5")
sim = pynbody.load(str(path))
sim.physical_units()
gas = sim.gas
base = VoronoiVolume.from_gas(gas, "rho", boxsize=sim.properties["boxsize"])
linear = base.with_gradients(
    "rho", neighbors=12, conservative=True,
    cell_integrals={"rho": gas["mass"]},
)
geometry = linear.cell_geometry()
m = linear["rho"].in_units("Msol kpc^-3") * geometry.volumes
np.testing.assert_allclose(m.in_units("Msol"), gas["mass"].in_units("Msol"), rtol=1e-12)
```

Use all generators that form the mesh. For a periodic domain pass the
physical box length or three lengths to the volume constructor. For
a nonperiodic domain omit `boxsize` and supply `bounds=[low_xyz, high_xyz]`
to `with_gradients`. Both corners are in physical kpc unless unit-bearing.
All generators and ray endpoints must lie inside those bounds. A camera
crop is generally unsuitable as the domain.

- `base.cell_geometry(indices=[0, 7, 9])` measures selected cells using
  the entire mesh. With finite geometry supply `bounds`. The native index
  clips the polyhedra with nearest-site bisectors. The SciPy fallback
  checks the nearest site at each vertex and adds missing bisectors.
  Rebuild the [native extension](../cpp/README.md) for large snapshots.
- `conservative=True` treats the field as cell averages. The returned volume
  retains the computed volumes, centroids and enclosing radii. Periodic
  centroids are unwrapped about each generator in the fundamental box.
- Optional `cell_integrals` sets the average to the supplied integral divided
  by the measured volume. This matters when coordinates were rounded at
  output. For density, use gas masses. Bare values have field units times
  kpc³. For metal mass conservation reconstruct metal density with the
  metal mass as its integral. Separately reconstructing two factors need
  not conserve the integral of their product.
- Use `gradients={"rho": grad}` in place of the positional field name to
  supply derivatives. Do not set `reference_points` in conservative mode.
  Keep the default limiter to bound both supplied and fitted slopes.
  With `limit=False` the integral still holds, but densities can be negative.

For volume V and volume centroid c, reconstruct

```text
q(x) = q_mean + gradient · (x − c)
∫cell q(x) dV = V q_mean + gradient · ∫cell (x − c) dV = V q_mean
```

The limiter scales the gradient once so its norm times the largest
centroid-to-vertex distance fits within both margins to the neighbouring
extrema. This flattens extrema, keeps nonnegative inputs nonnegative and
avoids pointwise clipping. The original generator fit remains available
by omitting `conservative`. The assertion above checks mean normalization.
The [data tests](../tests/test_volume_stellar_data.py) independently
integrate the reconstructed field over tetrahedra.

A detector samples a finite set of lines. A crop intersects partial
cells, so the sum of sampled columns can vary with the reconstruction,
camera and resolution. There is no final rescaling of the image. Compare
individual cell integrals and repeat projections at increasing resolution.

## Synthesize intrinsic light

`population_rgb(age, metallicity, initial_mass)` uses the active pynbody
simple stellar population table to interpolate three absolute AB magnitudes
per unit birth mass. It returns a SimArray of shape (N, 3) in erg/s/Hz
using the table's normalization at 10 pc. Supply ages in years, absolute
metal mass fractions and initial masses in solar masses, or compatible
unit-bearing vectors. Convert formation timestamps or scale factors first.

`StellarLayer.from_population(sim.s, reference="1e24 erg s^-1 Hz^-1")`
reads `age`, `metals` and `massform` by default. To override, pass field
names or aligned arrays as `age=`, `metallicity=` and `initial_mass=`.
No current-mass fallback is applied. The same reference normalizes all
channels. Both APIs accept `bands=("i", "r", "g")`, an optional pynbody
`table=` and `bounds="raise"` to reject samples outside the table.
The default `bounds="clip"` warns with counts and uses the nearest grid
edges. These are rest-frame luminosities. No redshift, distance or
detector calibration is applied.

Pynbody 2.8.0's bundled LSST table uses CMD 3.7 with a Kroupa IMF.
Its age grid spans 3.981 Myr to 12.59 Gyr and its Z grid spans 0.00016
to 0.00947. All AGORA stars lie above this Z grid and all stars in the
local A1 example lie below it. Treat these colors as demonstrations.
For quantitative colors supply a table covering the population and
validate with `bounds="raise"`. The cosmobox test uses 28 in-grid stars.

## Extinguish the direct stellar beam

```python
from pathlib import Path
from examples.evolve_volume import fixed_camera
from examples.render_stellar_dust import load_population_scene, KAPPA
from pynbodyext.imaging.volume import TransferFunction

path = Path("testdata/arepo/agora_100.hdf5")
scene, masses = load_population_scene(path)
camera = fixed_camera(path, width=128)
tf = TransferFunction().dust(
    "rho", metallicity_field="metals", dust_to_metals=0.30, kappa=KAPPA
)
frame = scene.render(camera, tf, batch_size=512)
frame.draw(white=100, softening=0.8)
```

Each unresolved source receives the factor exp(−τ) in each band, with
τ the integral of κ times dust mass density from the near plane to the
source. Each detector ray includes the foreground portion of the source's
cell. For reconstructed fields, evaluate attenuation on ordered subsegments.
Check convergence with `scene.gas.render(camera, tf, stars=scene.stars,
samples_per_cell=8)`. Gas emission, scalar grey transmittance and coverage
retain their original meanings. Dust acts only on starlight. No scattered
light is added back and no thermal dust emission is computed.

Use `tf.dust("dust_density", kappa=...)` for a measured dust mass density.
For a gas density use both the metal mass fraction and a chosen dust-to-metals
mass ratio. The example assumes 0.30 everywhere and holds the metal
fraction constant within a cell. Missing dust samples are transparent.
Supply a three-vector of extinction cross sections per gram of dust in
the same channel order as the stars. Changing bands requires matching κ.

The example uses the [Draine Milky Way R_V=3.1 table](https://www.astro.princeton.edu/~draine/dust/extcurvs/kext_albedo_WD_MW_3.1_60_D03.all).
Interpolate C_ext/H linearly at pynbody's approximate i, r, g central
wavelengths (8059.88, 6594.72, 4858.82 Å) and divide by 1.398 × 10⁻²⁶ g
of dust per H nucleus. This gives approximately 20,143, 27,061 and
40,272 cm²/g. The values approximate each band with one wavelength.
They include scattering out of the beam. They are independent of the
SSP metallicity clipping.

## Reproduce the figure

```sh
uv run --no-sync python examples/render_stellar_dust.py testdata/arepo/agora_100.hdf5 --width 512 --output agora-ssp
```

The example expects a complete, periodic, non-comoving, single-file EMP or
GFM snapshot with h=1. It checks particle order and uses the stored code
units for ages and birth masses. For another simulation verify boundaries,
field definitions and clock before adapting the loader.

The new directory contains `starlight.npz` with linear i, r, g luminosities
per pixel before display filtering, and `comparison.png`. Both images
share a Gaussian point spread function and stretch. The third panel shows
−2.5 log₁₀(direct / intrinsic) in g after smoothing. Faint intrinsic
pixels are masked, the color scale saturates at 3 mag, and the reported
fractions use raw image sums. Use `--dust-to-metals 0` for a null test.
