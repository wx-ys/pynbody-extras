# Optically thin X-ray maps

[简体中文](xray_maps.zh-CN.md) · [Camera guide](../pynbodyext/viz/README.md) · [AREPO example](../examples/viz_xray.py)

Obtain the [yt APEC v3 table](https://yt-project.org/data/apec_emissivity_v3.h5) separately and record its checksum. Loading a local table needs h5py. The package never fetches data automatically. The following two-cell example uses the table in the working directory. The supplied distance describes a hypothetical nearby observation.

```python
import numpy as np

from pynbodyext import viz
from pynbodyext.properties import apec_band_table

table = apec_band_table(
    "apec_emissivity_v3.h5",
    bands={"soft": (0.5, 2.0), "hard": (2.0, 8.0)},
    redshift=0.0,
)
camera = viz.Camera((0, 0, 0), (0, 0, 1), 10, 10, 96)
maps = viz.xray_maps(
    camera, [[-2, 0, 0], [2, 0, 0]], table,
    temperature=[1.5e6, 4e6],
    hydrogen_density=[0.002, 0.001],
    electron_density=[0.0024, 0.0012],
    metallicity=[0.4, 0.2],
    include=[True, True],
)
counts = maps.expected_counts("soft", distance="10 Mpc", area="1000 cm^2", exposure="1e5 s")
assert np.all(np.isfinite(counts.data))
comparison = viz.panels(maps.energy, camera=camera, shared=True, style={"norm": "log"})
ratio = maps.hardness(photon=True)
```

## Physical model

- `apec_band_table` integrates the specified observer bands at source energies multiplied by 1 + z. It reads the [yt APEC tables](https://yt-project.org/doc/analyzing/domain_analysis/XrayEmissionFields.html) for a collisionally ionized plasma in equilibrium. Primordial and per-solar metal coefficients are integrated separately. Photon energies use channel midpoints. Positive coefficients interpolate logarithmically in log temperature. An interval touching zero uses linear coefficients. Retain the compressed table for replay. The older `xray_band_table` retains its original interpolation and reciprocal-energy integration.
- `xray_emissivity` multiplies the combined coefficients by nₑ nH. Inputs use physical K, electron and hydrogen nucleus densities in cm⁻³ and metallicity in solar units. A metal table requires an abundance. The outputs are energy and photon rates per unit volume. Existing `XRayBands` can consume the table for particle luminosities and intrinsic binned maps.
- `viz.xray_maps` traces physical Voronoi path lengths and divides each integral by 4π and by (1 + z)⁴ for energy or (1 + z)³ for photon number. All gas shares the table redshift. The resulting `energy` and `photon` dictionaries hold ImageData in erg or photons per second per cm² per sr. Multiply values by (π/10800)² for a square arcminute. The `temperature` maps weight K by band energy emissivity. A dark sightline has undefined temperature and hardness. Hardness is (H − S)/(H + S) for energy by default.
- Keep all sites affecting the camera. Use a Boolean `include` mask to suppress emission without changing the mesh. Temperatures outside the table raise by default. `bounds="zero"` suppresses those cells and records exclusions in the site-order `valid` mask. Physically invalid inputs still raise. Camera batches share the geometry across all bands.
- Expected counts multiply photon intensity by exposure, constant effective area and pixel solid angle. An orthographic detector uses physical pixel area divided by angular diameter distance squared in the small-angle approximation. Radial cameras use their own solid angles. No foreground absorption, emission from compact sources, PSF, background, energy redistribution or counting noise is included.

## Applying the example to a snapshot

Supply the absolute physical center and the desired direction. The example assumes an ideal monatomic gas with hydrogen mass fraction 0.76 and the [TNG field conventions](https://www.tng-project.org/data/docs/specifications/). It uses the electron abundance for both the molecular weight and electron density and divides the metal mass fraction by 0.0127. This is a scaled abundance pattern. Cells with positive star formation rate retain their geometry but do not emit. The effective temperature of such cells can include unresolved phases. Inspect the eligible population and the contribution of the brightest individual cells before interpreting small features.

The three panels each show three decades below their own peak. Compare absolute color bars when assessing the relative strength of the bands. For the same logarithmic limits use the shared panel example above.
