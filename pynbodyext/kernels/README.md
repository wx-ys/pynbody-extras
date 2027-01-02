# Numerical kernels

[简体中文](README.zh-CN.md) · [Package map](../README.md) · [Maintenance](AGENTS.md)

Live measurements and analysis of stored values use the same numerical routines.
Import a routine directly to work with arrays. Importing these modules runs no
calculator registration and requires no bin queries.

```python
import numpy as np
from pynbodyext.kernels.vectors import spin_angle_deg
from pynbodyext.kernels.dynamics import epicyclic_frequency

assert spin_angle_deg([0, 0, 1], [0, 0, -1]) == 180
np.testing.assert_allclose(epicyclic_frequency([1, 2, 4], [10, 20, 40]), [20, 20, 20])
```

The frequency example uses radii in kpc, speeds in km/s and returns a
unit-bearing frequency in km/s/kpc. Consult each routine for its unit and
missing-value conventions.

| Calculation | Implementation |
| --- | --- |
| Vector directions, radial projections, annuli and orbital frequencies | [Vectors](vectors.py), [dynamics](dynamics.py), [radial mass](radial.py) |
| Expansion accuracy | [Nested plans](expansion.py), [paired statistics](_mode_statistics.py), [force diagnostics](field_diagnostics.py) and [independent kernel sum](force_reference.py) |
| Smooth fields and test particles | [Physical units](orbit_units.py), [spherical expansion](_scf.py), [disk splines](_cylindrical.py), [integration](_orbits.py), [spectral lines](frequencies.py) |
| Stellar kinematics | [Circular reference](circularity.py), [ring harmonics](bars.py), [membership](stellar_classification.py), [reflection](_stellar_histograms.py), [mixtures](_stellar_mixture.py) and [Gaussian EM](_gaussian_em.py) |
| Halo boundaries | [Local slopes](_steepening.py), [shell-integrated fits](_truncated.py), [turns](_passages.py) |
| Grid assignment, interpolation, real FFT wavevectors and projected coverage | [Grids](grids.py), [coverage](coverage.py) |
| Periodic potential Hessian, velocity shear and tidal invariants | [Cosmic web](cosmic_web.py) |
| Filaments | [Extraction](_filament_detection.py), [geometry and distance](filaments.py), [matching](filament_matching.py), [sections](_filament_sections.py) |
| Rays, volume sampling and integral curves | [Cartesian rays](grid_rays.py), [leaf grids](leaf_grid.py), [streamlines](streamlines.py) |
| Connected regions, boundary surfaces and particle geometry | [Clump catalogues](clump_catalogue.py), [surfaces](surfaces.py), [neighbourhoods](neighbourhood.py) |
| Local density estimates and particle support | [Neighbour densities](environment.py), [SPH sampling](sampling.py) |
| Six-dimensional metrics and phase volumes | [Entropy partition, smoothing and excess mass](_phase_space.py) |
| Grouped sums, velocity moments and aperture mixing | [Moments](moments.py), [kinematics](kinematics.py) |
| Bar detection and abundance gradients | [Bars](bars.py), [abundance](abundance.py), [line fits](fitting.py) |
| Gas, gravitational instability and annular lensing | [Gas](gas.py), [Jeans scales](jeans.py), [lensing](lensing.py) |
| Black hole luminosity and feedback state | [Accretion](accretion.py) |
| Gas thermochemistry | [Hydrogen balance and partition](thermochemistry.py), [ion grids and interpolation](ionization.py) |
| Physical columns, units and survey distances | [Catalogue](catalogue.py), [values](values.py), [observer distances](observation.py) |
| Intervals, catalogue groups and weighted quantiles | [Edges](intervals.py), [stable groups](catalogue_groups.py), [quantiles](weighted_quantiles.py) |
| Spectra, position-velocity maps and conditional distributions | [Channels](spectra.py), [PPV](ppv.py), [normalization](conditional.py) |
| Formation, photometry and extrema | [Time windows](formation.py), [photometry](photometry.py), [extrema](extrema.py) |

Callers extract arrays from the selected particle view before invoking a kernel.
[Bin measurements](../calculate/bins/_measurements/) supply membership and
frame checks. [Scientific extensions](../extensions/README.md) own the
queries, parameter declarations and postprocessing operations.
