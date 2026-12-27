# Analysis of measured data

[中文](README.zh-CN.md) · [Package map](../README.md) · [Maintenance](AGENTS.md) · [Measurement index](../properties/README.md)

Use these functions on catalogue columns, study results and measured arrays. Import them directly or through the public measurement index.

```python
from pynbodyext.analysis.catalogues.population import conditional_percentiles

sample = conditional_percentiles([9.1, 9.6, 10.3], [1.0, 2.0, 3.0], [9, 10, 11], percentiles=[50])
assert sample.counts.tolist() == [2, 1]
```

| Inputs | Start here |
| --- | --- |
| Catalogue columns | [Matching](catalogues/matching.py), [population statistics](catalogues/population.py) and [clustering](catalogues/clustering.py) |
| Snapshots or study tables | [Particle tracks](histories/trajectories.py), [assembly](histories/assembly.py) and [event windows](histories/windows.py) |
| Skeletons at several epochs | [Branch matches and ambiguity](histories/filaments.py), [measurement guide](../../docs/filaments.md) |
| Halo boundaries | [First passages](histories/splashback.py), [event statistics](histories/halo_boundary.py) and [density measurements](../../docs/splashback.md) |
| Centred particles or a saved field | [Potential fits](potential.py), [test-particle orbits](orbits.py) and [frequency maps](frequencies.py) |
| Phase-space samples | [Mass density and excess mass](phase_space.py), [tracked populations](histories/phase_space.py) |
| Angular momentum | [Signed torques and spatial reductions](torque.py), [time budgets](histories/angular_momentum.py) |
| Projected values | [Velocity moments](kinematics.py), [isophotes](photometry.py), [line profiles](line_profiles.py) and [light cones](lightcone.py) |

For a particle measurement or a dependent calculator, see [extensions](../extensions/README.md). To load or save measured fields, see [data products](../products/README.md).
