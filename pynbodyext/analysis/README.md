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
| Snapshots or study tables | [Time and coverage](histories/timeline.py), [particle tracks](histories/trajectories.py), [assembly](histories/assembly.py) and [event windows](histories/windows.py) |
| Skeletons at several epochs | [Branch matches and ambiguity](histories/filaments.py), [measurement guide](../../docs/filaments.md) |
| Halo boundaries | [First passages](histories/splashback.py), [event statistics](histories/halo_boundary.py) and [density measurements](../../docs/splashback.md) |
| Select a field for a physical region | [Adaptive fitting](adaptive.py), [source budgets](_potential_sources.py), [comparison](_potential_search.py) and [quality](potential_quality.py) |
| Centred particles or a saved field | [Potential fits](potential.py), [test-particle orbits](orbits.py) and [frequency maps](frequencies.py) |
| Orbital invariants and migration | [Actions](actions.py), [orbit fits](action_fit.py), [focal scans](focal_scan.py), [guiding centres](guiding.py) and [stellar histories](histories/migration.py) |
| Fixed field and tracers | [Orbit superposition API](schwarzschild/__init__.py), [weights and diagnostics](../../docs/schwarzschild.md) |
| Stellar decomposition | [Measurements](stellar.py), [feature inputs](stellar_features.py), [component histories](histories/components.py) |
| Phase-space samples | [Mass density and excess mass](phase_space.py), [tracked populations](histories/phase_space.py) |
| Angular momentum | [Signed torques and spatial reductions](torque.py), [time budgets](histories/angular_momentum.py) |
| Tensor virial analysis | [Particle moments](virial.py), [gas stresses](gas_virial.py), [time derivatives](histories/virial.py), [Tensor virial analysis](../../docs/tensor_virial.md) |
| Projected values | [Velocity moments](kinematics.py), [isophotes](photometry.py), [line profiles](line_profiles.py) and [light cones](lightcone.py) |

For a particle measurement or a dependent calculator, see [extensions](../extensions/README.md). To load or save measured fields, see [data products](../products/README.md).

## Interpreting coverage

Masked catalogue rows retain the units of their underlying column. Convert derived edges and distances to physical units while the source snapshot's conversion context is available. For earlier stratified draws with masked, unit-bearing edges, repeat the draw and downstream weighted measurements from the original columns and seed. Earlier draws could assign a row using the numerical edge in the wrong unit.

A missing frame breaks a trajectory. An absent particle in an observed frame may simply be outside the selection. Recompute events from the original samples if an earlier detached track used an integer or masked presence array, a nonfinite observed position or a frame marked both missing and present. Keep the original receipts. Stored recipes and result formats are unchanged.

For aperture crossings, bare radii and times use kpc and Gyr. Explicit quantities are converted before comparison. A point on the boundary is outside. Recycling durations allow a relative clock. Use nonnegative cosmic ages for first infall.
