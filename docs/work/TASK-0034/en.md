# TASK-0034 · Verify shared particle histories across halo, torque and gas measurements

[简体中文](zh-CN.md) · [Halo measurements](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0086/en.md) ·
[Torque budgets](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0085/en.md) · [Gas thermochemistry](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0088/en.md)

## Context

Position-only samples are sufficient to reconstruct orbital turns.
An angular momentum budget requires masses, positions and velocities.
Both interfaces share `ParticleSample` and `particle_trajectories`.
Preserve the meaning of an omitted velocity across their common timeline.

## Acceptance criteria

- [x] Exercise two populated frames with the same stable ID and measured mass.
  Reject an omitted velocity with a descriptive `ValueError` on both direct
  trajectories and a sample mapping. Preserve a measured zero velocity.
- [x] Validate the required fields when preparing a trajectory budget.
  Keep missing frames, gravitational torque samples and position-only
  halo measurements on their existing paths.
- [x] Retain all public names and registrations. Rebuild generated
  routes, inventory, audit reports, registries, query types and discovery
  from the integrated source.
- [x] Reject unknown presence flags, misordered or duplicate snapshots and
  truncated frame metadata. Direct trajectories must meet the same
  timeline and array requirements as assembled samples. Require nonnegative
  integer snapshot numbers, integer particle IDs and an ID field name.
  Reject malformed frame statuses and references before reading any epoch.
- [x] Test the combined tree with rebuilt native code, including
  the complete regression suite and platform checks.

## Test plan

Run `uv run --no-sync python -m pytest tests/test_particle_history_integration.py tests/test_angular_momentum_budget.py`.
Exercise the three domains in one process, rebuild the native extension
and run `make check` and `make test-all` on the combined tree.

## Numerical controls

Replaying the six new cases with the original torque reader gave three
failures and three passes. Both missing-velocity calls indexed `None`.
A truncated mass column also reached invalid indexing. The integrated
reader validates all required arrays before reading the first epoch.
In the two-output control, a particle of 2 Msol at 3 kpc changes its
transverse speed from zero to 4 km/s. Both entry points recover a change
of 24 Msol kpc km/s in the z component of angular momentum.

A separate eleven-output pipeline checks a 12 kpc first apocentre at
7.25 Gyr, the sign of the gravitational torque, hydrogen conservation and
agreement between samples and torque results for the measured angular
momenta. It replays both velocity settings under the same family filter.

For a local check on halo 274 at outputs 98 and 99, intersect the first
131,072 high-resolution dark matter IDs in the first file of each output.
Draw 256 common particles and independently permute their row order.
Choose 512 non-star-forming gas cells from the same part of each output.
Use physical minimum-image displacements from the catalogue centre,
the cohort median peculiar velocity and a fixed softening of 0.15 kpc.
The relative norm errors were below `2e-12` for angular momentum against
an independent sum, `6e-12` for gas torques against explicit pairs and
`1e-15` for hydrogen conservation. Both position-only inputs raised
`ValueError`. All 256 orbits were left-censored. This limited selection
checks field alignment and units. It cannot establish the full force
budget or resolve a first orbit.

## Reproducible direct gravity

The integration run exposed three failures in the exact comparison of
strided and packed gravity inputs. The first differing bytes were 536,
104 and 48. Fixing the order of the three squared coordinate differences
restored those comparisons. An additional native test with nonuniform
softenings still failed when multiply-add contraction was enabled.

- [x] Use the same rounding order for `dx² + dy² + dz² + h²`, including
  the Plummer softening. Preserve the fused operation on hardware that
  supports it. Leave the physical softening convention unchanged.
- [x] Compare both potentials and accelerations at repeated targets for
  packed and strided masses in single and double precision. Exercise a
  softening whose square is inexact and the scalar tail of an odd batch.

In an independent check compiled with contraction enabled, 179 of 1,800
layout comparisons still differed after fixing only the three coordinates.
With the same rule for the softening term, all 506,160 output components
matched. This checks layout independence within a build. Different
hardware may still round the same sum differently.

## Shared timeline and release checks

An unknown presence flag must never act as an observed particle.
Keep one status and reference per frame, even when their values are
`None`. Reject duplicate or reversed snapshot numbers. Check the array
axes before indexing. The two input forms have the same requirements
for measured quantities and particle presence.

In 36 irregular periodic histories, change the physical box length,
wrap a moving centre, permute rows and change the input units. Both
budget modes and both entry points gave 144 successful comparisons
against independent sums and 144 rejections of missing velocities.
The largest relative norm difference was below `1.21e-14`. These
controls test alignment and units. They do not estimate physical
uncertainties in the forces or time interpolation.

The [first corrected integration](https://github.com/wx-ys/pynbody-extras/commit/6f465ab81658a86f357df3794bd67dd91e1e5a62)
passed [the base checks](https://github.com/wx-ys/pynbody-extras/actions/runs/52114654925)
and [the platform suite](https://github.com/wx-ys/pynbody-extras/actions/runs/52114709260).
A subsequent change evaluated both pair factors before accumulation.
Without the ordered softening term, 193 of the 1,800 comparisons
still differed. All matched with both changes together.
[PR #174](https://github.com/wx-ys/pynbody-extras/pull/174) records
the full results for the final combined commit.
