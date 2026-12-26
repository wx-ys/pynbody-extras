# FEAT-0078: Render particle populations and measure finite SPH rays across cameras and time

[简体中文](zh-CN.md) · [Issue #137](https://github.com/wx-ys/pynbody-extras/issues/137)

## Goal

Render coloured particles directly and reuse camera geometry for finite scientific gas measurements. Retain the existing scalar preview and volume workflows. Implement the ideas independently using existing dependencies.

## Acceptance criteria

- [x] 1. Map each particle to RGB or a scalar lookup before summing independent families. Add an optional pixel footprint. Preserve linear signals and apply the display stretch once.
- [x] 2. Respect kernel support when culling, stream inputs in bounded blocks, combine distributed linear images, and provide optional multiresolution and WebGPU previews.
- [x] 3. Measure clipped SPH rays through Camera, View and Observation with shared geometry, physical units and multiple fields. Compare with Sightline.
- [x] 4. Interpolate stable particle IDs in physical time, handle periodic positions and missing IDs explicitly, support six-face and stereo cameras, and control previews on a remote host.

## Design and verification

Follow ADR-056. Keep display approximations independent of measurements. Use the existing viz layer and optional device boundary. Link tests to reference calculations, run examples and repository checks, and document limitations in both languages.

## Implementation and verification

- [Particle rendering](../../particle_rendering.md) covers per-family colour, block factories, field filters and the trusted-stream client. [Scaling](../../particle_scaling.md) describes sampling and the benchmark.
- [SPH cameras](../../sph_cameras.md) describes the physical fields and shared clipped intersections. Lengths from single-precision arrays are scaled in double precision to keep distant narrow kernels on their rays.
- [Motion](../../particle_motion.md) covers adjacent ID matching, physical time, six-face and parallel stereo views, and a resumable numeric frame writer.
- Run [the example](../../../examples/particle_observations.py) for two display layers and two calibrated maps on one detector. The tests include a real subprocess, an in-process two-rank collective, analytic kernel segments, individual Sightline comparisons, observation storage, replay and optional device checks.

## Boundaries

RGB previews use an orthographic camera. Interpolated particles are display samples. Scientific observations use one finite ray per valid pixel in four lens geometries. Overlapping SPH kernels do not supply ordered emission, coverage or peak depth. The caller supplies MPI, source partitions and a trusted transport. The worker returns 8-bit RGB. No new dependency or Splotch source is included.

## Outcome

The [particle renderer](../../particle_rendering.md) and [finite SPH measurements](../../sph_cameras.md) have separate contracts. Multi-node MPI and cross-machine SSH remain outside the local evidence.

[PR #138](https://github.com/wx-ys/pynbody-extras/pull/138) merged on 2026-12-25 (`aeb507e`). [Verification](handoff.md)
