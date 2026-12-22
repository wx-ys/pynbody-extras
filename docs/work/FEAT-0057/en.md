# FEAT-0057 · Share ray traversal across observations and synchronize camera paths with volume time

[简体中文](zh-CN.md)

## Goal

After #98, the user requested shared C++ observation work and a physical time schedule for camera motion and evolving volumes through pynbodyext.viz. Retain the meaning of existing recipes and the single-camera and single-volume workflows.

## Acceptance criteria

- [x] Trace each batch once for multiple scalar maps and optional RGB, on Cartesian and Voronoi scenes. Match separate integrals, means, finite coverage, gradients, stellar emission and transmission. Opacity cannot shorten a scientific path.
- [x] Fuse ordinary reductions in optional C++ and keep a numerical fallback. Test malformed inputs, missing values, units, empty rays, independent weights and cancellation. Measure representative traversal counts and costs.
- [x] Pair a camera path with physical sample times, including irregular times. Render adjacent snapshots at the same pose for a display blend. Preserve identity of exact frames, bounded loading and one-axis APIs.
- [x] Verify public imports, replay, storage, real AREPO, benchmarks and project checks. Document limits.

## Non-goals

No physical interpolation of snapshot data, implicit camera interpolation, re-registration or new storage schema.

## Design and verification

See [ADR-046](../../adr/0046-shared-rays-and-camera-time.md) and [handoff](handoff.md). Compare with the existing independent projections and renderers and analytic ray cases.

## Outcome

Implemented [shared observations and physical camera time](../../../pynbodyext/viz/README.md#share-rays-and-move-through-time). The AGORA benchmark reduced five geometric ray traversals to one for four maps plus RGB. See the [example](../../../examples/viz_timeline.py) and [verification record](handoff.md). Merged in [#99](https://github.com/wx-ys/pynbody-extras/pull/99) at `15b00fe`.
