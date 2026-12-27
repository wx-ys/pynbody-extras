# FEAT-0054 · Accelerate volume sampling, projection and attenuated starlight

[中文](zh-CN.md) · [Decision](../../adr/0043-volume-kernels-and-image-views.md) · [Verification](handoff.md)

## Goal

Accelerate repeated numerical operations in the volume workflows introduced by
[#92](https://github.com/wx-ys/pynbody-extras/pull/92) through #95. Explain
how they fit the typed bins, recipe replay and image processing contracts.

## Acceptance criteria

- [x] Move ordered midpoint construction, affine sampling and scalar moments
  to optional C++ kernels. Preserve periodic images, limited gradients,
  missing fields and positive weights.
- [x] Accumulate stellar light with foreground attenuation in C++ for both
  volume types. Check partial chords, RGB dust and empty rays.
- [x] Accelerate the shared gas transfer function on large batches. Compare
  mixed windows, opacity, masks, zeros, unit conversion and invalid weights.
- [x] Retain NumPy paths for older and missing extensions. Verify numerical
  agreement, invalid inputs, order and batch invariance.
- [x] Exercise and document the relationship to Bin2D, Bin3D and ImagePost,
  including detached results, units and pixel order.
- [x] Make the post view available when both packages are imported in either
  order, without eager plotting imports. Reject explicit Cartesian bounds in
  mismatched units before assigning particles and losing the original units.
- [x] Validate masked camera parameters before freezing projection recipes
  and accept the same scalar length units as Camera.
- [x] Compare representative workloads and run repository and full checks.

## Scope

Keep public science models, recipe identities and optional dependencies stable.
Python owns the camera, units, transfer definitions and output adapters.

## Result

The [guide](../../volume_rendering.md#connect-bin2d-bin3d-and-imagepost)
shows the direct 2-D and projected 3-D recipes. The same image operations
work on a direct Voronoi projection once calculate is loaded. The spatial
index and the RGB frame remain outside the portable bin recipe.
Recompute old measurements if their explicit boundaries used the wrong
units. See the [AGORA benchmark](../../../benchmarks/compare/volume.py) and
[numerical checks](handoff.md). [PR #96](https://github.com/wx-ys/pynbody-extras/pull/96)
merged as `baaba7c`. The follow-up [FEAT-0055](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0055/en.md)
extends the recipe and storage interfaces.
