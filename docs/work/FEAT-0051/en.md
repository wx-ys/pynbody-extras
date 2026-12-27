# FEAT-0051 · Accelerate ordered rendering, trace Voronoi cells and animate camera paths

[中文](zh-CN.md) · [Decision](../../adr/0040-voronoi-and-animation.md) · [Verification](handoff.md)

## Goal

Extend [FEAT-0050](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0050/en.md) using its Camera, TransferFunction,
ImageData and RenderResult. Keep the extension optional and support direct
piecewise constant fields on AREPO generators as well as Cartesian deposits.

## Acceptance criteria

- [x] Accelerate ordered Cartesian traversal and emission with optional C++ kernels.
  Verify against NumPy, including old extensions and invalid inputs.
- [x] Trace finite Voronoi rays from sites with explicit periodic images.
  Check path length, masks, units, reversals, narrow cells and independent integrals.
- [x] Provide a reusable CameraPath with custom and orbit sequences. Stream frames
  with stable orientation, fixed display settings and no duplicate loop endpoint.
- [x] Verify actual AGORA and cosmological AREPO data and provide a reproducible movie.
- [x] Check typed APIs, docs, native and Python tests including the full suite.

## Scope

Single snapshots. No time interpolation, gradients, original mesh connectivity
recovery or calibrated spectral transfer. Video encoding belongs to the example.

## Outcome

[PR #93](https://github.com/wx-ys/pynbody-extras/pull/93) merged on 2026-12-22 (`325b64a`). [Verification](handoff.md)

[The guide](../../volume_rendering.md) shows a direct projection and streaming orbit.
[The example](../../../examples/animate_volume.py) uses all AGORA gas sites and fixed
visual density windows. [Verification](handoff.md) records independent integrals,
local benchmark conditions and platform limits.
