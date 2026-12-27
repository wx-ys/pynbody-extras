# FEAT-0063 · Trace adaptive leaves in C++, integrate reconstructed moments and synthesize X-ray maps

[简体中文](zh-CN.md)

## Goal

Extend the measurements in [FEAT-0062](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0062/en.md) without changing existing constant-field requests. See [ADR-052](../../adr/0052-adaptive-and-spectral-observations.md).

## Acceptance criteria

- [x] Share ordered leaf segments between camera outputs using an optional native kernel. Compare clipped and periodic rays with the Python fallback, including empty rays, seams and face ties.
- [x] Support dispersion, variance, extrema and depth of the first peak for reconstructed Voronoi fields. Integrate linear weights over the valid path. Preserve the semantics of constant fields and existing projections.
- [x] Read an external yt APEC v3 table. Integrate named observer bands and return energy and photon emissivities. Reuse existing band calculations and explicit metal conventions.
- [x] Produce optically thin, redshift-aware maps with a camera, hardness and expected counts for an explicit ideal instrument. Preserve geometry when excluding emitting cells.
- [x] Validate all three changes on a local split snapshot and save quantitative maps and figures outside the repository. Run synthetic CI tests without downloads.

## Checks

Use analytic spectra and polynomials, independent line integrals and timing comparisons on the same detector. Run repository and native checks and update both guides.

## Outcome

Adaptive traversal and field integration support [X-ray maps](../../xray_maps.md). The emissivity table remains external.

[PR #104](https://github.com/wx-ys/pynbody-extras/pull/104) merged on 2026-12-23 (`a3c5468`). [Verification](handoff.md)
