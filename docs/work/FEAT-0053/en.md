# FEAT-0053 · Conserve Voronoi cell averages and render stellar populations through dust

[中文](zh-CN.md) · [Decision](../../adr/0042-conservative-stellar-rendering.md) · [Verification](handoff.md)

## Goal

[FEAT-0052](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0052/en.md) found a 7.7% difference in a sampled density map.
Separate true cell integrals from detector sampling and field-of-view effects.
Replace the stellar mass proxy when stellar ages, birth masses and metallicities
are available, and model direct light through foreground dust.

## Acceptance criteria

- [x] Compute finite and periodic Voronoi volumes, centroids and bounding radii.
  Include a SciPy reference and checks on asymmetric cells and actual data.
- [x] Preserve cell means or supplied cell integrals in a limited linear model.
  Verify nontrivial slopes and integrals independently of pixel sums.
- [x] Use pynbody SSP tables for three AB bands with explicit units, initial
  masses and out-of-grid behaviour. Check real stars inside the table.
- [x] Integrate wavelength-dependent extinction only to the source depth,
  including partial chords, with dust density or gas density and metallicity.
  Preserve existing grey emission and transfer calls.
- [x] Run repository checks and provide bilingual guidance and reproducible
  numerical and visual examples with real simulation data.

## Scope

The optional reconstruction assumes complete generator sets in a specified
domain. Exclude scattered light entering the beam, dust emission and full
spectra. Preserve the existing generator-based fit and mass proxy.

## Outcome

[PR #95](https://github.com/wx-ys/pynbody-extras/pull/95) merged on 2026-12-22 (`37b2e3e`). [Verification](handoff.md)

The [guide](../../conservative_starlight.md) and [example](../../../examples/render_stellar_dust.py) cover the mass and light calculations. The [verification log](handoff.md) separates 3D integration from finite detector sampling and records the stellar table limits.
