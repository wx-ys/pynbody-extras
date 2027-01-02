# BUG-0035 · Keep grid selections and surface fluxes tied to their physical geometry

[Handoff](handoff.md) · [ADR-099](../../adr/0099-grid-and-surface-geometry.md)

## Scope

Stage 4, second batch. A grid threshold can alter connectivity at a single cell. A reversed face can change a transport sign. Preserve the physical interpretation under independent unit conversions, portable recipe replay, equivalent layouts and detached input arrays.

## Acceptance

- [x] Compare direct and reconstructed cuts at an inclusive bridge. Test two epochs in the same pipeline in either order. Exclude masked samples and reject ambiguous nested masks.
- [x] Snapshot tree membership. Apply labels only to matching ordered cells, including the group mask for a filament. Verify physical volume shape and units. Reject an offset even far from the coordinate origin.
- [x] Isolate vertex and face arrays. Recheck geometry at integration and distinguish missing geometry from missing field coverage. Convert weights and vectors using their own scales. Keep native units and available conversion context for scalar statistics. Distinguish spatial grids from velocity cubes and validate physical density before interpolation.
- [x] Check shell orientations separately and require their combined volume to be independent of the moment centre. Preserve signed flux, reject an inward closed virial boundary and retain support for open patches.
- [x] Version the affected recipes, preserve old pins and document recomputation. Run focused, integration and full checks.

## Verification plan

Reproduce with small manufactured grids, a planar cut, a triangle of unit area and two tetrahedra. Use known cell masses and the divergence theorem for independent references. Compare direct calls with a shared graph and detached results. Record test outcomes and limits in the handoff.

## Evidence and review

The initial 31 controls reproduced 29 failures. The final 38 controls include replay, an independent divergence integral and translated two-shell volumes. All 597 focused checks passed. The full suite passed 10914 tests. The 11 optional pandas skips were covered by rerunning all six affected modules with pandas. No external PostgreSQL run.

Review the version table in ADR-099. Keep historical pins and recompute groups before combining old labels with grids. Review coverage and sensitivity to thresholds, interpolation and resolution independently. See the [handoff](handoff.md).

## PR review

Keep detached array cuts read-only on both surface and clump plans, including quantities supplied as a sequence. Verify masked vertices and reserved group IDs before indexing. Document the returned layout and calibration metadata on the calculators. Distinguish private kernel implementation from shared numerical routines used by postprocessors.

## Integration

Merged in [#194](https://github.com/wx-ys/pynbody-extras/pull/194) at `86d62f0d`. The same selected cells and the expected flux signs survive changes of units, layout and orientation. See the [integrated checks](../../design/measurement-replay.md).
