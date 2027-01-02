# ADR-106 · Public annotations and the photometric axis near circular symmetry

2027-01-02 · BUG-0041 · Decision for review

## Imports

Use the owning module's real types for runtime reflection, including the generated calculator source. Import light names from the standard library and already loaded dependencies. Resolve the image result through the existing lazy image type accessor. Calling typing.get_type_hints on a public object should not require a caller-supplied namespace. Reading the offline catalogue must remain independent of optional execution backends.

## Aperture measurements

The major axis is the eigenvector of the larger eigenvalue of the weighted, centred spatial second moment. Its direction is undirected modulo 180 degrees. With components A, B, C in xx, xy, yy order the split is hypot(A − C, 2B) and the trace is A + C. Keep the strict inequality split > 10⁻¹² trace. A zero trace, equality or smaller split leaves the direction and any misalignment undefined. Velocity-gradient validity remains independent.

The native and NumPy paths use their ordinary moments on well-resolved apertures. Near cancellation, use the same refinement on the original finite, positive-weight pixels. Treat binary coordinates and fluxes as integers in respective common binary units. Form W Σ(wx²) − (Σwx)² and the analogous cross and y terms. The common factors cancel in the split test and the angle. Compare squares before converting the direction to floating point. Accumulate nested apertures in radius order so a pixel contributes once to the refinement. The numerical guard controls this extra work only. It does not widen the scientific cut. Do not replace unrelated velocity or flux statistics.

Use version 2 for ProjectedKinematics and the projected_kinematics bin operation. Rebuild affected recipes from their inputs. No migration or compatibility layer. For standalone maps, recompute the affected apertures from the measured moment maps. Retain immutable stored values.

## Implementation scope

Keep the already corrected ray replay and corner handling. Recheck them against independent controls. Centralize the Python spherical expansion limits and keep native bounds enforced independently. Remove unused internal arguments and inactive runtime alternatives after checking callers, including the preview renderer. Preserve actual transform and observer tokens, dynamic factories, registered callbacks and the separate smoothing-length dependence of kernel weights.
