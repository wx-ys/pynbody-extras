# ADR-099 · Cell membership and oriented triangular surfaces

[简体中文](0099-grid-and-surface-geometry.zh-CN.md) · BUG-0035 · 2027-01-02

## Decision for review

### Physical cuts

The inclusive boundary belongs to the high side. Compare represented values exactly. A rounded unit round trip at a ridge can change whether a thin region is selected. Inspect adjacent cuts for sensitive results. A bare cut has the scale of the measured field. A quantity has its own units and conversion context. Resolve each supplied array at its own epoch, promoting single-precision values before multiplying. A physical cut must never supply a missing epoch to another field. Resolve static cuts before signing the recipe so replay needs no live reference to the defining snapshot. A top-level field mask excludes samples. Reject nested masks that array coercion would discard.

For two layers with densities 1 and 3, a cut of 0.25 in units of a⁻³ times the density unit gives a plane at a = 0.5 and no crossing at a = 1. Both results must survive a shared pipeline and key reconstruction in either order.

### Grid groups

A group ID addresses a level and an ordered set of cells. Store the axis names and independent edge arrays in kpc with the labels. Require matching physical boundaries before applying them to a density grid or extracting a filament. Check auxiliary grids by the same rule. Compare absolute coordinates with 10⁻¹² of the smaller minimum cell width on each axis. A unit round trip can move a coordinate by one representable step. Permit that step only below half a cell width, where the nearest boundary is unambiguous. If a displacement and rounding are indistinguishable within that tolerance, keep the original grid as the reference. Rebuild groups after moving or permuting cells. Require one complete physical volume per node, converted to kpc³.

Different scalar fields may legitimately be measured on the same cells. The layout check does not establish a common epoch or population. Retain source receipts and verify those separately. A public clump tree owns its levels and membership alongside its topology. The internal catalogue may borrow arrays for a single synchronous measurement.

### Surface measurements

Copy positions and integer face indices at construction. Take the ordered vertex triples as the definition of each oriented triangle. Reconstruct from them before quadrature and check any supplied derived columns in common units. Reject a missing face index or inconsistent geometry. A missing field sample still reduces the appropriate coverage. Calibrate vectors and weights separately before their units can cancel in a vector integral. Independent scalar statistics retain the native units of each column and report its available a and h factors for detached conversion.

Reject a velocity-channel axis on an input declared to be a spatial volume. Before interpolation, check the whole unmasked grid of physical densities, pressures and specific internal energies for negative values. This adopts the existing transport convention for simple mass flux too. An arbitrary weight or scalar statistic may be signed. Coverage measures the available samples on the supplied triangles. It cannot establish that a missing region of the original grid would have contained no additional surface.

For a nonempty mesh check that every directed edge has exactly one opposite partner. Build edge-connected shells from these pairs. Use a local vertex as origin and sum signed tetrahedral volumes separately on each shell. Report outward only when all signed volumes are positive. Sum those same volumes for the virial report, independently of the reference centre for the moments. Preserve the caller's signs in the flux. Reject an inward shell in a closed virial budget. This rule cannot decide self-intersections or which nested shells represent cavities. Inspect those meshes separately.

## Recipe impact

| Recipes | Version | Why to recompute |
| --- | --- | --- |
| GridClumps, IsoSurface | 0 → 1 | Physical thresholds, membership and grid layout |
| GridClumpCatalogue | 1 → 2 | Cell alignment and volume verification |
| FilamentSkeleton | 0 → 1 | Group masks tied to the supplied cells |
| SurfaceFlux, SurfaceStatistics, SurfaceIntegral, SurfaceTransport | 0 → 1 | Verified geometry and physical field scales |
| AngularMomentumFlux, VirialSurface | 0 → 1 | Component orientation and geometry |

Keep pinned results as historical measurements. Older group labels remain usable by clump_tree. Recompute from the original grid before combining them with another measurement. No conversion can recover a missing axis order from a square label array alone. The interpolation, centroid quadrature, signed advection law and treatment of unsupported area remain unchanged.
