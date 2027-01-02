# ADR-103 · Measurement boundaries in catalogues and histories

[简体中文](0103-catalogue-and-history-boundaries.zh-CN.md) · BUG-0039 · 2027-01-02

## Decision for review

### Physical samples

Stack profiles in the first field's physical unit. Each input supplies its own scale factor and Hubble parameter if needed. Missing conversion metadata is an error. Never attach a single snapshot to a stack. A caliper includes its boundary. The main sequence and sustained activity definitions put equality on the active side. Account for rounding where subtraction, logarithms or unit conversion can obscure equality. Preserve exact integer and zero-width matches, resolvable offsets, zero rates, missing data and the observed time requirement.

### Environments

Use a periodic tree to find candidates, then measure minimum-image separations from the original coordinates. Count a boundary neighbour in both the aperture and the depth cut. Keep the projection axis, half-depth and length convention with the ranks. Reuse the measured dimension and reject conflicting projections. The caller still supplies the appropriate reference density.

### Centred spherical overdensity

Use the reference densities and strict enclosed mass M(<r) of pynbody. Bound the search by twice the largest centred particle radius. This rotation-invariant diameter covers each Cartesian span and allows an exterior solution near the last shell. It cannot establish that a truncated selection contains the entire halo. Verify coverage separately. For each occupied radius, test the constant enclosed mass between that shell (excluded endpoint) and the next (included endpoint). At a shell boundary use the snapshot radii used by pynbody. When a root coincides with a shell within the rounding of the radial norm and density equation, use the shell radius and exclude the mass on it. Distinguishable separations on either side retain the strict membership test. Reject an empty candidate set. For one root retain pynbody's solution when it satisfies that interval and its density tolerance. Otherwise use the verified shell solution.

Several solutions require an explicit inner or outer choice. Record the policy in VirialRadius version 1 (previously 0). Recompute ambiguous or orientation-sensitive measurements before comparison. Preserve pinned records. Keep the distinct density slope, truncation and orbital boundaries of [ADR-076](0076-halo-boundaries.md).

### Histories

Within each branch, output, field and requested offset compare the owning database, input, calculation and pinned version before counting an observation once. Select versions explicitly when needed. Reject inconsistent physical values or validity even for manual windows. A candidate rejected by time matching is not a measurement. Preserve gap restarts, duplicate suppression and separate galaxy weighting.

NeighbourDensity also moves from version 0 to 1. Rerun periodic ranks that may have lost precision when wrapped, especially near a seam. The standalone functions have no stored calculator version. Record the analysis revision and rerun affected selections, ranks and summaries from their source observations.
