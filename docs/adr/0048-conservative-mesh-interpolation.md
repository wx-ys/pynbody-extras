# ADR-048 · Natural-neighbor and Delaunay reconstruction

Original proposal · FEAT-0059 · Implementation merged · [PR #101](https://github.com/wx-ys/pynbody-extras/pull/101)

A measured Voronoi source supplies distinct physical sites, optional periods and scalar fields. Keep geometry, spatial indexes and scratch buffers outside saved payloads. Sample Sibson weights from volumes transferred to an inserted Voronoi cell. Finite cells need an explicit clipping box and periodic cells use the declared orthogonal box. Linear interpolation uses Delaunay tetrahedra, with no finite extrapolation beyond the convex hull.

Interpret a mass field as one nonnegative mass per distinct site. Convert to density using the clipped or periodic Voronoi volume for natural neighbors and one quarter of the incident tetrahedral volumes for DTFE. The linear density integral on a tetrahedron is its volume multiplied by the mean of its four vertex densities. This gives the DTFE integral an exact mass budget. Sibson point samples have no corresponding guarantee.

For conservative Cartesian output distribute each site's mass with the interpolation weights at voxel centers multiplied by voxel volume, normalized independently per site. Deposit an unresolved site in the voxel containing it. Require the complete source domain. This is a conservative discrete remap with discretization error. It is distinct from exact overlap integration and ordinary point sampling. Do not use a global correction, invent mass for missing values, or treat a cropped field as a full periodic box.

Compute geometry and weight reductions in optional C++ with reference fallbacks. Keep adapters in viz and numerical operations in plot.volume. Bind the same remap as a registered Post returning VolumePlan for Calculator sources. Its static settings identify the method, source field, domain, grid and conservation policy. Existing views, tiles, posts, timelines and storage consume ordinary VolumeData without changes to their physical integrators.
