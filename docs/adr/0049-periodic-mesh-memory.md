# ADR-049 · Compact periodic geometry and exact natural neighbors

Original proposal · FEAT-0060 · Implementation merged · [PR #102](https://github.com/wx-ys/pynbody-extras/pull/102)

Extends [ADR-048](0048-conservative-mesh-interpolation.md).

Keep SciPy as the tessellator. Bound its input by subdividing large periodic data and completing the vertex stars with periodic neighbors. Encode a translated tetrahedron by its four generator indices and relative image offsets. Check the contributions from all four central corners before accepting the keys. Compute the integral once per canonical tetrahedron. Only the lookup tree needs references to translated cells.

The optional C++ locator owns positions and packed corner codes. Reconstruct the corners for a query in a candidate leaf. This exchanges some query arithmetic for lower retained memory. Never store lower precision coordinates for geometry. Keep the NumPy implementation available when bindings are absent. The numerical implementations share the same units and conservation semantics.

Compute Sibson weights by clipped overlap. For small neighborhoods, clip the inserted cell by the old bisectors and reuse temporary storage. For a high face count, intersect each contributing original cell with the query bisector and the query image's half-period walls. Sum image contributions by source ID and check the partition against the inserted volume. This also works off axis and for nearly collinear data, without perturbing the sites.

When exactly one coordinate varies, each old Voronoi cell is a slab between adjacent bisectors. Clip each slab in three dimensions against the query's self-image walls and bisector. Their disjoint contributions give the volume of the inserted cell. In a periodic box, consecutive generators and their transverse copies also define rectangular prisms with an empty circumsphere. Split each prism along the six monotone corner paths. The diagonals then agree on opposite faces, and each endpoint receives half of that prism's volume. This construction requires transverse periods. Finite collinear inputs still have no three-dimensional DTFE hull.

Keep these choices internal to the sampler. Calculator signatures, scientific fields, per-site mass normalization, storage and projection rules stay unchanged.
