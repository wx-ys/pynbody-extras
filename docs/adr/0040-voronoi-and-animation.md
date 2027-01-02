# ADR-040 · Ordered kernels, Voronoi generators and camera paths

Original proposal · FEAT-0051 · Implementation merged · [PR #93](https://github.com/wx-ys/pynbody-extras/pull/93)

Extends [ADR-039](0039-cartesian-volume-rendering.md).

## Decision

Keep camera geometry, units, masks and the transfer function in Python. Add
optional numeric bindings for Cartesian cell crossings and ordered composition.
Preserve the Python paths for absent or older extensions. Follow the existing
[array ownership contract](0038-native-array-ownership.md).

A nearest-site Voronoi cell is convex. On a finite segment, squared distances
have a common quadratic term. Given the winners at both ends, inspect their
bisector. If another generator is closer there, split and continue. Otherwise
the two winning cells cover the segment. Treat periodic images as separate
generators and keep ray positions unwrapped. Supply all sites, since discarding
a generator outside the view can change a cell inside it. A finite ray bounds
the open tessellation. Explicit box lengths enable periodicity.

Keep the spatial index separate from the emission model. Both representations
feed ordered samples to the same transfer function. The index is an in-memory
object, independent of snapshots and the portable calculator value format.
Generate views lazily from individual cameras. External encoders belong to
examples so the package can stream frames without opening windows or files.

## Limits

First-order fields describe the Euclidean tessellation implied by the input.
Saved mesh faces, gradients and boundary conditions are not inferred. The
movie shows one snapshot from different viewpoints. Doppler coloring must
track each new sightline. The example uses scalar fields valid in every view.
