# Native solvers and measurement kernels

[简体中文](README.zh-CN.md) · [Installation](../README.md#installation) · [Package map](../pynbodyext/README.md) · [Array ownership](../docs/adr/0038-native-array-ownership.md)

[bindings/module.cpp](bindings/module.cpp) defines the optional pybind11 module `pynbodyext._native`.
Python selects particles, converts units and defines recipes. C++ operates on numerical arrays.
Keep borrowed inputs unchanged until a call returns. A reusable [Gravity](../pynbodyext/gravity/base.py)
owns its source data. Rebuild it after changing positions, masses or softening lengths.

## From a task to the code

| Task | Native source | Python adapter | Tests |
| --- | --- | --- | --- |
| Check extension loading | [bindings/module.cpp](bindings/module.cpp) | [util/deps.py](../pynbodyext/util/deps.py) | [Availability](../tests/test_native_availability.py) |
| Fit elliptical isophotes | [Harmonic solver](image/isophotes.cpp) | [Image coordinates and units](../pynbodyext/imaging/image/_ellipse.py) | [Profiles](../tests/test_fit_isophotes.py), [replay](../tests/test_fit_isophotes_post.py), [parallel fits](../tests/test_isophote_parallel.py), [benchmark](../benchmarks/compare/isophote_scaling.py) |
| Fit odd velocity harmonics | [Kinemetry](image/kinemetry.cpp), [shared detector and harmonic systems](image/ellipse.hpp) | [Velocity units and profile](../pynbodyext/imaging/image/_kinemetry.py) | [Velocity fields](../tests/test_kinemetry.py), [replay](../tests/test_kinemetry_post.py) |
| Project particle velocities and accumulate apertures | [Kinematics](measurements/kinematics.cpp) | [Moments](../pynbodyext/calculate/bins/_measurements/_kinematics.py), [apertures](../pynbodyext/kernels/kinematics.py) | [NumPy parity](../tests/test_projected_kinematics_native.py) |
| Filter detector vector fields | [Direct, enhanced and oriented LIC](image/lic.cpp), [Fast LIC](image/lic_fast.cpp), [UFLIC](image/lic_unsteady.cpp) | [Steady](../pynbodyext/imaging/image/lic.py), [temporal](../pynbodyext/imaging/image/uflic.py) | [Direct and oriented](../tests/test_lic_native.py), [sliding windows](../tests/test_lic_fast_native.py), [ordered scatter](../tests/test_uflic_native.py) |
| Compute a joint field or its tidal tensor | [Pair derivatives](gravity/field.cpp), [packing and direct loops](gravity/direct.cpp) | [Prepared fields](../pynbodyext/gravity/_solver.py) | [Joint versus separate](../tests/test_gravity_joint.py), [cancellation](../tests/test_gravity_precision.py) |
| Sum periodic images and reciprocal modes | [Screened pairs](gravity/periodic.cpp), [Fourier sums](gravity/reciprocal.cpp) | [Ewald](../pynbodyext/gravity/_ewald.py) | [Reference and gauge](../tests/test_gravity_ewald.py), [structure factors](../tests/test_gravity_modes.py) |
| Deposit, interpolate or restrict a short sum | [Mesh stencils](gravity/mesh.cpp), [cell lists](gravity/short_range.cpp) | [FFT and diagonal](../pynbodyext/gravity/_mesh.py), [splitting](../pynbodyext/gravity/_split.py) | [Modes](../tests/test_gravity_mesh.py), [patches](../tests/test_gravity_refinement.py) |
| Translate moments or local expansions | [Point walk](gravity/walk.cpp), [dual tree](gravity/fmm.cpp), [translations](gravity/multipole/local.cpp) | [Shared hierarchy](../pynbodyext/gravity/_hierarchy.py) | [Point walk](../tests/test_gravity_walk.py), [FMM and error control](../tests/test_gravity_fmm.py) |
| Compute potential or acceleration | [Direct sum](gravity/direct.cpp), [softening kernels](gravity/kernel.cpp), [octree](gravity/octree.cpp), [traversal](gravity/traversal.cpp), [multipoles](gravity/multipole/) | [Snapshot conversion](../pynbodyext/gravity/pyn_gravity.py), [solver](../pynbodyext/gravity/base.py) | [Solvers](../tests/test_gravity.py), [array views](../tests/test_gravity_views.py), [matched rows and pair lengths](../tests/test_gravity_particle_targets.py) |
| Evaluate smooth potential coefficients and gradients | [Spherical and cylindrical fields](measurements/orbit_fields.cpp) | [Potential models](../pynbodyext/analysis/potential.py) | [Parity, axes and domain checks](../tests/test_orbit_native.py) |
| Search six-dimensional ellipsoids in local metrics | [Shared search tree](measurements/phase_space.cpp) | [Entropy partition and kernels](../pynbodyext/kernels/_phase_space.py) | [Exhaustive and transformed searches](../tests/test_phase_space_native.py) |
| Build SPH particle–cell pairs per slab | [image/scatter.cpp](image/scatter.cpp) | [_sph/scatter.py](../pynbodyext/calculate/bins/_sph/scatter.py) | [Support limits](../tests/test_scatter_support.py), [views](../tests/test_scatter_views.py) |
| Select 2-D SPH images and fuse totals | [Event index](image/scatter_index.hpp), [reductions](image/scatter_sums.hpp) | [Slab dispatch](../pynbodyext/calculate/bins/sph_render.py) | [Index](../tests/test_scatter_index.py), [totals](../tests/test_scatter_sums.py), [maps](../tests/test_sph_centre.py) |
| Reduce ordinary bin percentiles | [measurements/percentile.cpp](measurements/percentile.cpp) | [_query_engines.py](../pynbodyext/calculate/bins/_query_engines.py) | [Percentiles](../tests/test_bin_native_percentiles.py) |
| Select ellipsoidal shells | [measurements/ellipsoid.cpp](measurements/ellipsoid.cpp) | [shape.py](../pynbodyext/extensions/properties/shape.py) | [Shell membership](../tests/test_ellipsoid_native.py) |
| Project Cartesian grids and light-cone shells | [measurements/grid_projection.cpp](measurements/grid_projection.cpp) | [Ordered chords](../pynbodyext/util/rays.py) | [Rays](../tests/test_grid_projection_native.py), [corners and thin cells](../tests/test_scientific_boundaries.py), [shells](../tests/test_lightcone_native.py) |
| Trace Cartesian cells and compose ordered emission | [Cell traversal](measurements/grid_projection.cpp), [composition](measurements/volume.cpp) | [Rendering](../pynbodyext/imaging/volume/render.py), [transfer](../pynbodyext/imaging/volume/transfer.py) | [Native parity](../tests/test_volume_native.py) |
| Trace adaptive leaf cells in camera order | [Leaf traversal](measurements/grid_projection.cpp) | [Leaf volume](../pynbodyext/viz/leaves.py) | [Periodic and clipped paths](../tests/test_leaf_native.py) |
| Smooth Cartesian fields and differentiate along a physical axis | [Separable Gaussian and finite differences](measurements/volume_ops.cpp) | [Volume operations](../pynbodyext/calculate/bins/_volume_ops.py) | [Reference comparison](../tests/test_volume_grid_ops.py), [native inputs](../tests/test_volume_grid_ops_native.py) |
| Compare two linear bands or stretch three channels | [Ratios, colours and RGB](measurements/multiband.cpp) | [MultibandImage](../pynbodyext/imaging/volume/multiband.py) | [Native parity](../tests/test_volume_multiband_native.py) |
| Convert units and mask strided arrays | [Array conversion](measurements/viz_arrays.cpp) | [Image and grid input](../pynbodyext/calculate/bins/_viz_arrays.py) | [Native parity](../tests/test_viz_array_native.py) |
| Generate panorama and equisolid fisheye rays | [Detector directions](measurements/wide_camera.cpp) | [Camera](../pynbodyext/util/camera.py) | [Ray parity](../tests/test_viz_wide_native.py) |
| Find cell outlines and interpolate point samples | [Mesh diagnostics](measurements/mesh_diagnostics.cpp) | [Slices and profiles](../pynbodyext/viz/diagnostics.py) | [Validation](../tests/test_viz_diagnostics_native.py) |
| Compute Sibson overlaps and locate Delaunay tetrahedra | [Voronoi cells](measurements/voronoi.cpp), [tetrahedral locator](measurements/dtfe.cpp) | [Sibson](../pynbodyext/imaging/volume/_sibson.py), [DTFE](../pynbodyext/imaging/volume/_dtfe.py) | [Cell overlaps](../tests/test_viz_sibson_native.py), [barycentric coordinates](../tests/test_viz_dtfe_native.py) |
| Interpolate sparse rows and integrate site support | [Weight reductions](measurements/interpolation.cpp) | [Conservative remap](../pynbodyext/imaging/volume/interpolation.py) | [Sparse inputs](../tests/test_viz_interpolation_weights.py), [mass and replay](../tests/test_viz_interpolation.py) |
| Accumulate multiple projections over the same ray segments | [Fused moments](measurements/observation.cpp) | [Reduction](../pynbodyext/imaging/volume/_reduce.py) | [Native boundary](../tests/test_viz_reduce_native.py), [shared rays](../tests/test_viz_shared_rays.py) |
| Share endpoint ordering across ray percentiles | [Inverse path distribution](measurements/ray_percentiles.cpp) | [Distribution reduction](../pynbodyext/imaging/volume/_distribution.py) | [Sightline queries](../tests/test_sightline_queries.py), [precision](../tests/test_ray_percentiles_precision.py) |
| Trace finite and periodic Voronoi cells | [Nearest-site traversal](measurements/voronoi.cpp) | [Generator index](../pynbodyext/util/voronoi.py) | [Native parity and ownership](../tests/test_voronoi_native.py) |
| Locate and integrate reconstructed fields | [Midpoints](measurements/volume.cpp), [affine samples and moments](measurements/gradient_moments.cpp) | [Gradients](../pynbodyext/imaging/volume/gradients.py) | [Rays](../tests/test_volume_midpoints_native.py), [weighted moments](../tests/test_volume_moments_native.py) |
| Evaluate gas layers and attenuate stellar light | [Transfer](measurements/transfer.cpp), [stellar light](measurements/stellar.cpp) | [Gas](../pynbodyext/imaging/volume/transfer.py), [stars](../pynbodyext/imaging/volume/stars.py) | [Coefficients](../tests/test_volume_coefficients_native.py), [foreground depth](../tests/test_volume_stars_native.py) |
| Measure Voronoi volumes, centroids and enclosing radii | [Bisector clipping and tetrahedral integration](measurements/voronoi.cpp) | [Generator index](../pynbodyext/util/voronoi.py) | [Analytic cells and independent half-space intersections](../tests/test_voronoi_cell_geometry.py) |
| Integrate velocity channels | [measurements/ppv.cpp](measurements/ppv.cpp) | [ppv.py](../pynbodyext/extensions/properties/ppv.py) | [PPV](../tests/test_ppv_native.py) |
| Deposit SPH quantities conservatively | [measurements/deposition.cpp](measurements/deposition.cpp) | [_deposition.py](../pynbodyext/calculate/bins/_measurements/_deposition.py) | [Deposition](../tests/test_deposition_native.py) |
| Find connected particle groups | [measurements/clumps.cpp](measurements/clumps.cpp) | [clumps.py](../pynbodyext/extensions/postprocessors/clumps.py) | [Clumps](../tests/test_clumps_native.py) |
| Accumulate moments in chunks | [measurements/chunk_moments.cpp](measurements/chunk_moments.cpp) | [particle_chunks.py](../pynbodyext/extensions/properties/particle_chunks.py) | [Moments](../tests/test_chunk_moments_native.py) |

[measurements/kernels.hpp](measurements/kernels.hpp) declares the registration functions.
[measurements/column.hpp](measurements/column.hpp) provides strided views of floating-point columns.
Measurement and scatter adapters retain fallback implementations. Gravity and `bins["vcirc"]` require the extension.

## Fast LIC replay

Keep the two interpolation fractions in double precision. The first cell and one byte per sample reconstruct the original tagged addresses. The low five bits encode a cell displacement in a 5 × 5 neighbourhood. The other bits flag exact grid coordinates and the two nearest-pixel choices. If a step cannot be encoded, the first render still completes and the plan is discarded.

Whole-image calls write 64-seed tiles. The public batch binding retains its original array layout. Large cached batches use two bit planes to assign each hit to one of four output ranges. Iterate rows, tiles and set bits in order, including the last partial tile. Check the partition test with `OMP_NUM_THREADS` set to 1, 2 and 4 before Python starts.

The [Fast LIC kernel](image/lic_fast.cpp) uses SSE2 where the target already supports it. Define `PYNBODYEXT_LIC_SCALAR` at compile time to check both tracing and replay without explicit intrinsics. For an isolated replay comparison, the native plan exposes `simd_width`, `sample_count` and `render(noise, kernel, simd=False)`. The [parity tests](../tests/test_lic_fast_simd.py) compare both paths with ordered native batches. The [user guide](../docs/line_integral_convolution.md) describes the memory budget.

## SPH slabs

[ADR-058](../docs/adr/0058-centre-sampled-sph.md) applies to two-dimensional centre sampling.
Try the event bitset with at least 4096 images and eight slabs when estimated
active occupancy is below half. Enumerate original image ordinals, including
distinct periodic copies. Release the index at batch end. Built-in additive
batches with at least 4096 images independently qualify for fusion. Each worker
owns disjoint pixels, preserving addition order and double product rounding.
Index and fused slab scratch have separate 512 MiB limits. Snapshot data,
outputs and fallback pair storage are additional. Retain full scans if the index
cannot be built. Use pairs for unsupported batches or overflowing slabs.

## Periodic reconstruction

[Periodic DTFE](measurements/dtfe.cpp) consumes normalized positions and four uint32 codes per tetrahedron. Each code is the generator index plus the generator count times a three-bit image offset. The locator owns the data it needs after construction. Its search copies across seams contribute no extra volume. [Sibson](measurements/voronoi.cpp) clips either the inserted cell or the original cells, including the query image walls. An exactly axis-aligned line admits direct slab clipping.

Run the [block tests](../tests/test_viz_dtfe_memory.py), [line integrals](../tests/test_viz_mesh_lines.py) and [Sibson stress sweep](../tests/test_viz_sibson_performance.py) after changes. See [ADR-049](../docs/adr/0049-periodic-mesh-memory.md) and the [fresh-process benchmark](../benchmarks/compare/viz_mesh_scaling.py).

[Sparse sampling](measurements/interpolation.cpp) applies each query row to several physical columns in a single traversal. Non-finite values affect only their column at positive weight. Global support sums use a compensation array per site across successive blocks. Keep the borrowed inputs stable during the call. See [ADR-050](../docs/adr/0050-shared-mesh-grids.md) and [native parity tests](../tests/test_viz_multifield_native.py).

## Orbital fields

The [cylindrical evaluator](measurements/orbit_fields.cpp) takes 1 + 2m
real amplitudes up to m = 128. Keep the dimension guard aligned with
`MAX_HARMONIC` in [the NumPy evaluator](../pynbodyext/kernels/_cylindrical.py).
Its trigonometric recurrence uses constant space per point. Rebuild for
orders above 32, then run [axis and parity tests](../tests/test_orbit_native.py)
and the [angular experiment](../benchmarks/compare/adaptive_angular.py).

## Rebuild and verify

From the repository root, use a C++17 compiler. [setup.py](../setup.py) probes OpenMP and
falls back to a serial build. Set `PYNBODYEXT_OPENMP=0` to request a serial build explicitly.

```sh
uv sync --frozen --all-packages --all-extras --reinstall-package pynbodyext-core
uv run --no-sync python -c "import pynbodyext._native as native; print(native.__file__)"
uv run --no-sync python -m pytest tests/test_native_build_flags.py tests/test_native_availability.py
```

Run the tests in the relevant row after the import succeeds. With Make and g++, `make cpp-test`
runs the standalone [gravity tests](gravity/tests/test_core.cpp). Use `make test-all` for the full Python suite.

The [direct](gravity/direct.cpp) and [tree](gravity/traversal.cpp) walks include
[rounding.hpp](gravity/rounding.hpp) first. This keeps ordinary multiply-adds
separate under GCC and Clang. It preserves the accumulation order and
rounding of each single output when the joint loop has more live values.
Keep explicit `std::fma` calls for distances and periodic displacement.
The standalone suite checks packed, odd-length and self walks for **exact**
agreement on one build. On an x86-64-v3 host with GCC, also try
`make cpp-test OMP_FLAGS="-fopenmp -march=x86-64-v3 -ffp-contract=fast"`
to exercise contraction. No bitwise match across CPU types is assumed.
