# Performance measurements

[简体中文](README.zh-CN.md) · [Repository map](../README.md#repository-map) · [Native kernels](../cpp/README.md)

| Question | Entry point |
| --- | --- |
| Action accuracy, phase coverage and migration budgets | Run [actions.py](compare/actions.py) with `--particles 384 --scan`. For a measured series see the [replay instructions](../docs/migration.md). |
| Which static field resolves my signal? | [Analytic controls](compare/adaptive_accuracy.py), [localized torque](compare/adaptive_angular.py), [downstream comparison](compare/adaptive_dynamics.py), [scaling](compare/adaptive_scaling.py) and [measured results](../docs/adaptive_validation.md) |
| What does each gravity method cost at a given accuracy? | [Matched problems, memory, errors and Pareto fronts](gravity.md) |
| How does gravity performance change across revisions? | [ASV gravity suite](bench_gravity.py), [prepared fields](bench_gravity_solvers.py) and [configuration](../asv.conf.json) |
| What can this component search detect? | [Reproduce the held-out controls, interval coverage, masked noise and independent performance checks](photometric_validation.md). |
| How fast and stable are projected fits? | Run [photometric_decomposition.py](compare/photometric_decomposition.py) with `--size 64 --repeats 3 --draws 16`. Compare variable projection, joint fitting and fixed shapes, then test pure disks and injected bulges. Add `--sampling` to measure point-source errors at 25 subpixel offsets. |
| How accurate are the stellar features and how much does caching moments save? | [stellar_decomposition.py](compare/stellar_decomposition.py) with `--particles 20000 --repeats 3 --auto`. Compare posterior differences, median times and traced peak memory. |
| What does it cost to visualize an existing decomposition? | [stellar_maps.py](compare/stellar_maps.py) with `--particles 100000 --repeats 3`. Measure mass closure, hard and soft maps, velocity moments, an orbital plane and a full canvas draw. The timings and traced peaks exclude the input measurement, fit and file output. |
| What does a fixed-field inversion cost? | [schwarzschild.py](compare/schwarzschild.py) separates integration, chunk writing, occupation, prediction and fitting. See [settings and results](../docs/schwarzschild_performance.md). |
| How much memory and time do tensor moments use? | Run [tensor_virial.py](compare/tensor_virial.py) with `--particles 200000 --repeats 5` for outer products and blocked sums. Use `--particles 10000 --targets 256 --repeats 3` to check the tree and force reuse. |
| How do radial boundaries, shared spin and selective gas reads change? | [grid_measurements.py](compare/grid_measurements.py) with `--source . --particles 200000 --repeats 7`. Use the same interpreter for each checkout. Compare calls and residuals alongside median time and traced peak memory. |
| Do two checkouts give the same percentiles, velocity moments and ellipsoidal shells? | [particle_kernels.py](compare/particle_kernels.py) |
| Do projected maps, light cones and velocity cubes agree? | [projections.py](compare/projections.py) |
| Do particle deposits, clumps, catalogue statistics and block reductions agree? | [deposition_and_groups.py](compare/deposition_and_groups.py) |
| How do the five optional volume kernels affect AGORA views? | [volume.py](compare/volume.py) |
| How much time do Cartesian and multiband operations take? | [volume_posts.py](compare/volume_posts.py) |
| How fast is masked grid conversion for contiguous and reversed arrays? | [viz_arrays.py](compare/viz_arrays.py) |
| How many rays, bytes and milliseconds does one shared AGORA observation use? | [viz_observations.py](compare/viz_observations.py) |
| Does sharing SPH neighbourhoods preserve all maps and reduce repeated work? | [sph_fields.py](compare/sph_fields.py) |
| How much do parallel projections and cached lengths save, and how accurate are zooms? | [sph_render.py](compare/sph_render.py) |
| How do full scans, event indexing and fused totals compare for centre sampling? | [sph_centre.py](compare/sph_centre.py) |
| When does WebGPU improve end-to-end preview time and how do pixels differ? | [viz_preview.py](compare/viz_preview.py) with the gpu extra and a working adapter |
| How well do point interpolators reproduce a known field? | [viz_reconstruction.py](compare/viz_reconstruction.py) checks constants, linear data, periodicity and sampled mass on tiny test meshes. |
| How much memory does periodic DTFE construction require, and how fast are Sibson queries? | [viz_mesh_scaling.py](compare/viz_mesh_scaling.py) |
| How do journal modes and transaction sizes affect SQLite? | The [standalone CI script](../scripts/benchmark_sqlite.py) runs with the standard library alone. |

## Compare two-dimensional centre sampling

[Rebuild the native extension](../cpp/README.md) and fix `OMP_NUM_THREADS`. Run each variant in its own
process to compare peak memory. `scan` forces the full pair scan, `index` allows ordered selection and
`auto` also allows fused additive reductions.

```sh
uv run --no-sync python benchmarks/compare/sph_centre.py --case sparse --variant scan --save .cache/sph/scan.npz
uv run --no-sync python benchmarks/compare/sph_centre.py --case sparse --variant index --compare .cache/sph/scan.npz
uv run --no-sync python benchmarks/compare/sph_centre.py --case sparse --variant auto --compare .cache/sph/scan.npz
```

Choose `small`, `sparse`, `dense` or `wide`. To use a complete gas family, replace `--case sparse` in all
three commands with `--snapshot output/snapdir_099/snap_099 --cache .cache/sph --resolution 1000 --repeats 1`.
Use the same cache and distinguish preparation from a hit. The default batch measures count, surface
density and the mass-weighted sum of temperature. Add `--mixed` to all three commands for surface density
and mass-weighted means of temperature and magnetic field magnitude.

Read setup and fresh-view wall seconds alongside index construction, pair, reduction and fused call timings.
The component timings omit some filtering, copying and conversion. Check dispatch in the report.
Small or unsupported workloads can leave `indexed` false or `fused_slabs` zero. Compare field order, names,
units, extents and raw pixels including NaNs. The default is three repeats. `peak_mib` includes imports,
input data and verification.

## Check SPH projections and zooms

The first command generates particles with a fixed seed. The second uses a local snapshot with the same fields and frame as the [four-map example](../examples/README.md). Start with an empty cache directory. Repeat with the same directory and a different output filename to check `cache_hit` for each family.

```sh
uv run --no-sync python benchmarks/compare/sph_render.py --workers 4 --repeats 3
uv run --no-sync python benchmarks/compare/sph_render.py --snapshot output/snapdir_099/snap_099 --cache .cache/sph --resolution 1000 --workers 4 --repeats 3 --output .cache/sph/measurements.json
```

The report separates wall seconds for loading, binning, preparing lengths and forming maps. After warming the gas fields, each measurement starts a fresh view. Compare the call counts and median seconds for independent fields, serial batches and parallel batches. Pixel values and units must match. Add `--box-reference maps.npz` to check a previous four-map bundle at the same snapshot and resolution. Keep neighbour counts, thread settings, particle order and software versions fixed.

Add `--zoom` to compare full and approximate zooms. Passing `--zoom-reference old.npz` also checks the previous approximate images for equality. The report counts finite-mask and zero changes separately. Maximum absolute error and relative L1 use common finite samples. The 99th percentile of relative error also excludes zero reference values.

## Profile a periodic mesh

Each repeat starts an isolated interpreter with two OpenMP threads by default
and one BLAS thread. Use the same options with `--source ../baseline` to run
against another checkout built for the same interpreter. The script checks
the package and native module paths and records both in its JSON output.

```sh
uv run --no-sync python benchmarks/compare/viz_mesh_scaling.py --case dtfe --sites 10000 --queries 4096 --repeats 3
uv run --no-sync python benchmarks/compare/viz_mesh_scaling.py --case sibson --sites 2000 --queries 128
uv run --no-sync python benchmarks/compare/viz_mesh_scaling.py --case collinear --queries 1
```

`build_ms` measures interpolator construction from a prepared Voronoi volume.
`sample_ms` measures the first query batch. Peak RSS in MiB includes imports and
native memory. Compare `build_peak_mib` with the earlier `before_build_peak_mib`
high-water mark. Random unit-box cases check translated samples. DTFE also checks
box volume and the integrated vertex density against total mass. The collinear
case checks the weight sum for the first 1–16 queries of a fixed 201-site line
in a 0.01 × 1 × 2 kpc box. Older kernels can take seconds per query.

## Check a split AREPO gas snapshot

[Compare native reads with the bounded stream](compare/snapshot_io.py) for a public cosmological box or a set of TNG zoom outputs. The check walks all material rows and compares a sparse sample of every material type, including ordered IDs and available gas fields. It reports ID digests, wall time and peak traced allocations in bytes. RSS and the filesystem cache are outside that measure. Use the default family mapping, standard column names and ID-only tracers. Keep the inputs fixed across runs.

```sh
uv run --no-sync python benchmarks/compare/snapshot_io.py --all-ids testdata/arepo/cosmobox_015.hdf5
uv run --no-sync python benchmarks/compare/snapshot_io.py --physical-first --rows 64 --chunk-size 131072 /path/to/snapdir_099
uv run --no-sync python benchmarks/compare/snapshot_io.py --repeat-opens 5 testdata/arepo/cosmobox_015.hdf5
```

Use `--all-ids` to check the complete native ID column against the per-type stream digests. This extra check needs memory for that column. Omit the flag for a bounded comparison.

Use `--repeat-opens` separately to diagnose retention. After a warm-up it reads up to eight material IDs from each file and fork, alternates snapshot order, checks that roots, copies and HDF5 handles are released, and reports traced bytes left after collection. Compare trends across versions on the same inputs. The [h5py registry fix](../docs/adr/0080-snapshot-boundary.md) matters even for small partial reads.

[Snapshot mesh checks](compare/viz_snapshot_mesh.py) validate the schema and use the ordinary pynbody reader's CGS attributes for coordinates, masses, velocities and internal energy. This maintains the reference mesh convention. Inspect the input first.

```sh
uv run --no-sync python benchmarks/compare/viz_snapshot_mesh.py --snapshot /path/to/snapdir_198 --inspect
uv run --no-sync python benchmarks/compare/viz_snapshot_mesh.py --snapshot /path/to/snapdir_198 --sites 24576 --queries 2048 --resolution 18 --block-shape 7 8 5 --batch-size 1024 --method both
```

The default sample contains 512 gas sites. A seeded subset changes the tessellation. The mass target is the selected gas mass. For all sites, use the gas count reported by inspection. Periodic DTFE accepts `--workers 4` if there is memory for four simultaneous blocks. The script compares joint and separate samples, periodic shifts, an in-memory grid, a temporary HDF5 grid and a partial read. Keep the resolution modest because this comparison retains the in-memory result.

## Compare two checkouts

Use the same interpreter and snapshot for both runs. Install the development
workspace and prepare `testdata/gadget1.snap` with `make test-data` or provide
`--snapshot PATH`. Run the same script twice from the repository root.
Replace `../baseline` with a checkout of the revision to compare.

```sh
python benchmarks/compare/particle_kernels.py --source ../baseline --save before.npz
python benchmarks/compare/particle_kernels.py --source . --compare before.npz
```

Each former `scripts/benchmark_<topic>.py` measurement now runs as
`benchmarks/compare/<topic>.py`. The [shared runner](compare/_comparison.py)
limits OpenMP and BLAS to one thread, prints the imported source and kernel availability,
then compares results and units before reporting median times. PPV values must agree
exactly. Other floating-point values use `rtol=atol=1e-12`. Traced peaks exclude
untracked native allocations. Keep generated NPZ files out of commits.

## Compare volume and multiband post-processing

```sh
uv run --no-sync python benchmarks/compare/volume_posts.py --threads 4 --repeats 7
```

The script times public calls on a synthetic 128 × 96 × 80 grid with missing
cells and 1024 × 768 strided image planes. It verifies native dispatch, alternates
the two paths and compares all values, including the missing-data pattern.
Times exclude input construction, ray traversal, rendering and disk access.

## Compare volume kernels in one checkout

[Rebuild the extension](../cpp/README.md#rebuild-and-verify) and prepare
`testdata/arepo/agora_100.hdf5` with `make test-data`. Run from the repository root.

```sh
uv run --no-sync python benchmarks/compare/volume.py --threads 4 --repeats 4
```

The baseline disables only `volume_midpoints`, `gradient_sample`, `gradient_moments`,
`stellar_light` and `volume_coefficients`. Both paths retain native traversal and
gas compositing. The runner requests four OpenMP threads by default and one BLAS
thread. It warms each path once, alternates the order of each timed pair and reports
the median per path, the ratio of medians and the largest absolute difference.
Each row lists the new kernels that returned results during warmup.

- The [Cartesian velocity view](../examples/render_volume.py) uses a 96 × 64 × 48 CIC grid.
- The 96 × 60 [inclined camera](../examples/evolve_volume.py) measures density-weighted
  line-of-sight velocity and renders gas and stars with grey extinction. Both fields
  use 12 neighbours for their gradients.
- The same camera renders [stellar populations through RGB dust](../examples/render_stellar_dust.py)
  with conservative gas density and a dust-to-metals ratio of 0.3. The AGORA stellar
  table warning is expected. This comparison checks numerical agreement only.

Timings include complete projections or renders. Loading, deposition, cell geometry,
gradient fitting and validation are excluded. Each run must reproduce the baseline
velocity map in km/s or the linear RGB, transmittance and coverage arrays with
`rtol=atol=1e-12`.

## Reproducible numerical checks

Use a built checkout, the same input revision and a fixed thread count. Run from the root.
[Tree and scatter](compare/tree_scatter.py) uses the local Gadget fixture and seed 23.
Compare updated and fresh trees bitwise, then check direct accelerations and potentials
on 20 targets against explicit sums (maximum absolute error divided by peak magnitude below
1e-13). The 200 slab cases enumerate overlaps independently. Preserve the rounded
distance-to-smoothing ratio at table boundaries, even when a squared expression looks equivalent.

Run [native arrays](compare/native_arrays.py) with an output JSON path on each checkout.
Pass `--check old.json` on the second run. Compare shape, unit, dtype and payload before
timings. Run [peak memory](compare/windows_peak.py) with `f4` and `f8` in separate Windows
processes. A flat peak for a million resident particles only bounds the high-water mark.
The durable ownership rules are in [ADR-038](../docs/adr/0038-native-array-ownership.md).

For [equilibrium gas](../docs/thermochemistry.md), pass an unshielded reference table
first to [validate.py](compare/thermochemistry/validate.py). Cross-check the aperture
with [observations.py](compare/thermochemistry/observations.py) using the same table,
snapshot and first catalogue shard. Record the table revision, shielding and aperture.
These optional checks require local inputs. Both scripts accept `--help`.
