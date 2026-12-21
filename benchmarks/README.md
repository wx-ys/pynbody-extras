# Performance measurements

[简体中文](README.zh-CN.md) · [Repository map](../README.md#repository-map) · [Native kernels](../cpp/README.md)

| Question | Entry point |
| --- | --- |
| How does gravity performance change across revisions? | [ASV gravity suite](bench_gravity.py) and [configuration](../asv.conf.json) |
| Do two checkouts give the same percentiles, velocity moments and ellipsoidal shells? | [particle_kernels.py](compare/particle_kernels.py) |
| Do projected maps, light cones and velocity cubes agree? | [projections.py](compare/projections.py) |
| Do particle deposits, clumps, catalogue statistics and block reductions agree? | [deposition_and_groups.py](compare/deposition_and_groups.py) |
| How do journal modes and transaction sizes affect SQLite? | The [standalone CI script](../scripts/benchmark_sqlite.py) runs with the standard library alone. |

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
