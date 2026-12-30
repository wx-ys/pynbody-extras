# Gravity accuracy and cost

[简体中文](gravity.zh-CN.md) · [Benchmarks](README.md) · [Gravity guide](../pynbodyext/gravity/README.md)

## Reproduce a comparison

Run at the repository root after building the native extension. Create
the output directory first and choose unused file names. All samples
are synthetic. No snapshot, network or database is needed.

```sh
uv run --no-sync python benchmarks/compare/gravity_solvers.py --sizes 10000 --queries 256 --threads 4 --methods direct tree fmm p3m treepm fmmpm --theta 0.35 0.5 0.7 --orders 3 5 --mesh 48 80 --assignment pcs --repeats 5 --output .cache/gravity-front.jsonl
uv run --no-sync python benchmarks/compare/gravity_frontier.py .cache/gravity-front.jsonl --phase warm --budget 0.001 --output .cache/gravity-front.csv --plot .cache/gravity-front.pdf
```

The [driver](compare/gravity_solvers.py) launches one interpreter per
configuration. Its clock excludes interpreter startup and reference
work. A separate worker evaluates the reference at the same probes
and a fixed sample of source rows. Use `--help` for the full sweep.
The [report](compare/gravity_frontier.py) writes one row per measured
configuration. A row with `front=True` has no faster competitor of at
least the same accuracy in its group. Exact ties keep one representative.
`within_budget` tests the selected statistic against an error ceiling.
The PDF draws one page per group.

- The default statistic is the 99th percentile of relative acceleration
  errors. Consider `--scale absolute`, `--statistic max` and
  `--quantity potential`. A run with `--tidal` also supports
  `--quantity tidal`. Error magnitudes are absolute scalar differences,
  Euclidean vector norms or Frobenius matrix norms. JSON retains median,
  p95, p99 and maximum errors and the global ratio of L2 norms.
- The driver sets $G=M=L=1$. Reference magnitudes up to
  $10^{-12}\max(1,\max_i |y_i|)$ contribute to `near_zero_absolute`
  and the full absolute sample. They leave the relative sample. A
  whole zero-force lattice has no meaningful relative error.
- Keep isolated and periodic problems, kernels, pure mesh density, samples,
  hardware and worker counts separate. Pure PM measures a smoothed density.
  Its error relative to Ewald includes the change of force model.
  For strong cancellation in small samples choose
  `--reference-summation compensated`. Relative tolerance on one local
  interaction cannot certify a tail percentile.
- Choose `--phase cold` for ordering, copying, preparing and one query,
  `warm` for the median repeated query or `self` for one full evaluation
  on an already prepared field. The driver checks exact repeatability
  of fixed probes. Full evaluation records a mass-weighted net force
  and its magnitude divided by the sum of individual force magnitudes.
  This ratio can be misleading on a symmetric lattice.
- Peak MiB includes interpreter, input, native memory, FFT workspace
  and live output in that worker. The JSON also reports peaks by phase.
  These are high-water marks. The independent reference worker is excluded.
  The default full limits are 100,000 sources, 10,000 for direct and
  2,000 for reciprocal sums without a mesh. A missing time is unmeasured.
- The worker pins unrelated BLAS pools to one thread. Set the native
  ceiling with `--threads` and override FFT workers with `--fft-workers`.
  Use the same CPU, instruction set, libraries and load for repeat studies.
  For cross-revision monitoring use the [ASV suite](bench_gravity_solvers.py).
  It skips the prepared-field timings on revisions predating the interface.

## Reproduce the scaling study

The [command arguments](compare/gravity_sweeps.json) specify the synthetic
samples and settings for each run. Start with 1,000 particles. The full
million-particle run (`t-large`) can take tens of minutes and requires
more memory than a single field. Run in a fresh output directory.

```python
import json
import subprocess
import sys
from pathlib import Path

directory = Path("benchmarks/compare")
sweeps = json.loads((directory / "gravity_sweeps.json").read_text(encoding="utf-8"))
out = Path(".cache/my-gravity")
out.mkdir(parents=True, exist_ok=True)

def run(name):
    path = out / f"{name}.jsonl"
    subprocess.run([sys.executable, str(directory / "gravity_solvers.py"),
                    *sweeps[name].split(), "--output", str(path)], check=True)
    return str(path)

run("t-small")
```

For the matched error–cost curves, continue in the same script. The five
inputs have identical probes and masses. The default split length scales
with the cell width. `t-span` holds that length at $1.25/48$ of the box
when sampling the finer grid. The two FMM policies share the same `rtol`.
A threshold of 0.001 selects runs with observed p99 error at most 0.1%
on the chosen sample. This does not bound other samples or observables.

```python
inputs = [run(name) for name in ("t-front", "t-interlace", "t-span", "t-local", "t-bounded")]
for phase in ("cold", "warm", "self"):
    subprocess.run([sys.executable, str(directory / "gravity_frontier.py"), *inputs,
                    "--phase", phase, "--budget", "0.001",
                    "--output", str(out / f"gravity-{phase}.csv"),
                    "--plot", str(out / f"gravity-{phase}.pdf")], check=True)
```

## Measured costs at a fixed accuracy

Unless indicated, the scaling data use solver revision `c34b7cff`,
before batching mesh gathers. The independent sample study is recorded
in `7ea2738e`. The following synthetic runs used a Core i7-1360P on Windows, MSVC 14.44,
Python 3.11.15, NumPy 2.3.5 and SciPy 1.16.3. The CPU was shared.
Timing noise can reorder nearby points. Check the raw repetitions
before choosing a configuration on another workload.

Use the five runs above with 10,000 uniform positions, unequal masses,
a spline radius of 0.002, four threads and 256 probes. For the full pass,
check 256 sampled outputs against matched source rows. The isolated
reference uses direct summation and the periodic reference uses Ewald
with `tolerance=1e-13`. Zero here means agreement with the same algorithm.
Each row counts points on the full Pareto front, then reports the fastest
setting meeting the **p99 relative acceleration error ≤ 0.001** criterion.

| Boundary | Work | Front / tested | Setting | ms | p99 |
|---|---|---:|---|---:|---:|
| Isolated | First, incl. setup | 2 / 15 | direct | 11.09 | 0 |
| Isolated | Repeated batch | 6 / 15 | tree (p=5, θ=0.5) | 2.62 | 3.26e-4 |
| Isolated | All particles | 6 / 15 | tree (p=5, θ=0.5) | 82.81 | 3.41e-4 |
| Periodic | First, incl. setup | 5 / 37 | p3m 48³ | 35.00 | 8.63e-4 |
| Periodic | Repeated batch | 2 / 37 | p3m 80³ interlaced | 3.35 | 3.91e-5 |
| Periodic | All particles | 3 / 37 | p3m 80³ | 31.07 | 9.86e-4 |

- With order 5, tightening the isolated tree opening from 0.5 to 0.35
  reduced the probe p99 from 3.26e-4 to 4.20e-5. The 2.62 and 2.67 ms
  medians are too close for a reliable timing preference.
- At $80^3$ the single PCS grid with the default split gave 1.23e-3
  on probes and 9.86e-4 on sampled particles. Interlacing reduced
  the probe error to 3.91e-5. Holding the split at $1.25/48$ with
  a single grid also passed at 1.04e-4, with a larger neighbour search.
  Test both populations and hold the physical split fixed when studying
  mesh convergence.
- With isolated FMM at order 5, opening 0.7 and `rtol=3e-4`, the local
  test visited 15.34 million direct pairs in the full pass. The bounded
  test visited 81.28 million. The sampled force p99 fell from 3.28e-5
  to 1.40e-7 and the full time rose from 350 to 1,005 ms. Only the
  bounded test controls the sum of truncation errors. Neither test
  controls roundoff or tidal errors.

### Repeat the error test on new sources

With only 256 probes, a few points can change the p99 decision. Keep
nine settings fixed and repeat the experiment with 16 new seeds
(58925–58940). Each seed changes positions, masses, targets and the
sample of particle outputs. The full result uses the unblocked self walk.
The reference can evaluate just those rows. No new timings enter the
front. Run the `validation` study below.

Counts give the number of samples with p99 ≤ 0.001, out of 16. The paired
numbers are the median and maximum **of the 16 p99 values**. The first
four rows are isolated. The rest are periodic.

| Setting | Probes passed | Probes, median / worst | Self passed | Self, median / worst |
|---|---:|---:|---:|---:|
| tree θ=0.35 | 16 | 3.77e-5 / 6.13e-5 | 16 | 3.49e-5 / 5.27e-5 |
| tree θ=0.5 | 16 | 3.40e-4 / 4.30e-4 | 16 | 3.10e-4 / 4.23e-4 |
| fmm θ=0.35 | 16 | 9.47e-5 / 1.75e-4 | 16 | 7.63e-5 / 1.08e-4 |
| fmm θ=0.5 | 16 | 7.41e-4 / 9.27e-4 | 15 | 6.00e-4 / 1.01e-3 |
| p3m 48³ | 13 | 8.31e-4 / 1.31e-3 | 12 | 8.00e-4 / 1.14e-3 |
| p3m 48³ interlaced | 16 | 3.71e-5 / 4.87e-5 | 16 | 3.72e-5 / 4.28e-5 |
| p3m 80³ | 14 | 7.91e-4 / 1.32e-3 | 14 | 8.11e-4 / 1.46e-3 |
| p3m 80³ interlaced | 16 | 3.79e-5 / 5.37e-5 | 16 | 3.72e-5 / 5.10e-5 |
| p3m 80³ fixed split | 16 | 8.22e-5 / 1.06e-4 | 16 | 8.43e-5 / 1.07e-4 |

The single grids that minimized setup plus a query or the full-pass
time on the first sample did not consistently meet the threshold.
Interlacing, or retaining the longer physical split on the finer grid,
left more margin here. These counts describe one distribution and no
per-particle bound follows from them.

## Scaling with uniform sources

Use `t-small`, `t-front`, `t-scale` and `t-large`. Each configuration
evaluates both potential and acceleration. The four-worker rows use
order 5, opening 0.5 and eight particles per leaf when applicable.
Keep the same spline radius of 0.002 in a unit cube. The probe count
is 128 except at 10,000 sources, where it is 256. The same number of
random source rows checks the full output. The mesh size changes with N.
These are measured settings with different errors. Use the accuracy
criterion above when choosing between methods.

Setup includes copying and preparing the source. Warm times are medians
of three to five calls with a fixed field. The all-particle time excludes
setup. The last columns give the p99 relative errors in probe acceleration
and potential, then sampled all-particle acceleration. A dash means
the driver skipped the full pass. Peak memory then covers queries only.

### Isolated particle forces

| N | Method | Setup ms | Warm ms | All s | Peak MiB | Probe a / Φ | All a |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10³ | direct | 2.35 | 1.08 | 0.00578 | 89 | 0 / 0 | 0 |
| 10³ | tree | 3.52 | 0.925 | 0.00374 | 89 | 3.43e-4 / 8.23e-6 | 2.79e-4 |
| 10³ | fmm | 2.71 | 1.81 | 0.00484 | 89 | 5.99e-4 / 9.30e-6 | 1.20e-3 |
| 10⁴ | direct | 2.20 | 7.88 | 0.181 | 90 | 0 / 0 | 0 |
| 10⁴ | tree | 11.3 | 2.62 | 0.0828 | 94 | 3.26e-4 / 4.11e-6 | 3.41e-4 |
| 10⁴ | fmm | 23.1 | 9.89 | 0.140 | 94 | 6.62e-4 / 1.08e-5 | 4.48e-4 |
| 10⁵ | direct | 3.62 | 28.8 | — | 96 | 0 / 0 | — |
| 10⁵ | tree | 184 | 5.51 | 2.92 | 131 | 1.92e-4 / 2.77e-6 | 1.58e-4 |
| 10⁵ | fmm | 150 | 30.8 | 1.89 | 133 | 5.00e-4 / 9.73e-6 | 2.59e-4 |
| 10⁶ | direct | 29.3 | 431 | — | 160 | 0 / 0 | — |
| 10⁶ | tree | 1,983 | 12.1 | 54.3 | 478 | 1.37e-4 / 2.57e-6 | 7.66e-5 |
| 10⁶ | fmm | 1,544 | 397 | 25.2 | 483 | 5.86e-4 / 7.03e-6 | 1.73e-4 |

At one million sources, the FMM full pass performed 79.3 million
directed cell translations and 754 million direct pair interactions.
The residual force fraction was 2.45e-17 for the symmetric FMM walk
and 1.62e-7 for the one-sided tree walk. The 128 separate probes did
not share the source hierarchy as receivers. Their FMM walk used
8.71 million direct interactions for a single batch.

### Periodic particle forces

The single PCS grid has 64, 48, 96 and 160 cells per axis in order
of increasing N. The default split length is 1.25 grid spacings.
The Ewald runs use the default tolerance of 1e-12 against 1e-13 for
the reference. The residual here checks truncation at a fixed split.

| N | Method | Setup ms | Warm ms | All s | Peak MiB | Probe a / Φ | All a |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10³ | ewald | 13.8 | 13.8 | 0.112 | 90 | 1.94e-15 / 2.24e-14 | 3.38e-15 |
| 10³ | p3m | 55.5 | 1.59 | 0.00690 | 102 | 5.77e-4 / 2.17e-3 | 8.00e-4 |
| 10³ | treepm | 63.5 | 1.33 | 0.00590 | 103 | 5.77e-4 / 2.17e-3 | 8.00e-4 |
| 10³ | fmmpm | 39.9 | 1.77 | 0.00534 | 103 | 5.77e-4 / 2.17e-3 | 8.00e-4 |
| 10⁴ | p3m | 29.3 | 4.58 | 0.153 | 96 | 8.63e-4 / 8.95e-4 | 9.23e-4 |
| 10⁴ | treepm | 37.7 | 9.75 | 0.320 | 100 | 8.63e-4 / 8.95e-4 | 9.23e-4 |
| 10⁴ | fmmpm | 66.9 | 17.5 | 0.394 | 100 | 8.63e-4 / 8.95e-4 | 9.23e-4 |
| 10⁵ | ewald | 276 | 1,759 | — | 100 | 1.23e-15 / 7.38e-15 | — |
| 10⁵ | p3m | 268 | 5.63 | 3.21 | 140 | 8.39e-4 / 6.04e-4 | 6.74e-4 |
| 10⁵ | treepm | 327 | 7.45 | 4.84 | 169 | 8.39e-4 / 6.04e-4 | 6.74e-4 |
| 10⁵ | fmmpm | 399 | 25.0 | 5.66 | 169 | 8.39e-4 / 6.04e-4 | 6.74e-4 |
| 10⁶ | ewald | 2,773 | 18,947 | — | 198 | 7.96e-16 / 9.25e-15 | — |
| 10⁶ | p3m | 1,296 | 7.80 | 58.7 | 438 | 6.18e-4 / 1.52e-3 | 8.90e-4 |
| 10⁶ | treepm | 2,495 | 31.5 | 103 | 644 | 6.18e-4 / 1.52e-3 | 8.90e-4 |
| 10⁶ | fmmpm | 2,555 | 126 | 111 | 645 | 6.18e-4 / 1.52e-3 | 8.90e-4 |

At 100,000 sources the two screened walks accepted zero far cells.
At one million they accepted 1,105 point–cell and 130 cell–cell
interactions respectively. Each still needed about 2.38 billion direct
pairs, including the regular self terms. Inspect the traversal counters
before choosing a tree for a short uniform search.

With the same million-source probes and split (`t-meshlarge`), interlacing
lowered the p99 acceleration error from 6.18e-4 to 2.62e-5. The p99
potential error fell from 1.52e-3 to 2.38e-4. P³M peak memory through the
query phase increased from 363 to 488 MiB. No full pass was timed here.

### Mesh density

The separate `t-pm` experiment used unsoftened sources on a fixed $128^3$
PCS mesh without window compensation. At 100,000 and one million particles
the full evaluations took 0.098 and 1.22 s, with process peaks of 200 and
322 MiB. At one million the median and p99 relative probe-force differences
from point Ewald were 0.612 and 1.87. Mesh smoothing suppresses close
pairs. Use [resolved Fourier modes](../tests/test_gravity_mesh.py) to
check the Poisson operator independently of this resolution effect.

A second experiment holds the mesh model fixed and changes the temporary
storage for sampling. Repeat this with and without `--tidal`, using
a fresh output name for each run.

```shell
uv run --no-sync python benchmarks/compare/gravity_solvers.py --sizes 1000000 --methods pm --mesh 64 --kernel No --assignment pcs --interlace --tidal --threads 4 --queries 64 --repeats 5 --full-limit 1000000 --output .cache/pm-tidal.jsonl
```

| Outputs | Through full evaluation, MiB | Including net force, MiB | Full evaluation, s |
|---|---:|---:|---:|
| Potential and force | 343 → 221 | 343 → 237 | 1.41 → 1.09 |
| Also tidal tensor | 443 → 317 | 443 → 328 | 3.82 → 3.03 |

The left values use `1eaf9fe3`. The right values use bounded grid batches
with the same complete receiver set. The same policy keeps the
receivers together in FMM-PM.
Probe and sampled self error statistics agreed exactly. Changing the row stride
from 32 to 24 bytes changed the net force fraction from 1.60 to 3.96
times $10^{-17}$ in the final dot product. Repacking **identical**
accelerations reproduced both residuals. The sampled self p99
relative force difference from point Ewald was 2.29 for these coarse mesh forces.
This comparison measures storage at fixed resolution.

### Sparse receivers and source storage

`t-ilarge` repeats the 128 probes at one million sources. Change the
external FMM leaf capacity without changing the source tree. The
Barnes–Hut walk visits one target at a time.

| Method | θ | Target capacity | Direct pairs | M2L | Warm ms | p99 a |
|---|---:|---:|---:|---:|---:|---:|
| tree | 0.35 | — | — | — | 23.3 | 1.30e-5 |
| tree | 0.5 | — | — | — | 10.5 | 1.37e-4 |
| fmm | 0.35 | 1 | 255,521 | 174,314 | 31.2 | 2.88e-5 |
| fmm | 0.35 | 8 | 20,664,489 | 249,830 | 893 | 8.75e-5 |
| fmm | 0.5 | 1 | 89,875 | 75,350 | 15.2 | 2.22e-4 |
| fmm | 0.5 | 8 | 8,708,176 | 123,799 | 414 | 5.86e-4 |

A single receiver per leaf reduces both the extent and work of near
pairs in this sparse case. Grouped parents can still share local
expansions. The full self walk continues to use the source leaves.
The trend in accuracy depends on the sample. In `t-receivers` with
65,536 sources, 128 probes and opening 0.5, reducing the isolated receiver
capacity from 8 to 1 raised the uniform-sample p99 from 5.98e-4 to
1.49e-3. In the clustered case it reduced p99 from 2.16e-2 to 1.53e-3.
Keep the same receivers and recheck both time and error.

In a single-worker storage comparison (`t-layout`, 16,384 sources with
mixed spline lengths), the direct / tree / FMM warm times for 128 probes were
16.7 / 6.48 / 15.1 ms in input order and 19.4 / 3.66 / 21.9 ms after Morton
ordering. Sorting cost another 3.9–4.5 ms. Contiguous columns gave
20.5 / 5.95 / 12.2 ms. Columns change the input layout. The octree
still owns its node data. This small, variable sample gives little basis
for a universal permutation.

For a fixed point at the centre of a million-source cube with mixed
spline lengths (`t-tiny-i`, `t-tiny`), the medians of 15 repeated calls
were 122 µs for the isolated tree and 113 µs for periodic P³M. The two
numbers describe different physical problems. One position cannot
characterize accuracy or a distribution of query costs.

## Concentrated and cancelling fields

### A guarded patch

In `t-cluster`, 75% of the 32,768 particles form a Gaussian clump
with dispersion 0.028 per axis. The rest fill the periodic box uniformly.
About half of the 256 probe locations start near particles in the clump.
Use four workers, order 5, opening 0.45 and a $64^3$ PCS mesh.
The optional $96^3$ patch spans a cube of side 0.24 plus padding.
The error columns are p99 relative acceleration differences from Ewald.

| Method | Setup ms | Warm ms | All s | Peak MiB | Probe / self | Net fraction |
|---|---:|---:|---:|---:|---:|---:|
| p3m | 56.0 | 51.7 | 9.73 | 106 | 1.26e-4 / 1.13e-4 | 7.13e-17 |
| p3m + patch | 207 | 34.6 | 6.55 | 149 | 1.14e-4 / 1.11e-4 | 9.82e-17 |
| treepm | 118 | 28.8 | 4.44 | 116 | 1.50e-4 / 1.16e-4 | 3.27e-7 |
| fmmpm | 103 | 84.3 | 4.04 | 117 | 1.17e-4 / 1.85e-4 | 7.34e-17 |

Here TreePM accepted 13.6 million point–cell interactions and FMM-PM
accepted 8.12 million cell translations in the full walk. Compare these
with the sparse acceptance on the more uniform sample. The P³M patch
reduced full time at a cost of 43 MiB. With 4,096 particles it saved
only 38 ms per full evaluation while adding 133 ms to setup.

The mesh-free check `t-uneven` uses the same clump, a split length of 0.06
and 256 external targets. Tightening the opening from 0.55 to 0.4 reduced
the Tree-Ewald probe p99 from 3.29e-4 to 4.34e-5 and the FMM-Ewald
p99 from 5.81e-4 to 1.05e-4.

### Mixed particle lengths and masses

In `t-zoom` one half of 8,192 particles lies in a compact Gaussian
of dispersion 0.006. Scale the lognormal masses of the uniform half
by 1,000 before normalizing. Use mixed spline radii from 0.002/3 to
0.002, opening 0.4, order 5 and $64^3$ PCS where applicable. The first
two rows use isolated direct gravity. All other rows use periodic Ewald
as the reference. Relative errors refer to the 256 probes.

| Method | Median a | p95 a | p99 a | Max a | p99 Φ | p99 tidal |
|---|---:|---:|---:|---:|---:|---:|
| tree | 1.66e-5 | 3.72e-5 | 6.92e-5 | 1.85e-4 | 1.26e-6 | 8.18e-4 |
| fmm | 3.26e-5 | 1.22e-4 | 2.21e-4 | 4.36e-4 | 1.61e-6 | 1.60e-3 |
| tree_ewald | 2.06e-6 | 3.07e-5 | 6.59e-5 | 1.81e-4 | 3.26e-6 | 8.17e-4 |
| fmm_ewald | 7.23e-7 | 1.23e-4 | 2.01e-4 | 3.84e-4 | 4.15e-5 | 9.09e-4 |
| p3m | 4.92e-5 | 3.70e-4 | 6.60e-4 | 9.32e-4 | 2.59e-3 | 6.77e-4 |
| treepm | 6.30e-5 | 3.70e-4 | 6.60e-4 | 9.32e-4 | 2.59e-3 | 9.61e-4 |
| fmmpm | 6.42e-5 | 3.70e-4 | 6.60e-4 | 9.32e-4 | 2.59e-3 | 8.66e-4 |

For Plummer lengths ranging from 0.008/3 to 0.008 (`t-soft`, 1,000
sources), both mesh-free periodic walks opened every cell. The probe
acceleration p99 differed from Ewald by less than 7e-15. With a common
Plummer length of 0.008 (`t-plummer`, 10,000 sources), the three
$64^3$ hybrids gave p99 force errors of 6.94e-4 and p99 tidal errors
of 6.87e-4. A close force match alone cannot establish tidal accuracy.

### Force zeros

In `t-grid`, all 128 sampled particles on a $10^3$ unsoftened lattice
have zero acceleration by symmetry. The largest absolute residual was
2.60e-16 for Ewald. On the commensurate $40^3$ PCS grid, PM and the
three splits gave residuals below 3e-15. At $64^3$, the sampled maximum
was 2.63e-2 for PM and 1.68e-5 for each split. Subcell offsets vary
on the latter grid. An aligned test alone can hide aliasing.

## Grid directions and a static orbit

[Deserno and Holm (1998)](https://arxiv.org/abs/cond-mat/9807099)
compare Fourier differentiation and analytical differentiation of
the assignment function, including momentum drift. Here we apply the
two choices to the attractive Green function with a fixed source.

The [interpolation tests](../tests/test_gravity_derivatives.py) use one
unit point near a face of a unit cube. On a $48^3$ grid the split length
is 1.25 cells. There are 67 rays and 11 radii from 0.4 to 11.1 split
lengths, crossing the taper and cutoff. Subtract the periodic reference
on each ray. This retains the actual anisotropy of the cubic lattice in
the reference. The table uses the 99th percentile over 737 probes.
The second error measures $|a+\nabla\Phi|/|a_{\mathrm{ref}}|$ with a
centred difference of step $10^{-7}$.

| PCS mesh | Relative force error vs Ewald | Potential gradient residual |
|---|---:|---:|
| Spectral | 4.40e-4 | 1.44e-3 |
| Spectral, interlaced | 1.75e-5 | 1.36e-4 |
| Differentiate potential | 1.26e-3 | 9.68e-10 |
| Differentiate potential, interlaced | 1.29e-4 | 8.93e-10 |

For an independent time-step check, hold one P³M source of $10^{10}$
solar masses fixed inside a 16 kpc box with 48 cells per axis and a
spline radius of 80 pc. Follow the same test point for 48 Myr with the
fourth-order symmetric integrator. With potential derivatives, the
energy range divided by the magnitude of the initial energy decreased
from 6.97e-4 at 40 steps to 1.22e-5 at 160 steps and 1.97e-6 at
320 steps. The spectral force on the same single grid left about 7e-4.
Check spatial resolution separately. This is one trajectory in a synthetic
repeating model. A small energy range in its own potential gives no
guarantee of a small force error.

## Numerical studies

Run the [study driver](compare/gravity_studies.py) to reproduce the basis,
table, worker-count and independent-sample experiments. The basis comparison requires SciPy
1.15 or newer for spherical harmonics with angular derivatives. The gravity
solvers do not use this experimental routine.

```sh
uv run --no-sync python benchmarks/compare/gravity_studies.py table --output .cache/table.jsonl
uv run --no-sync python benchmarks/compare/gravity_studies.py basis --output .cache/basis.jsonl
uv run --no-sync python benchmarks/compare/gravity_studies.py threads --output .cache/threads.jsonl
uv run --no-sync python benchmarks/compare/gravity_studies.py validation --output .cache/validation.jsonl
```

### Worker scaling on a prepared field

The `threads` experiment uses 10,000 uniform sources, 256 probes, spline
radius 0.002, order 5, opening 0.5 and a $48^3$ PCS grid where applicable.
Cycle through all six permutations of the thread counts. Check both
observables against the single-thread result on every pass. Each cell
reports the median time in milliseconds for 1 / 2 / 4 workers. The final
column divides the one-worker time by the four-worker time within a row.

| Method | Repeated batch (ms) | All sources (ms) | All sources, speedup |
|---|---:|---:|---:|
| direct | 12.86 / 8.53 / 7.23 | 402 / 420 / 279 | 1.44 |
| tree | 14.34 / 6.97 / 4.11 | 403 / 241 / 128 | 3.14 |
| fmm | 35.29 / 11.31 / 9.31 | 368 / 180 / 117 | 3.15 |
| p3m | 15.83 / 10.03 / 5.81 | 550 / 319 / 203 | 2.71 |
| treepm | 35.22 / 16.57 / 11.00 | 1,058 / 633 / 345 | 3.06 |
| fmmpm | 41.95 / 21.32 / 12.45 | 1,053 / 580 / 320 | 3.29 |

The first three rows are isolated, the last three periodic. This study
measures scaling at unchanged accuracy **within each method**. For example,
two workers did not improve the direct all-particle median on this host.
The test excludes field construction and FFT setup.

### Symmetric correction tables

The [table study](compare/_gravity_tables.py) subtracts the central point
interaction from Ewald in a unit cube, keeping the regular limit at the
origin. For $n$ intervals per half-axis, solve only the ordered wedge
$0 \le x \le y \le z \le 1/2$. Reflect coordinates and permute the
force components. At $n=32$ this needs 6,545 reference positions.
An expanded octant of four float64 channels occupies 1.10 MiB.

Test tensor-product Lagrange interpolation at 4,096 random points and
1,024 points on a face. The entries are p99 absolute errors for unit mass
and $G=1$. The final column measures the normal component of the total
force on the symmetry plane. A face switches the central image. Numerical
derivatives of an interpolant are tested only inside each stencil.

| Intervals | Degree | Potential | Interpolate force | Differentiate potential | Face, differentiated |
|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 3.82e-4 | 1.03e-3 | 8.41e-2 | 1.30e-1 |
| 32 | 3 | 6.85e-7 | 6.86e-6 | 1.22e-4 | 4.73e-4 |
| 32 | 5 | 3.45e-9 | 5.98e-8 | 8.68e-7 | 6.24e-6 |
| 64 | 5 | 3.96e-11 | 7.11e-10 | 2.24e-8 | 2.34e-7 |

Higher derivatives used by cell translations would need their own error
study. The current periodic walks use analytic screened derivatives and
a reciprocal sum or mesh. They incur none of this table interpolation error.

### Expansion order

For [one isolated cell](compare/_gravity_basis.py) place 1,024 unequal
masses on a sphere and rescale its radius about the centre of mass to one.
Sample 128 directions at each ratio $q$ of radius to distance. Compare
potential through degree $p$ and force through $p-1$ in two independent
bases. At orders 2–5, check ten of the outermost targets against one
native M2L per target. The table reports the p99 relative force error
versus direct summation. The basis discrepancy is the largest p99 relative
difference across all four radii, including $q=0.7$.

| Degree | Cartesian / real harmonic coefficients | q = 0.25 | q = 0.5 | q = 0.9 | Basis discrepancy |
|---:|---:|---:|---:|---:|---:|
| 5 | 56 / 36 | 2.17e-4 | 7.87e-3 | 3.00e-1 | 1.38e-15 |
| 12 | 455 / 169 | 1.42e-8 | 6.33e-5 | 1.80e-1 | 3.04e-15 |
| 24 | 2925 / 625 | 5.06e-15 | 1.28e-8 | 5.74e-2 | 1.75e-14 |

Cartesian storage grows as $\binom{p+3}{3}$. A direct total-degree
M2L contracts $\binom{p+6}{6}$ terms. Harmonic fields need only
$(p+1)^2$ independent real coefficients. This saving grows with degree,
while close cells still converge slowly. Study timings cover array-based
moment construction and sampling. They cannot predict a native harmonic
M2L runtime. Keep the compiled orders 2–5 and open close neighbours.
The same Cartesian translations can act on nonharmonic screened kernels.
