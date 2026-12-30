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
