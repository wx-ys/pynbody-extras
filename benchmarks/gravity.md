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
table and worker-count experiments. The basis comparison requires SciPy
1.15 or newer for spherical harmonics with angular derivatives. The gravity
solvers do not use this experimental routine.

```sh
uv run --no-sync python benchmarks/compare/gravity_studies.py table --output .cache/table.jsonl
uv run --no-sync python benchmarks/compare/gravity_studies.py basis --output .cache/basis.jsonl
uv run --no-sync python benchmarks/compare/gravity_studies.py threads --output .cache/threads.jsonl
```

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
