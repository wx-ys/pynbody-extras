# Schwarzschild controls and performance

[简体中文](schwarzschild_performance.zh-CN.md) · [Model and API](schwarzschild.md) · [Example](../examples/schwarzschild.py) · [Benchmark](../benchmarks/compare/schwarzschild.py)

## What can be recovered?

```sh
uv run --no-sync python examples/schwarzschild.py --output .cache/rings --convergence
uv run --no-sync python -m pytest -q tests/test_schwarzschild_science.py
```

Choose a new output directory. The [analytic tests](../tests/test_schwarzschild_science.py) check the figure coordinates and observed velocities against a matrix exponential for a triaxial oscillator at pattern speeds −24, 0 and +24 km s⁻¹ kpc⁻¹. They require relative invariant drift below 10⁻⁶. Independently phased, counter-rotating rings check signed moments, LOSVD inversion, unequal mass-to-light ratios, PSF loss and a second view. [Solver tests](../tests/test_schwarzschild_fit.py) also cover indistinguishable columns, incompatible equalities and fraction intervals.

The example fixes a spherical Plummer expansion. A tracer of 1.3 × 10⁹ solar masses populates 14 radii, seven signed inclinations and four evenly spaced node angles. The truth uses 512 analytic circular phases per launch. The fit uses numerical trajectories on the same launch grid, with four equal shares in each of 98 bundles. This controlled experiment favours recovery. It has no measurement noise or error in the field.

A 40 × 35 inclined image constrains `F`, `Fv` and `Fv2`. A 22 × 22 face-on image tests `F`. Both apply a separable [1, 2, 1] PSF. The table gives sums of squared residuals, excluding the penalty, divided term by term by the squared scales in the example. The scales per unit total mass are 0.0003, 0.035 km/s and 5 (km/s)². These are numerical comparison scores. No statistical significance is assigned. The ridge coefficient is `s N / M²` with N launches and total mass M.

| s | Inclined | Held out | Effective launches |
| ---: | ---: | ---: | ---: |
| 0 | 10.41 | 2.64 | 205.6 |
| 1 | 10.41 | 2.60 | 205.7 |
| 16 | 10.48 | 2.47 | 206.5 |
| 256 | 21.42 | 4.38 | 216.3 |

At s = 16 the sum of absolute weight differences divided by M was 0.027. The matrix had rank 98 in the tied coordinates. Of the mass, 1.12% missed the inclined aperture and a further 0.28% left through the PSF boundary. At 384 Myr the maximum invariant drift was 1.24 × 10⁻¹². Frequency analysis returned 252 tube candidates and left 140 launches unclassified. A conserved energy alone says little about which phases have been visited.

### Change one sampling assumption at a time

All rows use fourth-order integration with a 0.25 Myr step, output every second step and s = 16. The target stays fixed. The last column is the median per-column total variation of the projected `F` distribution, including losses, against the **second** row. A different launch grid has no column pairing.

| Radii | Myr | Saved phases | Seed | Inclined | Held out | Median variation |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | 384 | 512 | 16 | 10.48 | 2.47 | 0.0535 |
| 14 | 768 | 512 | 16 | 12.17 | 3.56 | 0 |
| 14 | 768 | 512 | 17 | 13.28 | 3.66 | 0.0566 |
| 14 | 768 | all 1,537 | — | 2.99 | 1.11 | 0.0403 |
| 7 | 768 | all 1,537 | — | 1785.74 | 362.46 | — |

The longer integrations assigned every launch a candidate. At a fixed phase budget their image errors still grew. Reusing the same trajectory with all output times reduced both scores. Dropping half the radii lost spatial support even at full time resolution. Vary the clock, the phase budget, the seed, the launch grid and the weight penalty separately before interpreting a population. A different detector in this experiment probes generalization to another view of the same tracer.

## A stationary tracer in a rotating triaxial field

`uv run --no-sync python examples/schwarzschild_rotating.py --output .cache/rotating`

The [second example](../examples/schwarzschild_rotating.py) constructs targets without orbit weights or a particle catalogue. In the principal axes of a quadratic potential with frequencies (68, 105, 149) km s⁻¹ kpc⁻¹, choose $\Omega=32$ km s⁻¹ kpc⁻¹ about +z. For inertial velocity components $\boldsymbol{v}$ in these axes, define $\boldsymbol{u}=\boldsymbol{v}-\boldsymbol{\Omega}\times\boldsymbol{x}$. The stationary tracer $f \propto \exp(-E_J/s^2)$ has

$$
2E_J = |\boldsymbol{u}|^2 + (\omega_x^2-\Omega^2)x^2
       + (\omega_y^2-\Omega^2)y^2 + \omega_z^2 z^2 .
$$

All three position coefficients are positive. Each rotating velocity component is therefore Gaussian with dispersion $s=55$ km/s. Position widths are $s$ divided by the square root of each coefficient. The target integrates this density over 6³ cells and the finite line-of-sight depth. For both +y and +x cameras with +z up, the inertial LOS mean is $-\Omega h$ at horizontal coordinate $h$. The calculation integrates the conditional Gaussian over velocity channels and uses 24-point quadrature across each horizontal pixel. This checks both the sign and the finite aperture. The chosen field is external to the tracer.

A broader six-dimensional Sobol sample provides 512 starts at specified Jacobi values. A fourth-order integration over 2,048 Myr retains 2,049 nodes per orbit. Maximum relative Jacobi drift was $2.45\times10^{-6}$. Fit intrinsic mass density with an exact total, optionally including the +y light distribution at a constant mass-to-light ratio of 2.5. Reserve all +x data for validation. Each error below sums absolute differences over the corresponding cells or channels. M and L include the population outside the apertures.

| Fitted data | Cell mass / M | Held-out Fv / (L s) | Held-out LOSVD / L |
| --- | ---: | ---: | ---: |
| Density | 0.0041 | 0.0397 | 0.0964 |
| Density and three raw moments | 0.0075 | 0.0275 | 0.0974 |
| Density and LOSVD | 0.0220 | 0.0225 | 0.0786 |

Keep the default `tolerance=1e-9` for this experiment. The coupled moments
can need more iterations to pass the first-order gap check when sums are
reordered. This tolerance controls the optimizer. The independent detector
and the observational error scales stay fixed.

The histogram fit improved the unseen velocity histogram at the expense of the cell masses under these illustrative error scales. The three fits have different training data. Their raw training scores cannot rank the methods. This reproducible tracer checks a known stationary solution in a rotating frame. It provides no estimate of pattern speed and no test of a self-gravitating bar.

## When does the numerical method change?

Count rows after masking and columns after excluding invalid bundles and applying ties. The limits below bound dense allocations in the built-in paths. They are implementation choices that carry no physical meaning.

- With only soft data, `auto` uses dense NNLS for a materialized system with at most 512 free columns and 2 million entries including any penalty. Explicit `nnls` permits up to 8 million entries. Larger systems, streamed data and one strictly positive hard total use projected gradient. That iteration may need many steps for correlated columns. Check convergence by tightening `tolerance` and comparing predictions.
- Multiple hard equations use a nonnegative feasibility test. With a soft objective the SLSQP path accepts up to 2,048 free columns and at most 8 million elements in the dense form of the nontrivial equality rows. Supply a custom solver for larger constrained problems. Even an exact fit with a prescribed total can be degenerate.
- The rank test uses only the whitened soft rows and hard rows, each scaled to unit norm if nonzero. For explicit matrices with at most 2 million entries and smaller dimension at most 768, singular values above the largest value times the larger dimension times machine epsilon count toward rank. With at most 512 columns, diagnostics also retain a null basis and the 50 strongest pairs of columns whose absolute cosine is at least 0.999.
- Otherwise, `nullity_lower_bound` gives at least the positive excess of columns over rows. Unavailable diagnostics remain `None`. For explicit soft data, `uncovered` marks zero column norm, and `weak` includes norms at or below 10⁻⁶ times the maximum. Neither flag accounts for a mass total or a prior. Check detector coverage separately.

### Check the optimization separately from the fit

A very precise flux measurement can repeat a hard total. It then adds curvature without constraining the division between orbits. A small step alone can leave a weaker aperture poorly fitted. For example, if the first of two orbits must supply 0.1 of a unit total, both the uniform mixture and a single occupied orbit can be premature stopping points.

With a soft objective the projected and SLSQP paths also check the final residual, including the penalty. Let $r$ denote the augmented residual and $g$ the gradient of $\|r\|^2/2$. With one positive total $c^T w=M$ the linearized improvement $g^Tw-M\min_i(g_i/c_i)$ bounds the possible decrease of $\|r\|^2/2$. Without this simplex the check limits trial masses to twice the current sum (two solar masses if the sum vanishes). It then tests local stationarity. General hard equations use a second linear program for this check.

Inspect `fit.solver_check`. A gap no larger than $4\sqrt{\mathrm{tolerance}}\,\|r\|^2$ passes. Near an exact fit the same relative factor can instead resolve each row against its target and predicted signal, or its response to equal masses. For small explicit matrices the latter includes absolute contributions before cancellations. This numerical threshold carries no statistical interpretation. The check can attempt up to four corrections in directions that preserve the equalities, fixing weights that hit zero. Large or streamed corrections use iterative products. With multiple hard rows a correction requires at most 512 columns and two million equality entries. An unresolved stall raises a numerical error. The primary iteration count excludes correction attempts. NNLS, hard-only feasibility and custom solvers omit this additional check.

## How much does the calculation cost?

```sh
uv run --no-sync python benchmarks/compare/schwarzschild.py --backend native --orbits 1000 10000 100000 --reference --stream --repeats 3 --memory --save .cache/times.json
uv run --no-sync python benchmarks/compare/schwarzschild.py --backend native --orbits 1000 --reference --stream --stream-fit --repeats 3 --memory
uv run --no-sync python benchmarks/compare/schwarzschild.py --backend native --orbits 10000 --threads 2 --workers 2 --reference --stream --repeats 3 --memory
```

Choose an unused JSON filename. `--backend numpy` runs the portable path. The table records wall seconds on a Windows x64 Core i7-1360P, Python 3.11.15, NumPy 2.3.5 and SciPy 1.16.3. A 128-orbit warm-up precedes the median of three runs per size. One worker, four native threads, single-threaded BLAS and batches of 2,048 orbits were used. Other workloads, file caches, clock rates and the storage device can materially affect timings.

The load changed during the 100,000-orbit run. The three separate integration times were 9.50, 50.96 and 109.57 s. Corresponding library times were 18.51, 85.20 and 181.60 s. Two system samples showed 100% CPU utilization across the machine. These measurements do not isolate a scaling exponent or an algorithmic slowdown. An earlier run of the same integration and occupation path, before adding the optimizer's termination check, took 23.94–44.86 s for library construction with a median of 32.13 s. The fitted residual norm at each size agrees between runs to relative tolerance $10^{-10}$.

The synthetic spherical field has one expansion term. The sampler uses radii 0.7–3 kpc and tangential speeds 0.7–1.05 times the circular speed. Each orbit takes 512 leapfrog steps of 0.5 Myr, retaining 128 time samples. All passed the configured cuts with a median of only 3.5 estimated cycles and 99th-percentile relative energy drift near 5.3 × 10⁻⁴. This is a throughput test. Family analysis, PSF spreading, long-term phase mixing and realistic field complexity would change the cost.

| Stage in seconds | 1,000 | 10,000 | 100,000 |
| --- | ---: | ---: | ---: |
| Integration alone, separate reference | 0.097 | 0.791 | 50.959 |
| Library including integration, diagnostics and writes | 0.155 | 1.539 | 85.202 |
| Intrinsic density, 12³ cells | 0.038 | 0.326 | 8.124 |
| Projection, 12² pixels, three moments and 18 velocity bins | 0.055 | 0.513 | 18.230 |
| Predict from stored columns | 0.005 | 0.032 | 1.001 |
| Assemble three explicit moment blocks | 0.007 | 0.036 | 1.166 |
| Nonnegative fit with exact total | 0.055 | 0.186 | 8.231 |
| Stream one `F` product and its adjoint | 0.004 | 0.012 | 0.506 |

The first two rows overlap. Intrinsic and projected stages include reading phases and writing sparse products. The final row is a separate check. The optimizer uses 432 rows, a ridge coefficient of 0.0002 N at unit total, tolerance 10⁻⁶ and 64, 55 and 56 iterations respectively. Targets come from reweighting these same columns. At 100,000 orbits the scaled residual norm fell from 0.00908 at uniform weights to 0.000945. This checks the solver and persistence, with no independent test of the recovered distribution.

### Storage and working memory

| MiB | 1,000 | 10,000 | 100,000 |
| --- | ---: | ---: | ---: |
| HDF5 library | 7.05 | 70.29 | 702.79 |
| HDF5 intrinsic | 0.42 | 3.99 | 39.51 |
| HDF5 projected | 1.74 | 16.94 | 168.46 |
| Sparse projected arrays | 1.69 | 16.72 | 166.51 |
| Dense equivalent, 3,024 rows of float64 | 23.07 | 230.71 | 2307.13 |
| Library peak allocation | 81.57 | 279.86 | 307.44 |
| Intrinsic peak | 14.61 | 31.11 | 34.58 |
| Projection peak | 22.69 | 50.40 | 54.61 |
| Assembly peak | 1.53 | 14.73 | 146.13 |
| Fit peak | 7.83 | 24.66 | 221.21 |
| Streamed pair peak | 0.40 | 1.57 | 2.27 |

Each peak counts **new allocations visible to tracemalloc** in that stage of a separate run, excluding pre-existing inputs. Native workspaces, file cache and total resident memory need separate monitoring. Budget for retained inputs as well. In a second 1,000-orbit run the explicit fit took 0.227 s with 7.83 MiB peak versus 4.439 s with 0.69 MiB for the streamed solve. Both returned matching weights within the script tolerance. Two workers with two threads each built a 10,000-orbit library in 10.929 s at 344.29 MiB peak. These runs differ in system load and cannot establish a parallel speedup. Parallel batches keep more tracks in flight. Measure on the target machine before increasing concurrency.

As a separate process-level check, Windows reported a peak working set of 518.88 MiB for the Python benchmark process by the time the 100,000-orbit allocation run was in progress. This is a lower bound on its eventual peak. It includes the interpreter and earlier stages and cannot be assigned to a single operation.

Use disk-backed phases when the product of launch count and retained times is large. For repeated solves, keep sparse matrices in memory where possible. Disk streaming trades repeated reads for a lower allocation peak. The number of nonzero entries grows with visited cells, velocity resolution and PSF support. A dense covariance also scales quadratically with the number of observations. These measurements support reusing the compiled field and integrator, bounding live batches and avoiding dense orbit matrices. This implementation adds no compiled kernel.

## When the field rotates

This control changes the field, its rotation and the integration method together. Compare the three rotating cases with one another to estimate the cost of seeing and frequency analysis. Reflect 1,024 Gaussian draws with coordinate widths 1.10, 0.60 and 0.43 kpc into all eight octants. The 8,192 equal masses total $10^{10}$ solar masses. Fit a Plummer expansion with `nmax=3`, `lmax=4` and scale radius 1 kpc. Its pattern speed is +25 km/s/kpc. Launch speeds are 0.70–1.05 times $\sqrt{-q\cdot a(q)}$. This is a local speed scale in the triaxial field.

Keep the same starts at each size, 256 Myr duration, 513 saved times and a relative Jacobi drift limit of $10^{-3}$. The two sizes use separate draws. The initial half-Myr leapfrog run failed the benchmark's coverage check. The benchmark fits only if more than 98% of launches pass. Use `--library-only` to retain the diagnostics for poorly resolved launches. The library itself has no prescribed fraction of required successes.

| Method | Step in Myr | Valid / 1,000 | 99th percentile drift | Valid / 10,000 | 99th percentile drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leapfrog | 0.50 | 199 | 0.00614 | 1,827 | 0.00619 |
| Leapfrog | 0.25 | 918 | 0.00157 | 9,267 | 0.00155 |
| Fourth-order Yoshida | 0.50 | 1,000 | 0.0000713 | 10,000 | 0.0000699 |

These percentiles include rejected orbits. Fourth-order integration is the benchmark default for `--rotating` only. Check both relative and absolute drift on the field of interest. Passing the invariant cut does not demonstrate phase mixing.

| 1,000 orbits | Library, s | Projection, s | Fit, s | Library peak, MiB | Projected arrays, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rotating field | 3.171 | 0.228 | 0.211 | 105.06 | 2.36 |
| Add PSF | 2.753 | 0.355 | 0.292 | 105.06 | 8.34 |
| Also add frequency analysis | 37.050 | 0.320 | 0.272 | 144.74 | 8.34 |

These cases use the same fourth-order integrator. When seeing is enabled, the normalized outer product of [1, 2, 1] acts on each raw moment and velocity channel. The final row also measures frequencies on all 513 output times. This work dominates construction here. Leave classification disabled when only occupation weights are needed, and check longer time series before interpreting spectral lines. Even after passing the invariant cut, these tracks span a median of only 4 estimated cycles and leave 998 orbits unclassified. This measures the cost of additional analysis. It supplies no calibration of physical family fractions.

```sh
uv run --no-sync python benchmarks/compare/schwarzschild.py --backend native --orbits 1000 10000 --rotating --method leapfrog --library-only
uv run --no-sync python benchmarks/compare/schwarzschild.py --backend native --orbits 1000 10000 --rotating --method leapfrog --substeps 2 --library-only
uv run --no-sync python benchmarks/compare/schwarzschild.py --backend native --orbits 1000 10000 --rotating --method yoshida4 --library-only
uv run --no-sync python benchmarks/compare/schwarzschild.py --backend native --rotating --orbits 1000 --reference --stream --repeats 3 --memory
uv run --no-sync python benchmarks/compare/schwarzschild.py --backend native --rotating --psf --orbits 1000 --reference --stream --repeats 3 --memory
uv run --no-sync python benchmarks/compare/schwarzschild.py --backend native --rotating --psf --classify --orbits 1000 --reference --stream --repeats 3 --memory
```
