# Validation of photometric searches and refits

[简体中文](photometric_validation.zh-CN.md) · [Guide](../docs/photometric_calibration.md) · [Design](../docs/adr/0091-photometric-calibration.md) · [Scripts](compare/)

These experiments separate the validity of a statistical procedure from
the cost and numerical accuracy of a solver. All populations here are
synthetic. Units of length are pixels unless stated otherwise. A detection
refers to light in the projected image. It cannot establish the intrinsic
3-D shape or identify a population of stars.

## What to count

Replaying the [original recovery experiment](compare/photometric_decomposition.py)
on `dcd09fde` fixed the disk centre, axis ratio and position angle. In 128
pure disks, BIC favoured the extra bulge in 0, did not favour it in 119 and left
9 comparisons incomplete. Assigning all unresolved outcomes to either side
gives an empirical false-positive fraction of **0–7.03%** before sampling
uncertainty. All 128 injections at B/T = 0.25 favoured the model with a
bulge. Both outcomes depend on this search and its noise levels.

In the tables `+/−/?` counts detections, nondetections and inconclusive
comparisons. The second count for injections gives misses. Intervals are
pointwise 95% Clopper–Pearson limits on the full denominator with unknowns
assigned to both extremes. They condition on the trained threshold.
`cut` gives the minimum required improvement in the objective, with a
strict inequality. A range spans missing training scores. Quantile
uncertainty from the finite training set is separate. No row pools repeated
views of different populations. Reusing noise across scenarios pairs their
results, so do not sum rows as independent observations.

## An analytic check

[Two-site experiment](compare/photometric_statistics.py). Fit a disjoint
host and search two possible nonnegative point amplitudes in unit
Gaussian noise. Under the null the maximum improvement is
`max(0, Z₁, Z₂)²` for independent standard normals. At nominal 5%, using
the single-site cutoff for the winning site would give **9.75%** false
positives. Repeating both searches on 999 training images gave 3.661 as
the cutoff. The 95% quantile interval [3.363, 4.068] includes the population
cutoff 3.820. At the learned cutoff the analytic probabilities are 5.49%
under the null and 72.90% with a 2.5σ injection. Independent tests returned
110/2,000 (4.54–6.59%) and 1,449/2,000 (70.44–74.40%), with no failures.

For one bright point of flux 120 and σ = 2, 90% percentile intervals based
on 199 independent refits covered 115 of 128 observations (83.26–94.48%),
with no unresolved intervals. The median width was 6.646 against a Gaussian
width of 6.579. This regular location example tests the ranking and
resampling implementation. A faint component near a boundary needs its own
coverage experiment.

### Estimated nulls near a flux boundary

Repeat each paired analysis on 512 independently generated observations.
Use overlapping columns (1, 0) and (0.75, 0.25) on the first two pixels,
nonnegative amplitudes and unit Gaussian noise. Verify the observed score
against direct projection onto the cone between these columns. There is
no second source. At α = 0.10 each observation gets 39 fresh controls.
Use the same training noise first with its true host and then with its
fitted host. Count the decisions on the **outer** observations.

At zero host flux the true null gave 51/512 detections (7.51–12.89%)
and the plug-in calibration gave 27/512 (3.50–7.58%). All 24 discordant
pairs were detections only with the true null. Conditioning on a fitted
positive flux can be conservative at this boundary. With host flux 8,
both methods gave the same 54/512 detections (8.02–13.54%) with no
discordant pair. All comparisons completed. The two flux settings reuse
the same noise. Check the direction and size of this effect for each
population.

## Disk, ring and bar

[Injection recipe](compare/photometric_injections.py). Use a 23² detector
with two masked pixels, a padded order-eight source integral, Gaussian
PSF FWHM 2, sky 3 and independent Gaussian σ = 0.85. The smooth disk has
flux 1,600, scale 3.1, axis ratio 0.64, PA 22° and centre (0.18, −0.13).
Add a Ferrers bar of flux 44, semi-major axis 5.2, q = 0.32 and PA 68°,
or a ring of flux 80, radius 6 and width 0.8. To test for a disk, start
with a Sérsic bulge of flux 700 and inject a disk of flux 115.

Run all candidates on every image, with an independent training population
and two held-out arms. Here α = 0.10, local parameter intervals are 90%
and the solver is `projected`. With fixed geometry every flux is fitted
and the bar search takes the better of two angles (23°, 68°). Using 1,999
training controls and 1,024 tests **per arm** (seed 93817) gave the
following results. All scores were available.

| Added light | cut | Null +/−/? | FPR CI % | Injected +/−/? | Flux bias | Flux RMSE | Local flux coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Disk | 1.559 | 119/905/0 | 9.7–13.7 | 1024/0/0 | −1.00 | 18.26 | 915/1024 |
| Ring | 1.688 | 104/920/0 | 8.4–12.2 | 1024/0/0 | −0.06 | 10.53 | 951/1024 |
| Bar | 2.385 | 89/935/0 | 7.0–10.6 | 1024/0/0 | +0.31 | 7.52 | 937/1024 |

The 95% interval for completeness is 99.6–100% in each of these easy
injections. Flux statistics use the specified candidate on all estimable
injections, including nonwinners. For the two-angle search that candidate
is the 68° fit. With only 199 training draws (seed 1731) the ring threshold
was 1.081 (quantile interval 0.732–2.499) and the held-out false positives
were 43/256 (12.4–22.0%). Report training size even when all fits converge.

### Releasing geometry

With seed 1731, release scale lengths first, then q and PA, then the
common centre and finally separate centres. The first two bar rows search
two angles. Later rows optimize PA continuously. Keep the Sérsic index,
ring width and Ferrers exponent fixed. Free fits use two starts per
candidate (fit seed 34), at most 65 evaluations per start, scale limits
0.55–1.6 times the injected value and centre limits ±1.2. These informed
bounds favour recovery. The disk and ring rows use 99 training and 128
test images per arm, the bar rows 199 and 256. `Failed` counts unavailable
training statistics. A single failed start can still leave a usable fit.

| Added light, free parameters | Failed | cut | Null +/−/? | FPR CI % | Injected +/−/? | Completeness CI % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Disk, scales + shapes | 0 | 7.199 | 12/115/1 | 4.9–16.7 | 83/44/1 | 55.9–73.8 |
| Ring, scales + shapes | 0 | 9.904 | 12/116/0 | 4.9–15.8 | 128/0/0 | 97.2–100.0 |
| Bar, fixed | 0 | 2.541 | 28/228/0 | 7.4–15.4 | 256/0/0 | 98.6–100.0 |
| Bar, scales | 0 | 4.499 | 26/230/0 | 6.7–14.5 | 253/3/0 | 96.6–99.8 |
| Bar, scales + shapes | 1 | 7.711–8.248 | 22/227/7 | 5.5–15.9 | 212/38/6 | 77.6–89.3 |
| Bar, common centre | 1 | 7.420–7.656 | 25/229/2 | 6.4–15.0 | 219/35/2 | 80.6–90.3 |
| Bar, separate centres | 0 | 12.295 | 28/222/6 | 7.4–18.1 | 190/63/3 | 68.4–80.5 |

For separate centres, the empirical FPR is 28/250 among decisions and
10.94–13.28% across all controls. Misses account for 24.61–25.78% of all
injections. The fitted bar flux bias is +11.98 in 253 estimable fits. The
PA bias is −3.62° in 251. Local PA intervals covered 184 times, missed 67
and were unavailable 5 times. More freedom can fit noise and lower
sensitivity at the same nominal α.

### Transfer to a different host or detector

Keep the two-angle search, 199 training controls, 256 tests per arm and seed
1731. Train on the smooth model with the assumed detector, then change
the held-out population. All rows here returned decisions for every test.
The last column counts detections of the injected bar, so 256 minus that
count gives misses. `Matched` means training on the actual disturbed host
without a bar, still fitting the same smooth family. Paired entries give
false positives and hits.

| Perturbation | False positives | Hits | Matched FP / hits |
| --- | ---: | ---: | ---: |
| Broken exponential disk | 256 | 256 | 21 / 251 |
| Two winding arms | 256 | 256 | 21 / 256 |
| Omitted ring | 0 | 1 | 0 / 36 |
| Outer envelope | 223 | 256 | 26 / 256 |
| Nearby Gaussian source | 81 | 256 | 25 / 256 |
| Dust lane | 0 | 70 | — |
| All source fluxes × 0.22 | 28 | 125 | — |
| 13² footprint | 25 | 256 | — |
| PSF FWHM 2.8, fit 2 | 0 | 4 | — |
| Sky offset 0.24 + 0.025 x | 0 | 255 | — |
| Disk q = 0.32 | 23 | 256 | — |
| Noise σ × 1.7, fit nominal | 80 | 254 | — |

For the broken disk the matched cutoff rose to 675.67. The fitted 68°
flux bias was +151.86 and **none** of its 256 local intervals contained
44. Subtracting the exact convolved host discrepancy yielded 28 false
positives and 256 hits for each of the five additive perturbations.
This last control uses information unavailable for a typical observation.

As a separate check release the scales and shapes. Using 39 training draws
and 32 tests per arm, both broken disks and spirals produced 32 false
positives with smooth training. Matched training gave 4 and 1 false
positives, but only 1 and 12 hits. With the exact correction the respective
counts were 4 and 2 false positives, 21 and 20 hits. One spiral training
fit was incomplete, leaving one injection unresolved. These small samples
illustrate how little a nominal false-positive rate alone tells us about
sensitivity or unbiased recovery.

### Correlated pixels

Use **identical** held-out images across these three rows. The periodic
spectrum is proportional to
`[1 + 13(sin²(π fₓ) + sin²(π fᵧ))]⁻²` with mean 0.85². Generation of test
noise uses a separate FFT implementation. The fit uses either the known
valid-pixel marginal or a diagonal working variance. The last column
counts covered, missed and unknown local 90% intervals for the 68° flux.

| Training noise / metric | cut | Null +/−/? | FPR CI % | Injected +/−/? | Completeness CI % | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Correlated / known | 3.055 | 25/231/0 | 6.4–14.1 | 244/12/0 | 92.0–97.6 | 215/41/0 |
| Correlated / diagonal | 20.860 | 34/222/0 | 9.4–18.1 | 156/100/0 | 54.7–67.0 | 103/146/7 |
| Independent / diagonal | 2.541 | 101/155/0 | 33.4–45.7 | 234/22/0 | 87.3–94.5 | 103/146/7 |

Recalibrating the diagonal search reduced false positives but left its
parameter errors unchanged. Whitening also reduced flux RMSE from 23.14
to 13.53. The known spectrum still gave 215/256 local intervals covering
the injected flux. Check coverage separately even for a matched metric.

[Whitening check](compare/photometric_noise.py). Use a five-point periodic
covariance stencil with 0 or 63 holes. For 17² verify the log determinant
and Gram matrix against a Cholesky factor of the valid submatrix. For all
sizes through 512² choose four columns X and form B = Cᵥᵥ X directly with
the stencil. Require relative error below 10⁻¹¹ for both the solve probe
and `(WB)ᵀ WB = Bᵀ X`. Require the mean simulated χ² to lie within six
standard errors of the number of valid pixels over 32 draws. All sizes
passed. At 512² with 63 holes the two errors were 7.47 × 10⁻¹⁶ and
1.83 × 10⁻¹⁵ and the mean normalized χ² was 0.99962. Whitening four
columns took 136 ms and 25.04 MiB traced peak (48.8 ms and 17.04 MiB
without holes). The periodic edge assumption and the limit of 2,048
pixels in the smaller partition matter when transferring these results.

## Interval coverage with fitted geometry

[Outer validation](compare/photometric_intervals.py) uses fresh noise
streams for the observations and for each set of 99 conditional refits.
A disk-only search fits centre, scale, q, PA and flux with one start.
The two-start bar experiment fits both shapes and scales at fixed centres.
Check 90% percentile intervals for a **predeclared** family, before any
selection. Count failed observations on the full denominator. A missing
refit leaves coverage unknown if its possible ranks change inclusion.
Bias is the mean signed difference from the projected input among
estimable measurements. PA differences wrap with period 180°.

In the matched disk experiment, 96 observations and 9,504 refits converged.
The scale, q, PA, flux, x and y intervals covered 85, 78, 87, 87, 88 and
88 observations respectively. The q result (95% interval 72.0–88.5%)
motivated a separate experiment with a new seed.

## Independent performance and accuracy checks

[Stage benchmark](compare/photometric_performance.py). A is the original
`projected` solver from `dcd09fde`. B is the opt-in `projected_jacobian`
solver including the reusable PSF transform. Use the existing B/T = 0.25
bulge and disk scene over a fixed 32 × 32 field, shifted by (0.23, −0.17)
pixels. The g and r bands share geometry with FWHM 2.2 and 3.2 and an r
flux multiplier of 1.3. The deterministic fit assumes variance 0.04.
One noisy recovery uses seed 42 with variance `0.04 (64 / side)⁴`.
These timings are illustrative on a shared 16-logical-CPU Windows host,
Python 3.11.15, NumPy 2.3.5, pynbody 2.8.0, one BLAS thread.

Each entry is **median ms / traced peak MiB**. Warm each call, time three
repeats, then sample allocations in a separate call with `tracemalloc`.
This excludes untracked native buffers and other process memory. Stages
overlap. For example, the uncertainty step includes its full Jacobian,
and nonlinear optimization includes conditional linear fits. Do not add
the columns. The template and PSF columns each time one pass. The linear
column uses prepared designs.

| Image | Templates | PSF | Linear | Jacobian | Nonlinear | Uncertainty | Full fit | One recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64² A | 4.57 / 1.04 | 1.09 / 0.28 | 0.30 / 0.13 | 156.55 / 1.55 | 619 / 3.34 | 128 / 1.55 | 758 / 3.49 | 649 / 3.59 |
| 64² B | 4.23 / 1.04 | 0.56 / 0.16 | 0.36 / 0.13 | 76.56 / 1.49 | 567 / 3.24 | 81 / 1.49 | 598 / 3.45 | 510 / 3.52 |
| 128² A | 20.38 / 3.68 | 2.54 / 0.93 | 1.05 / 0.38 | 343.74 / 5.69 | 1471 / 12.72 | 394 / 5.69 | 1824 / 13.28 | 1832 / 13.66 |
| 128² B | 16.39 / 3.68 | 1.29 / 0.57 | 1.17 / 0.38 | 96.87 / 7.85 | 1211 / 14.89 | 92 / 7.85 | 1249 / 15.61 | 1339 / 15.88 |
| 256² A | 94.98 / 13.07 | 9.55 / 3.65 | 6.27 / 1.50 | 1318.47 / 21.08 | 7742 / 49.10 | 1464 / 21.08 | 10215 / 51.24 | 8820 / 52.76 |
| 256² B | 93.37 / 13.07 | 6.92 / 2.27 | 5.97 / 1.50 | 270.16 / 14.84 | 3425 / 42.88 | 267 / 14.84 | 3540 / 45.67 | 3522 / 46.74 |
| 512² A | 336.44 / 18.15 | 93.65 / 13.25 | 38.42 / 6.00 | 6856.95 / 50.16 | 32167 / 170.06 | 6794 / 52.03 | 37726 / 178.61 | 38111 / 184.62 |
| 512² B | 362.34 / 18.15 | 53.67 / 8.46 | 33.19 / 6.00 | 1033.72 / 43.45 | 13566 / 160.06 | 1235 / 44.03 | 13575 / 170.84 | 14765 / 175.10 |
| g+r 128² A | 16.83 / 3.90 | 6.61 / 1.34 | 3.43 / 0.38 | 449.91 / 8.29 | 2411 / 21.94 | 425 / 8.29 | 2866 / 23.03 | 2798 / 23.67 |
| g+r 128² B | 15.37 / 3.90 | 3.57 / 0.90 | 2.05 / 0.38 | 119.54 / 9.79 | 1451 / 23.84 | 159 / 9.79 | 1640 / 25.30 | 1445 / 25.84 |

Require identical ranks and pointwise agreement of responses, coefficients,
model images, parameters, scores, noisy recovery and column norms with
`rtol=0.0002`, `atol=0.000002`, allowing `rtol=0.002` for local covariance.
All shifted cases passed. The largest relative norm errors were 1.72 × 10⁻¹²
for the model, 6.67 × 10⁻¹⁰ for covariance and 6.72 × 10⁻⁸ for recovered
parameters. Peak memory increased at 128² and in the joint case.
The large costs were repeated derivative evaluations and optimization.
The data support reusing templates and transforms, retaining finite
differences at unsupported or unstable derivatives, and keeping the current
native boundary.

In a second test alternate the two backends **in the same checkout**,
including one unmeasured pair and six timed pairs. Check raw maps,
parameters, ranks, covariance and scores on every pair. The score
absolute tolerance here is 2 × 10⁻⁹. Speedups are ratios within each
pair. The range shows how much times vary under load.

| Image | projected ms | projected_jacobian ms | Median ratio | Range |
| --- | ---: | ---: | ---: | ---: |
| 64² | 708 | 548 | 1.30 | 1.09–1.49 |
| 128² | 1505 | 1077 | 1.37 | 1.13–1.94 |
| 256² | 6556 | 2615 | 2.55 | 2.28–3.12 |
| 512² | 29994 | 11899 | 2.48 | 2.07–2.93 |
| g+r 128² | 2408 | 1368 | 1.70 | 1.62–1.90 |

A separate `--centred` stress test placed the symmetric source exactly at
a pixel corner. With a forward-only difference, the two 256² solutions
landed on opposite sides within 2 × 10⁻⁶ pixel. Twelve of 121 covariance
entries failed the tolerance, with a maximum correlation difference of
0.022. The adaptive central quadrature can change its pixel set here.
Matching the optimizer's signed difference brought that maximum below
7 × 10⁻¹¹ at 256². All comparisons use the raw coordinates and covariance.
Check quadrature convergence separately for centres near a transition.

For a fixed-geometry calibration with 19 training controls and 12 draws per
arm, 1/2/4 workers returned identical ordered results. Median wall times
at 64² were 1.96/1.34/1.31 s, traced peaks 1.98/3.42/5.29 MiB. At 128²
these were 3.17/2.03/1.75 s and 6.73/11.89/21.76 MiB. Limit numerical
library threads before increasing draw concurrency.

## Reproduce

Run at the repository root with the locked environment. The script loader
uses the selected source tree in the current interpreter. Reuse an existing
checkout of `dcd09fde` for `--source` or create the reference below once.
Use a new `--output` directory per experiment to retain the JSON counts.
Repeat both `--controls matched` commands with `corrected` for the known
host correction and the second with `baseline` for smooth training. Repeat
the two staged performance commands with `--centred` and separate paths
for the symmetric stress test. Full nonlinear grids and nested coverage
runs can take hours. Select individual cases for a smoke test.
For interval runs, `--jobs` distributes outer observations to processes.
Set it to 1 before using multiple inner `--workers`. A fresh run writes
batches of four outer observations to `*.batches.jsonl` in order. Use
only the completed JSON summary to quote rates.

```sh
git worktree add --detach .cache/reference dcd09fde
uv run --no-sync python benchmarks/compare/photometric_decomposition.py --source .cache/reference --draws 16
uv run --no-sync python benchmarks/compare/photometric_statistics.py --train 999 --draws 2000 --experiments 128 --inner 199
uv run --no-sync python benchmarks/compare/photometric_statistics.py --train 39 --draws 64 --experiments 0 --conditional 512
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 1999 --draws 1024 --seed 93817 --cases disk ring bar_fixed
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 199 --draws 256 --output .cache/survey
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 99 --draws 128 --cases disk ring --disturbance-stage shapes
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 199 --draws 256 --cases profile spiral unmodelled_ring envelope neighbour --controls matched
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 39 --draws 32 --cases profile spiral --disturbance-stage shapes --controls matched
uv run --no-sync python benchmarks/compare/photometric_intervals.py --cases matched correlated blur --experiments 96 --inner 99 --jobs 3 --output .cache/disk
uv run --no-sync python benchmarks/compare/photometric_intervals.py --cases matched --experiments 256 --inner 99 --seed 903173 --jobs 3 --output .cache/repeat
uv run --no-sync python benchmarks/compare/photometric_intervals.py --cases bar --experiments 64 --inner 99 --starts 2 --jobs 4 --output .cache/bar
uv run --no-sync python benchmarks/compare/photometric_noise.py
uv run --no-sync python benchmarks/compare/photometric_performance.py --source .cache/reference --save .cache/before
uv run --no-sync python benchmarks/compare/photometric_performance.py --backend projected_jacobian --compare .cache/before --save .cache/after
uv run --no-sync python benchmarks/compare/photometric_performance.py --backend projected_jacobian --paired --repeats 6
uv run --no-sync python benchmarks/compare/photometric_performance.py --backend projected_jacobian --sizes 64 128 --workers 1 2 4
```
