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
is the 68° fit. Of 1,024 bar detections, 1,020 selected 68° and four
selected 23°. With only 199 training draws (seed 1731) the ring threshold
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
Subtract the hits from 256 to obtain misses. `Matched` means training on the actual disturbed host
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

Use the **same held-out images** for a test of the PSF. The true FWHM
is 2.8 pixels. With FWHM 2 in training and fitting, the cutoff was 2.541,
the FPR interval 0–1.4% and the completeness interval just 0.4–4.0%.
Using FWHM 2.8 in both steps (`known_blur`) gave a cutoff of 2.434,
25/256 false positives (6.4–14.1%) and 256/256 hits (98.6–100%).
The flux bias for the 68° bar went from −42.93 to +1.56 for an input
of 44. The corresponding local intervals went from 0/62/194 to
233/23/0 covered/missed/unknown. This comparison changes both the PSF
used in the fit and the calibration, holding resolution and noise fixed.

Count a hit when **any** competitor clears the cutoff. Identification
is a separate measurement. The injected bar is at 68°. On the broken
disk all 256 hits were assigned to 23°. Even after matched training
all 251 remaining hits chose 23°. For the spiral, 143 of 256 hits chose
68°. The faint sample had 125 hits, of which 93 chose 68°. Use
`detections_by_model` in the injection output, or count `winner` only
where `status == "detected"` in the calibration.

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

### Selecting the host on both sides

Mix the smooth disk and broken exponential with equal probability. Draw
the host and noise independently for every image (seed 85031). Keep
geometry fixed and search 23° and 68° with a true PA of 68°. The two
searches use the **same** 999 training controls (472 smooth) and 1,024
held-out images per arm. Each has a single pooled threshold. True host
labels are used for evaluation only.

* `mixture` fits a smooth disk with and without a bar. The cutoff is 647.300.
* `mixture_search` also fits a broken disk on each side. At every draw it
  compares the two best scores after fitting **both** no-bar and all four
  with-bar candidates. The cutoff is 2.871.

All comparisons completed. Intervals are pointwise 95% limits. The last
column counts detections assigned to the injected PA.

| Search | Input host | False positives | FPR CI % | Hits | Completeness CI % | Hits at 68° |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Smooth | Pooled | 92/1024 | 7.3–10.9 | 489/1024 | 44.7–50.9 | 0 |
| Both | Pooled | 71/1024 | 5.5–8.7 | 1024/1024 | 99.6–100 | 1022 |
| Smooth | Smooth | 0/505 | 0–0.7 | 0/533 | 0–0.7 | 0 |
| Both | Smooth | 44/505 | 6.4–11.5 | 533/533 | 99.3–100 | 532 |
| Smooth | Broken | 92/519 | 14.5–21.3 | 489/491 | 98.5–100 | 0 |
| Both | Broken | 27/519 | 3.5–7.5 | 491/491 | 99.3–100 | 490 |

A pooled FPR near 10% hid complete loss of sensitivity on smooth disks
and selection of the wrong angle for every hit on broken disks. With
both laws available, the best reference selected the true host in all
2,048 held-out images. This favourable case includes both generating
laws and their exact geometry. The threshold itself is noisy. The
quantile interval for the second search is 2.450–3.205.

For a separate numerical check, render unit-flux detector columns using
the saved fixed geometry, subtract the known sky on valid pixels, and
divide columns and data by 0.85. Solve each one- or two-column problem
directly with nonnegative least squares. For all 6,094 searches the
difference between the two group minima of the squared residual agreed
with the stored gain to within 3 × 10⁻¹².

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

In table order, 243, 145 and 215 of the 256 injections were both
detected and assigned to the injected 68° angle.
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

### Calibrating with equivalent covariance inputs

The `--paired` check uses the same 64 two-band images with both metrics.
Each band has its own PSF, mask and covariance on an 11×13 grid. The
diagonal direction of the pixel correlations reverses between bands.
Draw the observations by Cholesky factorization of a covariance built
from periodic lags, then supply either that covariance or its analytic
spectrum to the fitter. Refine the disk centre, scale, axis ratio and PA
for each of the no-bar and two fixed-bar candidates. Use two starts
and `projected_jacobian` throughout.

Compare the measured image, 39 training controls, 12 held-out controls
and 12 injections. Require all gains to be available, a maximum absolute
difference below 10⁻⁵ and identical observed and held-out decisions
at α = 0.10. All decisions agreed. The largest absolute difference
was 3.72 × 10⁻¹¹. This checks the joint search numerically. The small
populations serve only to exercise the threshold and decision rule.

### Precision at high spectral contrast

The `--conditioning` experiment uses an explicit complex Fourier basis,
restricts its covariance to valid pixels and solves the dense system.
It checks 108 spectra and masks at each condition limit. Grids range
from 1×1 to 10×12 and cover one-dimensional, odd and even axes.
Amplitudes are 10⁻⁸, 1 and 10⁸. Columns compare whitening one vector
alone and in a batch of six. Entries are maximum relative errors except
for the absolute log determinant difference.

| Spectral condition limit | Gram | log determinant | Probe | Column |
| --- | ---: | ---: | ---: | ---: |
| 10 | 1.80e−15 | 1.82e−12 | 7.70e−16 | 3.43e−16 |
| 10⁵ | 4.66e−12 | 2.14e−11 | 3.47e−12 | 7.48e−14 |
| 10⁹ | 9.27e−8 | 1.02e−7 | 4.18e−8 | 1.41e−15 |

At the highest contrast, three column comparisons initially failed the
elementwise check (absolute tolerance 10⁻¹¹ and relative tolerance 10⁻¹⁰).
Removing residual projections onto the missing columns reduced the largest
relative column difference from 2.21 × 10⁻¹⁰ to 1.41 × 10⁻¹⁵. All 324
comparisons passed. The direct solve also uses double precision. At high
contrast allow for error in both methods, especially in the log determinant.
The well-conditioned stencil tolerance does not extend to arbitrary spectra.

### Transfer with independent disk and bar centres

Repeat the two-start search with both centres, scales, axis ratios and
angles free. Use the same seed, sample sizes, independent training split
and detector pairs as above. Include the matched case for reference.
The last three rows have **identical** correlated test images and vary
the training noise and fit metric. Coverage refers to the local 90% bar
flux interval, in the order covered / missed / unknown.

| Setting | Failed training | Cut | Null +/−/? | FPR CI % | Injected +/−/? | Completeness CI % | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth, FWHM 2 | 0 | 12.295 | 28/222/6 | 7.4–18.1 | 190/63/3 | 68.4–80.5 | 227/24/5 |
| FWHM 2.8, fit 2 | 0 | 12.295 | 208/48/0 | 75.9–85.8 | 181/75/0 | 64.7–76.2 | 88/168/0 |
| FWHM 2.8, fit 2.8 | 0 | 11.518 | 27/229/0 | 7.1–15.0 | 116/136/4 | 39.1–53.2 | 231/17/8 |
| Faint × 0.22 | 0 | 12.295 | 26/228/2 | 6.7–15.4 | 27/227/2 | 7.1–15.9 | 165/85/6 |
| Two winding arms | 0 | 12.295 | 256/0/0 | 98.6–100.0 | 256/0/0 | 98.6–100.0 | 0/256/0 |
| Independent / diagonal | 0 | 12.295 | 242/12/2 | 91.0–97.6 | 249/6/1 | 94.4–99.1 | 36/219/1 |
| Correlated / diagonal | 2 | 88.624–89.909 | 28/226/2 | 7.4–16.3 | 32/221/3 | 8.7–18.5 | 36/219/1 |
| Correlated / known | 1 | 13.857–14.017 | 23/232/1 | 5.8–13.6 | 95/153/8 | 31.2–46.5 | 202/46/8 |

The PSF mismatch produced 208 false positives and only 181 hits,
whereas the fixed search on those same images produced zero false
positives and four hits. With the correct PSF the free fit reduced
flux bias from +69.29 to +23.37 (256 and 252 estimable fits).
The faint bar has flux 9.68. Its fitted bias was +31.84 on 254
estimable fits. With arms, none of the 256 intervals covered the
planted flux. Choosing a more flexible geometry still requires
controls representative of the host.

With known covariance, the unavailable training score made the cutoff
an interval. One control and two injections fell inside the ambiguous
region. Six additional injections had failed searches. For correlated training with a
diagonal fit, two controls and one injection failed and two more
injections were ambiguous because of the threshold bounds.
Unresolved results in rows with complete training come from failed
searches. The known metric reduced bar flux bias from +95.48 to +25.06
(255 and 250 estimable injections), leaving considerable bias relative
to the injected 44.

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

The disk rows give raw coverage counts out of N. The final columns
are signed bias and median interval width for h, in pixels. Each row
uses 99 new conditional draws per fitted observation. Cases with 96
observations use the same standard normal input (seed 586819). Each
pair of correlated rows and each pair of broad-PSF rows share the
same observed pixels. Compare rows as paired experiments. The first
q result (78/96 with 95% interval 72.0–88.5%) prompted a separate run
of 256 observations with seed 903173. Keep it separate from the first
run and retain the original interval rule.

| Disk experiment | N | h | q | PA | Flux | x | y | Bias h | Width h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 96 | 85 | 78 | 87 | 87 | 88 | 88 | +0.0018 | 0.142 |
| Repeat | 256 | 233 | 226 | 235 | 239 | 241 | 236 | −0.0002 | 0.146 |
| Correlated, modelled | 96 | 83 | 79 | 87 | 86 | 85 | 87 | +0.0029 | 0.447 |
| Correlated, diagonal fit | 96 | 36 | 32 | 37 | 24 | 34 | 35 | +0.0215 | 0.145 |
| PSF 2.8, fit 2 | 96 | 3 | 43 | 89 | 30 | 88 | 86 | +0.1743 | 0.158 |
| PSF 2.8, fit 2.8 | 96 | 83 | 78 | 88 | 88 | 88 | 88 | +0.0022 | 0.155 |

All 736 measurements and 72,864 refits converged. All six fields had
an interval in every case. The independent repeat gave 226/256 for q
(83.7–92.0%). The correlated fit with the correct metric gave 79/96
(73.2–89.3%). Inspect several fields and sampling errors before assigning
a general coverage rate.

On the same correlated observations, using the diagonal variance for
both the fit and the bootstrap reduced the median flux interval width
from 307.6 to 64.9. Coverage fell from 86/96 (81.7–94.9%) to 24/96
(16.7–34.9%). With a misspecified PSF, h coverage fell to 3/96
(0.6–8.9%) despite a similar interval width to the correct fit,
83/96 (78.0–92.6%). The model bias exceeded the typical interval width.

For 64 observations containing a bar, all first fits converged and 7 of
6,336 refits failed. Another 4 had unidentified bar shapes. Each bias and
median width uses 64 estimates. The interval width uses the estimable
refits only. Coverage uses a three-way check over all assignments of
missing ranks. The last column gives full-denominator 95% bounds in percent.

| Parameter | Estimable refits | Bias | Median width | Covered / missed / unknown | CI % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Disk h | 6329 | +0.0251 | 0.251 | 57/7/0 | 78.8–95.5 |
| Disk q | 6329 | −0.00084 | 0.0504 | 56/8/0 | 76.8–94.4 |
| Disk PA (°) | 6329 | −0.143 | 4.93 | 56/6/2 | 76.8–96.5 |
| Disk flux | 6329 | −3.29 | 89.4 | 60/4/0 | 84.8–98.3 |
| Bar a | 6325 | +0.234 | 3.44 | 55/9/0 | 75.0–93.4 |
| Bar q | 6325 | −0.0163 | 0.385 | 64/0/0 | 94.4–100 |
| Bar PA (°) | 6325 | −1.21 | 32.1 | 54/9/1 | 73.1–93.4 |
| Bar flux | 6329 | +8.25 | 66.7 | 53/11/0 | 71.3–91.1 |
| Bar/T | 6329 | +0.00489 | 0.0403 | 55/9/0 | 75.0–93.4 |

The apparently perfect coverage of bar q comes with a median interval
spanning 96% of its allowed range [0.18, 0.58]. These measurements give
little information about its precise value. These experiments also leave
uncertainty due to model selection and estimating the detector response
outside the interval.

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
column uses prepared designs. The Jacobian column measures the full
parameter derivative used for local covariance. Optimizer time includes
all calls to the derivative of the projected residual.

| Image | Templates | PSF | Linear | Jacobian | Nonlinear | Uncertainty | Full fit | One recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64² A | 4.57 / 1.04 | 1.09 / 0.28 | 0.30 / 0.13 | 156.55 / 1.55 | 619 / 3.34 | 128 / 1.55 | 758 / 3.49 | 649 / 3.59 |
| 64² B | 4.33 / 1.04 | 0.96 / 0.16 | 0.35 / 0.13 | 162.22 / 1.49 | 755 / 3.24 | 146 / 1.49 | 696 / 3.45 | 697 / 3.52 |
| 128² A | 20.38 / 3.68 | 2.54 / 0.93 | 1.05 / 0.38 | 343.74 / 5.69 | 1471 / 12.72 | 394 / 5.69 | 1824 / 13.28 | 1832 / 13.66 |
| 128² B | 38.95 / 3.68 | 1.48 / 0.57 | 0.98 / 0.38 | 144.53 / 7.85 | 1410 / 14.89 | 132 / 7.85 | 1751 / 15.61 | 1415 / 15.88 |
| 256² A | 94.98 / 13.07 | 9.55 / 3.65 | 6.27 / 1.50 | 1318.47 / 21.08 | 7742 / 49.10 | 1464 / 21.08 | 10215 / 51.24 | 8820 / 52.76 |
| 256² B | 87.59 / 13.07 | 6.42 / 2.27 | 6.00 / 1.50 | 348.36 / 14.84 | 3764 / 42.88 | 433 / 14.84 | 4130 / 45.67 | 4217 / 46.74 |
| 512² A | 336.44 / 18.15 | 93.65 / 13.25 | 38.42 / 6.00 | 6856.95 / 50.16 | 32167 / 170.06 | 6794 / 52.03 | 37726 / 178.61 | 38111 / 184.62 |
| 512² B | 400.26 / 18.15 | 59.17 / 8.46 | 62.79 / 6.00 | 1492.64 / 43.45 | 13047 / 160.06 | 1506 / 44.03 | 16272 / 170.84 | 14281 / 175.10 |
| g+r 128² A | 16.83 / 3.90 | 6.61 / 1.34 | 3.43 / 0.38 | 449.91 / 8.29 | 2411 / 21.94 | 425 / 8.29 | 2866 / 23.03 | 2798 / 23.67 |
| g+r 128² B | 20.17 / 3.90 | 4.02 / 0.90 | 3.08 / 0.38 | 113.07 / 9.79 | 1649 / 23.84 | 138 / 9.79 | 1964 / 25.30 | 1600 / 25.84 |

Require identical ranks and pointwise agreement of responses, coefficients,
model images, parameters, scores, noisy recovery and column norms with
`rtol=0.0002`, `atol=0.000002`, allowing `rtol=0.002` for local covariance.
All shifted cases passed. The largest relative norm errors were 1.24 × 10⁻¹²
for the model, 3.03 × 10⁻¹⁰ for covariance and 7.26 × 10⁻⁸ for recovered
parameters. The same raw checks against A passed with B under Python
3.14.10 on Windows for 64², 128² and joint 128²
(`--sizes 64 128 --joint 128 --repeats 1`, same NumPy and pynbody versions,
no local native extension).
Peak memory increased at 128² and in the joint case.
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
| 64² | 883 | 676 | 1.27 | 1.16–1.51 |
| 128² | 1828 | 1317 | 1.40 | 1.15–1.48 |
| 256² | 9098 | 3402 | 2.59 | 2.45–2.89 |
| 512² | 39006 | 14920 | 2.75 | 2.10–3.22 |
| g+r 128² | 2870 | 1745 | 1.70 | 1.58–1.84 |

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

### Does the solver change a search decision?

The noiseless checks above test accuracy for well determined sources.
Use the two-start `bar_shapes` experiment for a separate check with
multiple local optima. Rerun **all** 199 training, 256 control and 256
injection searches with each solver. Keep the seed, starting points,
geometry limits and budget fixed and train each threshold independently
of the test images.

The original solver lost one training comparison, giving the threshold
range 7.711–8.248. The derivative solver lost none, with cutoff 7.711.
Its FPR was 28/255 decided controls (95% interval on the full sample
7.4–15.9%) with one unknown, and completeness was 217/256 (79.8–88.9%).
Each row below gives counts under the derivative solver, grouped by
the original decision. The plus sign denotes detection.

| Original decision | Controls + | − | ? | Injections + | − | ? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| + | 21 | 1 | 0 | 212 | 0 | 0 |
| − | 1 | 225 | 1 | 0 | 38 | 0 |
| ? | 6 | 1 | 0 | 5 | 1 | 0 |

Two controls changed between definite decisions, one in each direction.
Using zero-based indices, gains for control 149 were 7.218 and 7.853,
and for 205 they were 8.392 and 5.863. All four fits reached a bar
scale bound. As a diagnostic, initialize each solver at the other
solution. At fixed geometry the projected scores agreed within 2 × 10⁻¹³,
and local reoptimization changed each by less than 2 × 10⁻⁶.
The fits reached different local optima. A matching objective does
not guarantee the same search path. Recalibrate when changing the solver.

To reproduce these diagnostic inputs, use the smooth no-bar mean from
`detector("bar_shapes", *components("bar_shapes"))`. For control index
`i` pass the second child of
`np.random.SeedSequence(1731, spawn_key=(1, i)).spawn(2)` to
`np.random.default_rng`. Add a standard normal image scaled by 0.85.
Use the original mask, both candidate settings from `setup` and fit
seed 34. For the cross-check copy just the fitted free shapes into the
other starting model and use one start with a 200-evaluation limit.
These two selected images contribute no additional calibration draws.

### Independent repeat with four starts

Change the noise seed to 903211 and the budget to four starts of at most
100 evaluations. Keep the optimizer seed at 34 and repeat the paired
experiment with 199 new training controls and 256 new images per arm.
This changes both budget and sample, so differences from the previous
experiment cannot be attributed to the number of starts alone.

| Solver | Failed training | Cut | Null +/−/? | FPR CI % | Injected +/−/? | Completeness CI % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `projected` | 0 | 9.602 | 19/237/0 | 4.5–11.3 | 198/58/0 | 71.7–82.3 |
| `projected_jacobian` | 1 | 9.602–9.674 | 20/236/0 | 4.8–11.8 | 196/58/2 | 70.9–82.3 |

Only control 83 switched between definite outcomes. Its gain went
from 2.008 to 11.192. Both optima were on the bar scale limit.
Starting at the other fit gave identical scores there and changed
each by less than 10⁻⁸ after reoptimization. An eight-start diagnostic
on this control alone gave 11.192 for both solvers (200 evaluations
per start). Keep that post hoc check out of the calibration.

All four bar starts failed on training
image 99 under the derivative solver. Its missing statistic left
injections 147 and 175 inconclusive despite near-identical pairwise
gains of 9.673 and 9.650. All other held-out decisions agreed.

## Reproduce

Run at the repository root with the locked environment. The script loader
uses the selected source tree in the current interpreter. Reuse an existing
checkout of `dcd09fde` for `--source` or create the reference below once.
Use a new `--output` directory per experiment. The injection JSON keeps
the counts and fitted search options, plus the statistic, decision,
failed starts and flags for each draw in order.
Use `--controls corrected` only for the known additive discrepancy test.
Full nonlinear grids and nested coverage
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
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 1999 --draws 1024 --seed 93817 --cases disk ring bar_fixed --output .cache/fixed-main
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 199 --draws 256 --output .cache/survey
uv run --no-sync python benchmarks/compare/photometric_injections.py --cases bar_shapes --train 199 --draws 256 --backend projected_jacobian --output .cache/accelerated
uv run --no-sync python benchmarks/compare/photometric_injections.py --cases bar_shapes --seed 903211 --starts 4 --max-nfev 100 --train 199 --draws 256 --backend projected --output .cache/recheck-default
uv run --no-sync python benchmarks/compare/photometric_injections.py --cases bar_shapes --seed 903211 --starts 4 --max-nfev 100 --train 199 --draws 256 --backend projected_jacobian --output .cache/recheck-deriv
uv run --no-sync python benchmarks/compare/photometric_injections.py --cases mixture mixture_search --seed 85031 --train 999 --draws 1024 --output .cache/mix
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 199 --draws 256 --disturbance-stage free --cases blur known_blur correlated ignored empirical faint spiral --output .cache/free
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 99 --draws 128 --cases disk ring --disturbance-stage shapes --output .cache/disk-ring-shapes
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 199 --draws 256 --cases profile spiral unmodelled_ring envelope neighbour --controls matched --output .cache/fixed-controls
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 199 --draws 256 --cases profile spiral unmodelled_ring envelope neighbour --controls corrected --output .cache/fixed-oracle
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 39 --draws 32 --cases profile spiral --disturbance-stage shapes --controls baseline --output .cache/transfer-baseline
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 39 --draws 32 --cases profile spiral --disturbance-stage shapes --controls matched --output .cache/transfer-matched
uv run --no-sync python benchmarks/compare/photometric_injections.py --train 39 --draws 32 --cases profile spiral --disturbance-stage shapes --controls corrected --output .cache/transfer-corrected
uv run --no-sync python benchmarks/compare/photometric_intervals.py --cases matched correlated ignored blur known_blur --experiments 96 --inner 99 --jobs 3 --output .cache/disk
uv run --no-sync python benchmarks/compare/photometric_intervals.py --cases matched --experiments 256 --inner 99 --seed 903173 --jobs 3 --output .cache/repeat
uv run --no-sync python benchmarks/compare/photometric_intervals.py --cases bar --experiments 64 --inner 99 --starts 2 --jobs 4 --output .cache/bar
uv run --no-sync python benchmarks/compare/photometric_noise.py --conditioning --paired
uv run --no-sync python benchmarks/compare/photometric_performance.py --source .cache/reference --save .cache/before
uv run --no-sync python benchmarks/compare/photometric_performance.py --backend projected_jacobian --compare .cache/before --save .cache/after
uv run --no-sync python benchmarks/compare/photometric_performance.py --centred --repeats 1 --source .cache/reference --save .cache/centred-before
uv run --no-sync python benchmarks/compare/photometric_performance.py --centred --repeats 1 --backend projected_jacobian --compare .cache/centred-before --save .cache/centred-after
uv run --no-sync python benchmarks/compare/photometric_performance.py --backend projected_jacobian --paired --repeats 6 --save .cache/paired
uv run --no-sync python benchmarks/compare/photometric_performance.py --backend projected_jacobian --sizes 64 128 --workers 1 2 4
```

Count changes of decision on the paired solver runs.

```python
from collections import Counter
from pathlib import Path
import json

def outcomes(folder):
    path = Path(".cache", folder, "bar_shapes.json")
    return json.loads(path.read_text(encoding="utf-8"))["records"]

a, b = outcomes("survey"), outcomes("accelerated")
for arm in ("null", "alternative"):
    pairs = zip(a[arm], b[arm], strict=True)
    print(arm, Counter((x["status"], y["status"]) for x, y in pairs))
```
