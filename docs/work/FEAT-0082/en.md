# FEAT-0082: Classify the cosmic web and measure tidal anisotropy on periodic grids

## Context

Issue #161 asks for reproducible field-based environments alongside particle deposition,
local number densities and Fourier spectra.

## Goal

Measure the T-web, V-web and tidal anisotropy from live or detached grids. Reuse
the same symmetric tensor conventions and retain an option to study alignments.

## Expected behavior

Require a complete periodic parent volume, a physical Gaussian radius and an
explicit eigenvalue threshold. Count strictly larger eigenvalues from zero (void)
through one (sheet) and two (filament) to three (knot). Retain grid order.

## Non-goals

No isolated Poisson solver, inference of missing velocities, automatic threshold
calibration or claim that a zoom region alone represents a cosmological volume.

## Acceptance criteria

- [x] Check periodic metadata and match three regular spatial extents to the declared parent box.
- [x] Recover the smoothed overdensity and negative normalized velocity divergence from the traces.
- [x] Share ordered eigenpairs, treat ambiguous Nyquist signs consistently and classify strict ties.
- [x] Reuse tidal eigenvalues for q² and α. Reject shear data and mark undefined ratios.
- [x] Preserve regular spacing when converting single-precision physical edges. Keep representable tidal ratios across scales.
- [x] Replay scale, threshold, normalization and source. Verify samples, portable results and public discovery.
- [x] Test analytic modes and complete multi-resolution volumes, and document limitations in both languages.

## Design notes

Use existing single-source postprocessors, grid layout validation and pure numerical
kernels. A periodic deposition flag alone certifies only coordinate wrapping.
Keep the parent dimensions explicit even for deposited fields.
On equal-volume cells the contrast of total mass equals the density contrast.
Let both classifiers share one mass-weighted velocity deposit through its
mass denominator and its vector mean. Check the evaluation count on replay.

## Test plan

Exercise plane waves, degeneracies, signs, axis permutations, units, sparse and
cropped inputs, recipe and store round trips, example execution and the full suite.

## Verification

The first test run stopped during collection because the three postprocessors
were absent. The new tests also exposed finite anisotropy in an empty cell,
false compressive axes in a rank-one wave at zero threshold and loss of regular
spacing when converting single-precision edges. The focused suite now passes.
Both guide examples run from a complete periodic input. A fresh interpreter
reconstructed the shared pipeline from its signature alone.

Three full multi-resolution snapshots, each with eleven verified shards and the
coarse exterior, supplied mass and peculiar momentum on 32³ and 64³ grids.
Gaussian radii of 2 and 4 comoving Mpc/h gave twelve checks. The largest relative
mass error was 4.45 × 10⁻¹⁶ or less. Compared with independent full complex
transforms, the maximum absolute trace differences were 1.60 × 10⁻¹⁴ for T-web
and 1.78 × 10⁻¹⁵ for V-web. The anisotropy agreed with the traceless tensor
norm to 4.00 × 10⁻¹⁴.

For 6,277,180 mass-bearing particles the replayed single-deposit pipeline and a
chunked calculation returned identical classes. Nearest-cell labels matched
direct periodic indexing at all 12,662 catalogue positions. On all three 64³
grids at 4 comoving Mpc/h the largest shear eigenvalue stayed below 0.4.
This tests the dependence on scale and threshold. The snapshots share a parent
volume and do not constitute independent statistical samples.

## Outcome

PR #163 adds `TWeb`, `VWeb` and `TidalAnisotropy` to the public catalogue.
Both classifiers can share one mass-weighted velocity deposit. The recipe
preserves the Gaussian radius, eigenvalue thresholds and parent dimensions.
The [guide](../../cosmic_web.md) shows how to check the full volume, replay
the measurement and sample the filament direction at halo positions.
