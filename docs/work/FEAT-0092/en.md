# FEAT-0092 · Two-dimensional photometric decomposition and inference

[简体中文](zh-CN.md)

## Context and goal

Fit competing projected structures in simulated mass maps, synthetic observations
and calibrated detector images. The existing image, isophote and PSF operations
supply geometry and diagnostics. They do not estimate overlapping component
parameters or relate a finite footprint to extrapolated light.

## Reproduction

On the base revision, locating PhotometricDecomposition finds no operation.
There is no joint fit of two images with common structural parameters.

## Acceptance criteria

- [x] Compose normalized Sérsic, exponential, broken exponential, Ferrers,
  Gaussian, point and core-Sérsic components with a sky. Assess lenses, rings,
  non-elliptical contours and extensibility. Check integrals independently.
- [x] Integrate in physical image coordinates, refine near unresolved gradients,
  include exterior PSF support and retain masks, units and detector orientation.
- [x] Support fixed, bounded and shared parameters, deterministic multiple starts,
  distinct mass objectives, Gaussian variance and raw Poisson counts. Joint fits
  share geometry with band-specific photometry and responses.
- [x] Return component and total maps, residuals, finite and extrapolated fractions,
  uncertainty, degeneracy, stability and comparable-fit diagnostics. Test null and
  injected cases. Treat component labels as projected hypotheses only.
- [x] Verify eager, bound, pipeline, stored and study workflows, bilingual guidance,
  replay, cost, real stellar maps, existing synthetic measurements and full tests.

## Design and limits

Use the existing numerical imaging layer, image Posts, named sources and trusted
value codecs. No new graph node, display dependency, deconvolution step or
automatic identification of dynamical populations. Compare separable least
squares, constrained nonlinear fitting, gradient methods and posterior inference
before choosing dependencies. Limit public evidence to reproducible synthetic
tests and procedures. Keep local simulation products private.

## Refinement after the pilot
- Recognize labelled mass and surface mass density by dimension. Keep the
  measure explicit for unlabelled arrays. Reject inconsistent Poisson input.
- Use the common scalar converter for labelled centres from isophotes,
  lengths, orientations, fluxes, bounds and fixed coordinates. Use registered
  background maps in prediction. Freeze recipe values independently of inputs.
- Check compact centres by independent enclosed-flux integrals. Test a bar
  angle search and record start sensitivity where a local minimum persists.
- Integrate undeformed elliptical Gaussians using the bivariate normal CDF.
  Refine small transverse scales away from the centre and test tilted thin
  sources and narrow rings against higher precision sampling.
- For subpixel or very flat ellipses with known radial integrals, test the
  angular integral over each pixel edge. Bound memory in refined regions.
  Propagate covariance through role fractions, including the aperture response
  to geometry, and retain the constraints that generated the fit. Identify
  parameters affected by singular directions and report component warnings.
- Preserve zeros outside the PSF support under counting likelihoods. Verify
  that a broad core transition cannot hide an unresolved peak from the
  radial moment integrator. Check the numerical cumulative integrals.
- Integrate common geometry once on the union of required source pixels.
  Verify distinct rectangular PSFs and unblurred bands against separate renders.
- Reuse the existing noise functions for seeded repeated recovery on analytic
  or supplied expected images. Include null experiments and retain failed fits.
- Check coordinate translations far from the detector origin and return the
  original frame for centres and constraints. Convert labelled softening,
  sky and variance scalars consistently with map calibration. Rebuild a
  signed fit seeded by labelled coordinates. Exercise the east-left example.
- Verify that fitting a boxy contour can start on an exact ellipse. Integrate
  unresolved non-elliptical sources against an independent half-plane reference,
  including an odd angular harmonic, without changing the radial normalization.
- Preserve exact zeros outside truncated sources and small nonzero probabilities
  in Gaussian wings. Check both signs and rotations before count fitting.
- Report how much of each unit source reaches the valid detector footprint.
  Flag nominal major-axis tips of breaks, truncations and rings outside the image.
  Record the role fractions of every start and their dispersion over converged
  trials. Account for shared orientations with odd harmonics.
- Time wide Gaussian fields. Check shared normal probabilities at pixel
  boundaries against independent marginal integrals in both orientations.
- Verify that faint nonzero expectations survive the PSF on the same footing as
  exact zeros outside finite support. Check asymmetric kernels by direct summation.
- Rebuild the detector prediction from a saved result using the reference
  geometry with the selected band's own flux and sky calibration, including
  registered axes expressed in different units.
- For undersampled images accept a supplied finer PSF with an integer
  sampling ratio per band. Integrate once per sampling scale with exterior
  support, convolve and sum to detector pixels. Preserve detector geometry,
  calibration, response identity, stored values and joint replay. Measure
  point-source interpolation error and execution cost across sampling ratios.
  Check sparse responses against independent convolution at detector edges.
- Retain finite positive Poisson means below the normal floating-point range
  and test large counts. Report a conventional small-sample AIC correction
  separately where defined. Verify against likelihoods and nested models
  with known parameter counts and inclusive pixel selections.
- With the integrated stellar map producer, confirm that the same mass
  and surface mass density give the same source totals at fixed shape.
  Keep linear light separate and preserve the measured pixel area.

## Test plan and handoff

Check analytic fluxes, high-gradient quadrature, convolution boundaries,
registered bands, objective domains, tied covariance, singular fits, persisted
values and deterministic recovery across resolution and noise. See [handoff](handoff.md).

## Outcome

The [measurement guide](../../photometric_decomposition.md) gives input
conventions and runnable examples. [ADR-084](../../adr/0084-photometric-decomposition.md)
records the solver and integration choices. The [benchmark](../../../benchmarks/compare/photometric_decomposition.py)
compares projected, joint and fixed-geometry solutions. The public recovery
experiment counts failed comparisons as well as detections. Local validation
also tested paired injections into a structured host with and without its
known background map. An extended component can absorb the injected signal,
and a fitted compact source can already be present in the control.

The six dedicated test modules cover the forward model, profile integrals,
constraints, inference, recovery and typed workflow. Review the detector
conventions, model comparison domain and persistence boundary before merging.
