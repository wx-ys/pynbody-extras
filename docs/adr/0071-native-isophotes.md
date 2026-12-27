# ADR-071 · Fit radial isophotes at the image boundary

[简体中文](0071-native-isophotes.zh-CN.md) · [FEAT-0080](../work/FEAT-0080/en.md) · [User guide](../isophotes.md)

Proposed for human review. Retain [image ownership](0056-simulation-imaging-and-figures.md)
and [native array lifetimes](0038-native-array-ownership.md).

The existing threshold operation describes an area. A radial fit iterates
over many closely spaced samples and needs the preceding geometry. Give it
a distinct `image.fit_isophotes` Post identity. Its adapter freezes masks
and radii. ImageData aligns masks and owns coordinates, conversions and
units. Return portable arrays so the existing store can read a saved
measurement without executing the solver.

Use one call to the existing C++17 extension per profile. Borrow aligned
arrays synchronously, release the GIL for the two sweeps and return owned
columns. A missing binding raises ImportError only on execution. Maintaining
a second Python implementation or installing Photutils at runtime would add
an independent solver and an ambiguous choice of numerical semantics.

Use the [Photutils polar-angle method](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#geometry-corrections)
as a reference. Keep the detector frame, including nonuniform pixel centres.
Only converged fits seed neighbours. Preserve failed rows and report their
reason so radial selections remain aligned across images. Document the
differences and test recovery on analytic images independently of Photutils.

## Typed profile revision

The user requested a typed radial sequence and error estimates. Advance the
image Post to version 2 to distinguish the new product from the prototype
dictionary. Retain named column reads. Integer selection and iteration yield
single ellipses. Slices and masks yield profiles. Use the existing lazy visual
value factories to restore both types from numerical columns and retained
sample coordinates, without the detector or native module. Preserve the
scale needed to plot y in the original detector frame. Project the native
least-squares errors and mark unavailable uncertainties with NaN.

## Correlation and shape revision

Version 3 accounts for the bilinear weights of shared detector pixels under
an independent, equal-variance pixel noise model. A prior image convolution
or physical substructure can introduce further correlations. Preserve ordinary
least squares for geometry. Use both second-harmonic components to update a
free, nearly circular shape without dividing by its vanishing ellipticity.
Retain the original angular convention and keep stored profiles unchanged.
These numerical changes require new recipes for remeasurement.

## Solver options and fitted mean errors

Post version 4 records update method and sampling angle in the recipe.
The default retains the polar basis. At half the iteration limit, once
the minimum iteration count has also been reached, a slow ring can use
damped simultaneous corrections. Keep the same stopping test. Expose
both strategies separately for controlled comparisons. Uniform eccentric
anomaly changes both positions and the harmonic basis. Retain the choice
on saved rows so coefficients from different bases remain identifiable.

At fixed semimajor axis, let L map the samples to the free low-order
harmonics, D give their radial response to each geometry parameter, and w
average the retained samples. Linearization of the fitted constraints
gives effective weights wᵀ − wᵀ D (L D)⁻¹ L. Solve the small system with
pivoting. Apply the same sparse pixel projection used for other errors.
Report this as int_err_fit alongside the conditional int_err. An undefined
linearization gives NaN. Older measurements lack the new error, and
loading them never runs a fit.

## Execution policy for version 4

[TASK-0033](../work/TASK-0033/en.md) retains the model and stopping
conditions. Reuse a factorization only for unchanged, fully retained
angular samples. Defer residuals and scatter until clipping, a gradient
retry or convergence needs them. Check analytic aperture boundaries
against the original normalized pixel-centre test and add finite pixels
in detector order.

Use the existing optional OpenMP build. Keep the seed and successful
neighbours in order within each sweep. Divide balanced sweeps between
workers, or sample the inner and gradient ellipses concurrently for
unbalanced sweeps. Keep the two strategies mutually exclusive. Fixed
geometry and final measurements have independent rows. Prefix sums of
retained counts assign disjoint coordinate slices. Worker scratch space
is local to one call. Join before rethrowing exceptions or returning to
Python. Leave the process-wide thread configuration unchanged.

Keep the Post at version 4. A new scalar field may explicitly opt into
`post_omit_default` metadata to preserve existing recipe keys when its
default can be reconstructed. Only the automatic thread limit opts in
here. Record a positive limit verbatim so replay respects it.
