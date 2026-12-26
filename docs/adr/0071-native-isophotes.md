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
