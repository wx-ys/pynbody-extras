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
