"""Compare overlapping projected sources on the same pixels and fit two linear bands."""

import numpy as np

from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import compare, fit, recover, render


def scene(bulge, disk):
    return {
        "bulge": {"profile": "sersic", "re": 0.9, "n": 2.6, "flux": bulge, "q": 0.84, "pa": 12},
        "disk": {"profile": "exponential", "h": 2.5, "flux": disk, "q": 0.59, "pa": 38},
    }


def main():
    grid = ImageData(np.zeros((41, 55)), extent=(-11, 11, -8.2, 8.2), x_units="kpc", y_units="kpc")
    psf = {"g": gaussian_psf(fwhm=2.4), "i": gaussian_psf(fwhm=1.7)}
    variance = {"g": 0.4**2, "i": 0.3**2}
    background = 2.0
    expected = {
        name: render(grid, model, psf=psf[name], order=8, background=background)
        for name, model in {"g": scene(1200, 4800), "i": scene(2400, 5600)}.items()
    }
    good = np.ones(grid.shape, dtype=bool)
    good[:6, 21:25] = False
    aperture = np.hypot(grid.x_centers, grid.y_centers[:, None]) < 3
    settings = {"psf": psf, "variance": variance, "background": background, "mask": good, "aperture": aperture}
    trials = recover(expected, {"one": "disk", "two": "bulge+disk"}, draws=2, seed=7, **settings)
    for draw in trials:
        reference, result = draw["one"], draw["two"]
        print(result, compare(reference, result))
        for name, band in result.bands.items():
            print(
                name,
                "B/T",
                band.ratios["B/T"],
                "local error",
                band.ratio_stderr["B/T"],
                "within 3 kpc",
                band.aperture_ratios["B/T"],
            )
            assert band.aperture_ratios["B/T"] > band.ratios["B/T"]
            assert np.isnan(band.residual.data[~good]).all()
        assert abs(result.summary()["B/T@i"] - 0.30) < 0.06

    # A detached image uses the same operation as a bound image calculation.
    red = expected["i"].post.decompose(model="bulge+disk", psf=psf["i"], background=background)
    assert red.success and abs(red.ratios["B/T"] - 0.30) < 0.01
    # The stored component geometry can initialize a separate fit on this grid.
    another = fit(expected["g"], red.band.specification, psf=psf["g"], background=background, shared_center=True)
    assert another.success and abs(another.ratios["B/T"] - 0.20) < 0.01


if __name__ == "__main__":
    main()
