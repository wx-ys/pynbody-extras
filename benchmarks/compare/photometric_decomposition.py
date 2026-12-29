"""Time forward models and competing solvers, then test null and injected bulges."""

import argparse
from pathlib import Path

from _comparison import load_source, timer


def scene(size, q=0.58, fraction=0.25):
    import numpy as np

    from pynbodyext.imaging.image import ImageData

    image = ImageData(np.zeros((size, size)), extent=(-16, 16, -16, 16))
    model = {"disk": {"profile": "exponential", "h": 4.2, "flux": 6000 * (1 - fraction), "q": q, "pa": 32}}
    if fraction > 0:
        model["bulge"] = {"profile": "sersic", "n": 2.4, "re": 1.6, "flux": 6000 * fraction, "q": 0.82, "pa": 11}
    return image, model


def cost(size, repeats):
    import numpy as np

    from pynbodyext.imaging.image import gaussian_psf
    from pynbodyext.imaging.photometry import fit, render

    measure = timer({}, repeats)
    image, model = scene(size)
    psf = gaussian_psf(fwhm=2.2)
    truth = render(image, model, psf=psf, order=8)
    approx = measure("render", lambda: render(image, model, psf=psf))
    error = np.abs(truth.data - approx.data).sum() / truth.data.sum()
    print("Relative absolute pixel error against order 8", error)
    assert error < 1.0e-3
    settings = {"psf": psf, "variance": 0.04}
    projected = measure("projected", lambda: fit(truth, "bulge+disk", **settings))
    joint = measure("joint", lambda: fit(truth, "bulge+disk", backend="joint", **settings))
    fixed = {k: v for k, v in projected.params.items() if not k.endswith(".flux")}
    linear = measure("fixed geometry", lambda: fit(truth, "bulge+disk", fixed=fixed, **settings))
    assert projected.success and joint.success and linear.success
    for record in (projected, joint, linear):
        print(
            record.backend,
            "evaluations",
            record.trials[record.best]["nfev"],
            "B/T",
            record.ratios["B/T"],
            "flags",
            record.flags,
        )
        assert abs(record.ratios["B/T"] - 0.25) < 0.005
        np.testing.assert_allclose(record.model.data, projected.model.data, rtol=2.0e-4, atol=1.0e-5)


def recovery(draws):
    """Change apparent flattening, PSF and depth independently on a fixed footprint."""
    from itertools import product

    import numpy as np

    from pynbodyext.imaging.image import gaussian_psf
    from pynbodyext.imaging.photometry import compare, recover, render

    print("B/T q FWHM sigma completed failed lower_BIC flagged median_B/T p16 p84")
    for step, (fraction, q, width, sigma) in enumerate(product((0.0, 0.25), (0.82, 0.32), (1.4, 3.2), (0.15, 1.6))):
        image, model = scene(35, q, fraction)
        psf = gaussian_psf(fwhm=width)
        expected = render(image, model, psf=psf, order=8, background=2.0)
        # Both hypotheses use the injected disk orientation and centre.
        fixed = {"disk.q": q, "disk.pa": 32.0, "disk.x0": 0.0, "disk.y0": 0.0}
        trials = recover(
            expected,
            {"base": "disk", "extended": "bulge+disk"},
            draws=draws,
            seed=2026 + step,
            variance=sigma**2,
            psf=psf,
            background=2.0,
            fixed=fixed,
        )
        bt = []
        preferred = flagged = 0
        for draw in trials:
            base, candidate = draw["base"], draw["extended"]
            if base.success and candidate.success:
                preferred += int(compare(base, candidate)["delta_bic"] < 0)
                flagged += int(bool(candidate.flags))
                bt.append(candidate.ratios["B/T"])
        percentiles = np.percentile(bt, [50, 16, 84]) if bt else np.full(3, np.nan)
        print(
            fraction,
            q,
            width,
            sigma,
            len(bt),
            draws - len(bt),
            preferred,
            flagged,
            *np.round(percentiles, 5),
            flush=True,
        )


def sampling_check():
    """Fit 25 subpixel point-source positions against analytic pixel probabilities."""
    from itertools import product

    import numpy as np
    from scipy.special import ndtr

    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.photometry import fit

    def pixels(edges, centre, sigma):
        return np.diff(ndtr((edges - centre) / sigma))

    edges = np.arange(16) - 7.5
    phases = (-0.41, -0.22, 0.0, 0.17, 0.39)
    print("FWHM sampling completed median_abs_flux_error max_abs_flux_error median_offset max_offset")
    for fwhm in (1.25, 2.5):
        sigma = fwhm / np.sqrt(8 * np.log(2))
        for sampling in (1, 2, 4, 8):
            # Supply the PSF integrated over each fine cell. Construct the
            # target separately using the shifted continuous CDF on the detector.
            radius = 7 * sampling
            fine = (np.arange(2 * radius + 2) - radius - 0.5) / sampling
            mass = pixels(fine, 0.0, sigma)
            kernel = np.outer(mass, mass)
            errors, offsets = [], []
            for x, y in product(phases, repeat=2):
                probability = np.outer(pixels(edges, y, sigma), pixels(edges, x, sigma))
                data = ImageData(1000 * probability, x_edges=edges, y_edges=edges)
                result = fit(data, "point", psf=kernel, psf_oversample=sampling)
                if result.success:
                    p = result.params
                    errors.append(abs(p["point.flux"] / 1000 - 1))
                    offsets.append(np.hypot(p["point.x0"] - x, p["point.y0"] - y))
            metrics = [np.median(errors), max(errors), np.median(offsets), max(offsets)] if errors else [np.nan] * 4
            print(fwhm, sampling, len(errors), *np.round(metrics, 8), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--draws", type=int, default=0, help="Noise realizations per recovery condition.")
    parser.add_argument("--sampling", action="store_true", help="Recover point sources across PSF sampling factors.")
    args = parser.parse_args()
    if args.repeats < 1 or args.size < 32 or args.draws < 0:
        parser.error("Use one or more repeats, at least 32 pixels per side and nonnegative draws.")
    load_source(args.source, (), threads=1)
    cost(args.size, args.repeats)
    if args.sampling:
        sampling_check()
    if args.draws:
        recovery(args.draws)


if __name__ == "__main__":
    main()
