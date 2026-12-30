"""Check the fixed covariance operator independently in pixel and frequency space."""

import argparse
from pathlib import Path

from _comparison import load_source, timer


def covariance(values, valid):
    """Apply the selected covariance using only a five-point periodic stencil."""
    import numpy as np

    image = np.zeros(valid.shape + values.shape[1:])
    image[valid] = values
    result = image.copy()
    for axis, rho in enumerate((0.125, 0.25)):
        result += rho * (np.roll(image, 1, axis=axis) + np.roll(image, -1, axis=axis))
    return result[valid]


def check(size, missing, repeats, draws):
    import numpy as np

    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.photometry._covariance import whitening

    rng = np.random.default_rng(117 + size)
    image = ImageData(np.zeros((size, size)))
    valid = np.ones(image.shape, dtype=bool)
    valid.flat[rng.choice(size * size, missing, replace=False)] = False
    n = int(valid.sum())
    f = np.cos(2 * np.pi * np.fft.fftfreq(size))
    spectrum = 1 + 0.25 * f[:, None] + 0.5 * f
    measure = timer({}, repeats)
    print("side, valid, missing", size, n, missing, flush=True)
    operator = measure("factor and probe", lambda: whitening(image, valid, None, spectrum))
    # Choose x freely and set b=C_vv x. Then W(b).T W(b)=b.T x.
    x = rng.standard_normal((n, 4))
    b = covariance(x, valid)
    z = measure("whiten 4 columns", lambda: operator.whiten(b))
    score = z.T @ z
    exact = b.T @ x
    error = np.linalg.norm(score - exact) / np.linalg.norm(exact)
    assert error < 1.0e-11 and operator.info["probe_error"] < 1.0e-11
    if size <= 24:
        dense = covariance(np.eye(n), valid)
        lower = np.linalg.cholesky(dense)
        np.testing.assert_allclose(2 * np.log(lower.diagonal()).sum(), operator.logdet, atol=1.0e-10)
        direct = np.linalg.solve(lower, b)
        np.testing.assert_allclose(score, direct.T @ direct, rtol=1.0e-11, atol=1.0e-11)
    measure("simulate", lambda: operator.sample(rng))
    squared = []
    for _ in range(draws):
        white = operator.whiten(operator.sample(rng))
        squared.append(float(white @ white))
    deviation = (np.mean(squared) - n) / np.sqrt(2 * n / draws)
    assert abs(deviation) < 6.0
    print(
        "probe, Gram relative error, sample mean chi2 / n, standardized deviation",
        operator.info["probe_error"],
        error,
        np.mean(squared) / n,
        deviation,
        flush=True,
    )


def conditioning():
    """Compare masked spectra with an explicit Fourier basis on small grids."""
    import numpy as np

    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.photometry._covariance import whitening

    rng = np.random.default_rng(88533)
    for condition in (10, 1e5, 1e9):
        errors = []
        for shape in ((1, 1), (1, 14), (13, 1), (4, 4), (6, 7), (7, 6), (7, 9), (10, 12)):
            image = ImageData(np.zeros(shape))
            y, x = np.indices(shape)
            n = x.size
            phase = np.outer(y, y) / shape[0] + np.outer(x, x) / shape[1]
            fourier = np.exp(2j * np.pi * phase) / np.sqrt(n)
            for count in sorted({1, n // 3 + 1, n // 2 + 1, max(1, n - 2), n}):
                for amplitude in (1e-8, 1.0, 1e8):
                    z = rng.random(shape)
                    z = np.maximum(z, z[-y, -x])
                    if n > 1:
                        z = (z - z.min()) / np.ptp(z)
                    spectrum = amplitude * condition**z
                    valid = rng.permutation(n).reshape(shape) < count
                    op = whitening(image, valid, None, spectrum)
                    rows = fourier[valid.ravel()]
                    direct = ((rows * spectrum.ravel()) @ rows.T.conj()).real
                    data = rng.normal(size=(count, 6))
                    gram = data.T @ np.linalg.solve(direct, data)
                    white = op.whiten(data)
                    column = op.whiten(data[:, 1])
                    np.testing.assert_allclose(column, white[:, 1], atol=1e-11, rtol=1e-10)
                    errors.append(
                        (
                            np.linalg.norm(white.T @ white - gram) / np.linalg.norm(gram),
                            abs(op.logdet - np.linalg.slogdet(direct)[1]),
                            op.info["probe_error"],
                            np.linalg.norm(column - white[:, 1]) / np.linalg.norm(column),
                        )
                    )
        worst = np.max(errors, axis=0)
        print("condition limit, cases, max Gram, logdet, probe, column errors", condition, len(errors), *worst)
        # The reference solve and the Fourier operator both use double precision.
        assert np.all(worst[:3] < max(1e-10, 5e-15 * condition))
        assert worst[3] < 1e-11


def paired_search():
    """Check both covariance representations on identical two-band observations."""
    import numpy as np

    from pynbodyext.imaging.image import ImageData, gaussian_psf
    from pynbodyext.imaging.photometry import calibrate, render

    shape = (11, 13)
    grid = ImageData(np.zeros(shape), extent=(-6.5, 6.5, -5.5, 5.5), x_units="kpc", y_units="kpc")
    y, x = np.indices(shape)
    dy = np.subtract.outer(y.ravel(), y.ravel())
    dx = np.subtract.outer(x.ravel(), x.ravel())
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    power, dense, lower, mask, psf = {}, {}, {}, {}, {}
    null, injected = {}, {}
    for j, band in enumerate(("g", "r")):
        # Reverse the diagonal correlation between bands. Build the reference
        # from pixel lags, independently of the Fourier transform.
        direction = (-1) ** j
        variance = (0.63 + 0.2 * j) ** 2
        lags = np.zeros(shape)
        lags[0, 0] = 1.0
        lags[0, 1] = lags[0, -1] = 0.15
        lags[1, 0] = lags[-1, 0] = 0.12
        lags[1, direction] = lags[-1, -direction] = 0.13
        dense[band] = variance * lags[dy, dx]
        lower[band] = np.linalg.cholesky(dense[band])
        power[band] = variance * (
            1
            + 0.3 * np.cos(2 * np.pi * fx)
            + 0.24 * np.cos(2 * np.pi * fy)
            + 0.26 * np.cos(2 * np.pi * (fy + direction * fx))
        )
        mask[band] = (3 * y + 5 * x + j) % (6 + j) != 0
        psf[band] = gaussian_psf(fwhm=1.5 + 0.7 * j)
        disk = {"profile": "exponential", "h": 2.05, "q": 0.68, "pa": 29.0, "flux": 820 + 380 * j}
        bar = {"profile": "ferrers", "a": 3.4, "q": 0.35, "pa": 71.0, "alpha": 1.5, "flux": 28 + 20 * j}
        response = {"psf": psf[band], "order": 5, "background": 2.0}
        null[band] = render(grid, {"disk": disk}, **response)
        injected[band] = render(grid, {"disk": disk, "bar": bar}, **response)

    rng = np.random.default_rng(10982)

    def observe(mean):
        return {
            b: im.with_data(im.data + (lower[b] @ rng.normal(size=x.size)).reshape(shape)) for b, im in mean.items()
        }

    models = {"null": {"disk": {"profile": "exponential"}}}
    options = {}
    for pa in (28, 71):
        label = f"bar{pa}"
        models[label] = {**models["null"], "bar": {"profile": "ferrers"}}
        fixed = {"x0": 0.0, "y0": 0.0, "a": 3.4, "q": 0.35, "pa": pa, "alpha": 1.5}
        options[label] = {"fixed": {"bar." + name: value for name, value in fixed.items()}}
    observation = observe(injected)
    controls = [observe(null) for _ in range(39 + 12)]
    tests = [observe(injected) for _ in range(12)]

    def search(**metric):
        result = calibrate(
            observation,
            models,
            options=options,
            null=controls,
            alternative=tests,
            psf=psf,
            mask=mask,
            background=2.0,
            order=3,
            shared_center=False,
            train=39,
            draws=12,
            starts=2,
            alpha=0.1,
            backend="projected_jacobian",
            **metric,
        )
        rows = (result.observed, *result.training, *result.null.draws, *result.alternative.draws)
        assert all(row.statistic is not None for row in rows)
        return np.array([row.statistic for row in rows]), [row.status for row in rows]

    fft, decision = search(noise_power=power)
    direct, reference = search(covariance=dense)
    error = np.abs(fft - direct)
    print("paired two-band searches, median and maximum absolute gain errors", len(error), np.median(error), max(error))
    assert len(error) == 64 and max(error) < 1e-5 and decision == reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--sizes", nargs="+", type=int, default=[17, 64, 128, 256, 512])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--conditioning", action="store_true", help="Add small high-contrast spectral tests.")
    parser.add_argument("--paired", action="store_true", help="Compare full two-band searches with both metrics.")
    args = parser.parse_args()
    if min(args.sizes) < 12 or min(args.draws, args.repeats) < 1:
        parser.error("Use at least 12 pixels on each side and positive repeats and draws.")
    load_source(args.source, (), threads=1)
    if args.conditioning:
        conditioning()
    if args.paired:
        paired_search()
    for size in args.sizes:
        for missing in (0, 63):
            check(size, missing, args.repeats, args.draws)


if __name__ == "__main__":
    main()
