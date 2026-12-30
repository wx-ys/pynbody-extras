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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--sizes", nargs="+", type=int, default=[17, 64, 128, 256, 512])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--draws", type=int, default=32)
    args = parser.parse_args()
    if min(args.sizes) < 12 or min(args.draws, args.repeats) < 1:
        parser.error("Use at least 12 pixels on each side and positive repeats and draws.")
    load_source(args.source, (), threads=1)
    for size in args.sizes:
        for missing in (0, 63):
            check(size, missing, args.repeats, args.draws)


if __name__ == "__main__":
    main()
