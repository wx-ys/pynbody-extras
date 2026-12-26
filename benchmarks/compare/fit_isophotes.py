"""Compare native ellipse profiles with Photutils on clean and noisy exponential discs.

After building the native extension, run from the repository root with Python 3.11::

    uv run --no-sync --with photutils==3.0.0 python benchmarks/compare/fit_isophotes.py --repeats 3

Both public calls start with the same free geometry and sample the same radii.
Wall times include each API's own diagnostics. Photutils also computes enclosed
fluxes and parameter uncertainties, so this ratio applies to a profile workflow.
"""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter

from _comparison import load_source


def measure(call, repeats):
    """Exclude warm-up, image preparation and output comparisons from the median."""
    result = call()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        elapsed.append(1000 * (perf_counter() - start))
    return result, median(elapsed)


def compare(noise, repeats):
    """Fit the same offset and tilted source in both pixel conventions."""
    import numpy as np
    from photutils.isophote import Ellipse, EllipseGeometry

    from pynbodyext.imaging.image import ImageData

    y, x = np.indices((257, 321), dtype=float)
    x -= 160.65
    y -= 127.35
    c, s = np.cos(0.65), np.sin(0.65)
    radius = np.hypot(x * c + y * s, (y * c - x * s) / 0.64)
    pixels = np.exp(-radius / 38) + noise * np.random.default_rng(31415).normal(size=radius.shape)
    image = ImageData(pixels)
    seed = {"x0": 160.0, "y0": 128.0, "eps": 0.2, "pa": 0.45}
    options = {"sma0": 32.0, "step": 0.1, "minit": 10, "maxit": 50, "conver": 0.05}

    def fit_reference():
        geometry = EllipseGeometry(sma=options["sma0"], **seed)
        ellipse = Ellipse(pixels, geometry=geometry, threshold=np.inf)
        return ellipse.fit_image(minsma=8.0, maxsma=115.0, **options)

    reference, reference_ms = measure(fit_reference, repeats)
    radii = reference.sma
    # Photutils centres the first pixel at (0, 0). ImageData uses (0.5, 0.5).
    native_seed = {**seed, "x0": seed["x0"] + 0.5, "y0": seed["y0"] + 0.5}
    native, native_ms = measure(lambda: image.fit_isophotes(radii, **native_seed, **options), repeats)
    np.testing.assert_allclose(native["sma"], radii, rtol=1e-13, atol=0.0)
    ref_ok = reference.stop_code == 0
    native_ok = native["stop_code"] == 0
    both = ref_ok & native_ok
    print(f"shape={pixels.shape} noise_sigma={noise:g} rings={len(radii)} repeats={repeats}")
    print(f"  Photutils {reference_ms:.3f} ms  converged={ref_ok.sum()}  iterations={int(reference.n_iter.sum())}")
    print(f"  native    {native_ms:.3f} ms  converged={native_ok.sum()}  iterations={native['niter'].sum()}")
    if not both.any():
        raise RuntimeError("No jointly converged rings to compare.")
    print(f"  time ratio={reference_ms / native_ms:.2f}x  max differences over {both.sum()} jointly converged rings")
    for name in ("x0", "y0", "eps", "pa", "intens", "a3", "b3", "a4", "b4"):
        expected = getattr(reference, name)[both]
        delta = np.asarray(native[name])[both] - expected
        if name in ("x0", "y0"):
            delta -= 0.5
        elif name == "pa":
            delta = (delta + np.pi / 2) % np.pi - np.pi / 2
        elif name == "intens":
            delta /= expected
        if not np.isfinite(delta).all():
            raise RuntimeError(f"Non-finite difference in {name} on converged rings.")
        label = {"intens": "intens (relative)", "pa": "pa (rad)"}.get(name, name)
        print(f"    {label:18} {np.max(np.abs(delta)):.6g}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    load_source(Path.cwd(), ("fit_isophotes",), threads=1)
    import photutils

    print(f"Photutils {photutils.__version__}")
    for noise in (0.0, 0.001):
        compare(noise, args.repeats)


if __name__ == "__main__":
    main()
