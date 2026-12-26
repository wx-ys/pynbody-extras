"""Compare native ellipse profiles with Photutils on clean and noisy exponential discs.

After building the native extension, run from the repository root with Python 3.11::

    uv run --no-sync --with photutils==3.0.0 python benchmarks/compare/fit_isophotes.py --repeats 3

Both public calls start with the same free geometry and sample the same radii.
Wall times include both aperture sums and uncertainty estimates. Compare
profiles and diagnostics on jointly converged rings.
"""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter

from _comparison import load_source

FIELDS = (
    "sma",
    "x0",
    "y0",
    "eps",
    "pa",
    "intens",
    "rms",
    "pix_stddev",
    "sarea",
    "tflux_e",
    "tflux_c",
    "npix_e",
    "npix_c",
    "grad",
    "a3",
    "b3",
    "a4",
    "b4",
    "int_err",
    "x0_err",
    "y0_err",
    "ellip_err",
    "pa_err",
    "grad_error",
    "grad_r_error",
    "a3_err",
    "b3_err",
    "a4_err",
    "b4_err",
)
REFERENCE_NAMES = {"grad_error": "gradient_err", "grad_r_error": "gradient_rel_err"}


def measure(call, repeats):
    """Exclude warm-up, image preparation and output comparisons from the median."""
    result = call()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        elapsed.append(1000 * (perf_counter() - start))
    return result, median(elapsed)


def projected_errors(angles, values, ring):
    """Independently project a linear least-squares covariance for ellipticity and PA."""
    import numpy as np

    basis = [fn(order * angles) for order in (1, 2) for fn in (np.sin, np.cos)]
    design = np.column_stack([np.ones_like(angles), *basis])
    inverse = np.linalg.pinv(design)
    residual = values - design @ (inverse @ values)
    errors = residual.std(ddof=5) * np.linalg.norm(inverse, axis=1)
    q = 1 - ring.eps
    scale = 2 * q / (ring.sma * abs(ring.grad))
    return scale * errors[4], scale * errors[3] / (1 - q * q)


def check_geometry_errors(profile, reference, pixels, both):
    """Separate differences in sampled values from differences in fitted covariance."""
    import numpy as np
    from scipy.ndimage import map_coordinates

    native, upstream = [], []
    for i in np.flatnonzero(both):
        ring = profile[i]
        x, y = ring.sampled_coordinates()
        angles = np.arctan2(y - ring.y0, x - ring.x0) - ring.pa
        values = map_coordinates(pixels, (y - 0.5, x - 0.5), order=1)
        native.append(projected_errors(angles, values, ring))
        ref = reference[int(i)]
        upstream.append(projected_errors(ref.sample.values[0], ref.sample.values[2], ref))

    print("  Maximum relative differences from an independent SVD on each fit's own samples")
    for index, field in enumerate(("ellip_err", "pa_err")):
        expected = np.asarray(native)[:, index]
        ref_expected = np.asarray(upstream)[:, index]
        measured = getattr(profile, field)[both]
        np.testing.assert_allclose(measured, expected, rtol=1e-8, atol=1e-15)
        print(
            f"    {field:16}  native={np.max(np.abs(measured / expected - 1)):.5g}"
            f"  Photutils={np.max(np.abs(getattr(reference, field)[both] / ref_expected - 1)):.5g}"
            f"  between SVD estimates={np.max(np.abs(expected / ref_expected - 1)):.5g}"
        )


def report_differences(profile, reference, both):
    """Compare ring data and uncertainties, accounting for detector origin and PA periodicity."""
    import numpy as np

    if not both.any():
        raise RuntimeError("No jointly converged rings to compare.")
    # Reversing the major-axis direction flips only the odd harmonics.
    odd_sign = np.where(np.cos(profile.pa[both] - reference.pa[both]) < 0, -1, 1)
    print(f"  Differences over {both.sum()} jointly converged rings (positions in pixels, angles in radians)")
    print(f"    {'field':16} {'median abs':>14} {'max abs':>14} {'max relative':>14}")
    for name in FIELDS:
        expected = getattr(reference, REFERENCE_NAMES.get(name, name))[both]
        if name in ("x0", "y0"):
            expected = expected + 0.5
        elif name in ("a3", "b3"):
            expected = expected * odd_sign
        delta = np.asarray(getattr(profile, name))[both] - expected
        if name == "pa":
            delta = (delta + np.pi / 2) % np.pi - np.pi / 2
        if not np.isfinite(delta).all():
            raise RuntimeError(f"Non-finite difference in {name} on converged rings.")
        absolute = np.abs(delta)
        # Harmonics can cross zero, and relative positions depend on the origin.
        relative = "-"
        if name in ("intens", "grad", "rms", "pix_stddev", "tflux_e", "tflux_c") or name.endswith(("_err", "_error")):
            if np.all(expected != 0):
                relative = f"{np.max(absolute / np.abs(expected)):.6g}"
        print(f"    {name:16} {np.median(absolute):14.6g} {absolute.max():14.6g} {relative:>14}")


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
    profile, native_ms = measure(lambda: image.fit_isophotes(radii, **native_seed, **options), repeats)
    np.testing.assert_allclose(profile.sma, radii, rtol=1e-13, atol=0.0)
    ref_ok = (reference.stop_code == 0) & reference.valid.astype(bool)
    native_ok = (profile.stop_code == 0) & profile.valid
    print(f"shape={pixels.shape} noise_sigma={noise:g} rings={len(radii)} repeats={repeats}")
    print(f"  Photutils {reference_ms:.3f} ms  converged={ref_ok.sum()}  iterations={int(reference.n_iter.sum())}")
    print(f"  native    {native_ms:.3f} ms  converged={native_ok.sum()}  iterations={profile.n_iter.sum()}")
    print(
        f"  time ratio={reference_ms / native_ms:.2f}x  stop codes differing={(profile.stop_code != reference.stop_code).sum()}"
    )
    both = ref_ok & native_ok
    report_differences(profile, reference, both)
    check_geometry_errors(profile, reference, pixels, both)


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
