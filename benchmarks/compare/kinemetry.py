"""Check projected moments and velocity rings on analytic data.

Run from the repository root with a compiled extension. To time projection
on another checkout use --source PATH --projection-only. A trusted local
MAGPI_kinematics checkout can be supplied with --reference-dir PATH. This
script never downloads the optional Python implementation or example data.
"""

import sys
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

from _comparison import load_source


def measure(label, call, repeats):
    result = call()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        times.append(1000 * (perf_counter() - start))
    print(f"{label:32s} {median(times):9.3f} ms")
    return result


def disc(x, y):
    import numpy as np

    pa = np.deg2rad(37.2)
    u, v = x * np.cos(pa) + y * np.sin(pa), y * np.cos(pa) - x * np.sin(pa)
    return 21 + 180 * u / np.sqrt(16 + u * u + (v / 0.62) ** 2)


def projection(n, repeats):
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext.calculate import Bin1D
    from pynbodyext.properties import ProjectedKinematics

    rng = np.random.default_rng(306)
    stars = pynbody.new(star=n)
    coords = rng.normal(size=(n, 3)) * (7, 5, 1)
    speeds = rng.normal(size=(n, 3)) * 25
    speeds[:, 2] += disc(coords[:, 0], coords[:, 1])
    stars["pos"] = SimArray(coords, "kpc")
    stars["vel"] = SimArray(speeds, "km s^-1")
    stars["mass"] = SimArray(rng.lognormal(size=n), "Msol")
    plane = Bin1D("x", -16, 16, 128) @ Bin1D("y", -16, 16, 128)
    job = ProjectedKinematics(plane, apertures=np.linspace(0.5, 15, 48), axis_ratio=0.65)
    maps = measure(f"project {n} stars, 48 apertures", lambda: job(stars), repeats)
    inside = np.all(np.abs(coords[:, :2]) <= 16, axis=1)
    assert maps["count"].sum() == inside.sum()
    mass = np.asarray(stars["mass"])[inside]
    velocity = speeds[inside, 2]
    total = np.nansum(maps["weight"] * np.asarray(maps["v_rms"]) ** 2)
    np.testing.assert_allclose(total, mass @ (velocity * velocity), rtol=1e-12)
    print(f"  included {inside.sum()}, outer lambda_R {maps['apertures']['lambda_r'][-1]:.9f}")


def comparison(directory, image, radii, repeats):
    # Optional external call. Tested with r-bagge/MAGPI_kinematics at 7bcba43.
    import numpy as np

    if not (directory / "kinemetry.py").is_file():
        raise FileNotFoundError("Supply the directory containing kinemetry.py and kin_mpfit.py.")
    sys.path.insert(0, str(directory.resolve()))
    from kinemetry import kinemetry

    def reference():
        return kinemetry(
            img=image,
            x0=(image.shape[1] - 1) / 2,
            y0=(image.shape[0] - 1) / 2,
            radius=radii.copy(),
            fixcen=True,
            npa=19,
            nq=9,
            ntrm=6,
            bmodel=False,
            plot=False,
            verbose=False,
        )

    fit = measure("external fixed-centre Python", reference, repeats)
    np.testing.assert_array_equal(fit.rad, radii)
    coeff = fit.cf
    pa = (fit.pa - 90 + 180 * (coeff[:, 2] < 0)) % 360
    k1 = np.hypot(coeff[:, 1], coeff[:, 2])
    return np.c_[pa, fit.q, coeff[:, 0], k1, np.hypot(coeff[:, 5], coeff[:, 6]) / k1]


def rings(repeats, directory):
    import numpy as np

    from pynbodyext.imaging.image import ImageData

    y, x = np.indices((121, 141)) - np.array([60, 70])[:, None, None]
    velocity = disc(x, y)
    image = ImageData(velocity, units="km s^-1")
    radii = np.arange(10.0, 53.0, 7)
    fit = measure("free PA and q, seven rings", lambda: image.kinemetry(radii), repeats)
    assert fit.valid.all()
    reference = np.broadcast_to([37.2, 0.62, 21, 0, 0], (len(radii), 5)).copy()
    reference[:, 3] = 180 * radii / np.hypot(4, radii)
    actual = np.c_[fit.pa_deg, fit.q, fit.a0, fit.k1, fit.k5_over_k1]
    print("  peak absolute differences for PA (deg), q, A0, k1 (km/s) and k5/k1")
    peak = np.max(np.abs(actual - reference), axis=0)
    print("  analytic", peak)
    assert np.all(peak < [0.02, 0.004, 1e-8, 0.5, 0.0002])
    for name, settings in (
        ("fixed geometry", {"pa_deg": 37.2, "q": 0.62}),
        ("masked", {"mask": x * x + (y - 25) ** 2 > 81}),
        ("weighted", {"error": 0.8 + 0.003 * x + 0.002 * y}),
    ):
        profile = measure(name, partial(image.kinemetry, radii, **settings), repeats)
        assert profile.valid.all()
        np.testing.assert_allclose(profile.pa_deg, 37.2, atol=0.1)
    if directory is not None:
        external = comparison(directory, velocity, radii, repeats)
        print("  external", np.max(np.abs(actual - external), axis=0))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--reference-dir", type=Path, help="Directory with the trusted optional MAGPI implementation.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--particles", type=int, default=500000)
    parser.add_argument("--projection-only", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.repeats, args.particles) < 1:
        parser.error("Threads, repeats and particles must be positive.")
    load_source(args.source, ("projected_moments", "kinematic_apertures", "kinemetry"), threads=args.threads)
    print(f"OpenMP limit {args.threads}, median of {args.repeats} warm calls")
    projection(args.particles, args.repeats)
    if not args.projection_only:
        rings(args.repeats, args.reference_dir)


if __name__ == "__main__":
    main()
