"""Time RGB projections against separate scalar previews on a fixed orthographic camera.

Run from the checkout root with --gpu to include device uploads and readback.
Use --smoke --repeats 1 for a short correctness check.
"""

import argparse
import os
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter

from _comparison import load_source


def _compare(operations, repeats):
    import numpy as np

    reference = operations["separate"]()
    samples = {name: [] for name in operations}
    errors = {}
    for name, operation in operations.items():
        image = operation()
        if image.shape != reference.shape or not np.isfinite(image).all():
            raise ValueError(f"Invalid image in {name}.")
        if name in ("shared", "indexed"):
            np.testing.assert_allclose(image, reference, rtol=1e-12, atol=1e-14)
        relative = np.abs(image - reference).sum() / np.abs(reference).sum()
        peak = image.max() / reference.max() - 1
        errors[name] = relative, peak
    for _ in range(repeats):
        for name, operation in operations.items():
            start = perf_counter()
            operation()
            samples[name].append(1000 * (perf_counter() - start))
    for name, operation in operations.items():
        tracemalloc.start()
        try:
            operation()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        relative, peak = errors[name]
        print(
            f"{name:14} {median(samples[name]):9.2f} ms  traced {peak_bytes / 2**20:8.2f} MiB  "
            f"relative L1 {relative:10.4g}  peak change {peak:+.4g}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Choose a positive repeat count.")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "2"
    load_source(Path.cwd(), ())
    import numpy as np

    from pynbodyext import viz
    from pynbodyext.viz._particle_projection import project_rgb

    if args.gpu:
        import wgpu
        from wgpu.utils import get_default_device

        info = get_default_device().adapter.info
        print(f"wgpu {wgpu.__version__}  {info['device']}  {info['backend_type']}")
    n, nx, ny = (1024, 128, 80) if args.smoke else (16384, 256, 160)
    print(f"seed=20261224  detector={nx}x{ny}  particles={n}  threads=2  warm repeats={args.repeats}")
    rng = np.random.default_rng(20261224)
    cam = viz.Camera((0, 0, 0), (0, 0, 1), (8, 5), 4, (nx, ny))
    xyz = rng.uniform([-6, -4, -3], [6, 4, 3], size=(n, 3))
    rgb = rng.lognormal(size=xyz.shape)
    h = rng.uniform(0.5, 2, n) * 8 / nx
    h[::64] = rng.uniform(8, 22, len(h[::64])) * 8 / nx
    start = perf_counter()
    index = viz.SpatialIndex(xyz, support=2 * h)
    setup = 1000 * (perf_counter() - start)
    print(f"index {setup:.2f} ms  selected {len(index.camera(cam))}  wide kernels {len(h[::64])}")

    def separate():
        return np.stack([viz.particle_preview(cam, xyz, field, smooth=h) for field in rgb.T], axis=-1)

    def render(*, indexed=False, coarse=False, backend="numpy"):
        rows = index.camera(cam) if indexed else slice(None)
        return project_rgb(cam, xyz[rows], rgb[rows], h[rows], multiresolution=coarse, backend=backend)

    operations = {
        "separate": separate,
        "shared": render,
        "indexed": lambda: render(indexed=True),
        "coarse": lambda: render(coarse=True),
    }
    if args.gpu:
        operations["gpu"] = lambda: render(backend="gpu")
        operations["gpu-coarse"] = lambda: render(backend="gpu", coarse=True)
    _compare(operations, args.repeats)


if __name__ == "__main__":
    main()
