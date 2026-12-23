"""Compare warm NumPy and WebGPU previews, including transfers and device readback.

Run from the checkout root with the gpu extra installed. Use --smoke --repeats 1
to check all five paths on a small detector without measuring the full workload.
"""

import argparse
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from _comparison import load_source


def measure(label, repeats, operation, *args, **kwargs):
    """Compare the untimed warm-up images, then interleave both backends."""
    import numpy as np

    reference = operation(*args, backend="numpy", **kwargs)
    device = operation(*args, backend="gpu", **kwargs)
    if device.shape != reference.shape or not np.isfinite(device).all() or not np.isfinite(reference).all():
        raise ValueError(f"Invalid preview output for {label}.")
    diff = np.abs(np.asarray(device, dtype=float) - reference)
    norm = np.abs(reference).sum()
    relative = diff.sum() / norm if norm else (np.inf if diff.any() else 0.0)
    samples = {"numpy": [], "gpu": []}
    for _ in range(repeats):
        for backend in samples:
            start = perf_counter()
            operation(*args, backend=backend, **kwargs)
            samples[backend].append((perf_counter() - start) * 1000)
    cpu_ms, gpu_ms = map(median, samples.values())
    print(
        f"{label:16} NumPy {cpu_ms:9.3f} ms  GPU {gpu_ms:9.3f} ms  {cpu_ms / gpu_ms:6.2f}x  "
        f"relative L1 {relative:.6g}  max absolute {diff.max():.6g}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use 4,096 and 1,024 particles at 128 by 64 pixels.")
    parser.add_argument("--repeats", type=int, default=5, help="Timed pairs after one warm-up per backend.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Choose a positive repeat count.")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "2"
    load_source(Path.cwd(), ())
    import numpy as np

    try:
        import wgpu
        from wgpu.utils import get_default_device
    except ImportError:
        parser.error("Install the gpu extra to benchmark WebGPU.")

    from pynbodyext import viz

    info = get_default_device().adapter.info
    print(f"wgpu {wgpu.__version__}  {info['device']}  {info['backend_type']}  {info['adapter_type']}")
    n, subset, nx, ny = (4096, 1024, 128, 64) if args.smoke else (1_000_000, 50_000, 1024, 512)
    print(f"seed=466  detector={nx}x{ny}  threads=2  timed_pairs={args.repeats}  warm interleaved medians")
    rng = np.random.default_rng(466)
    cam = viz.Camera((1e5,) * 3, (1, -2, 3), (2, 1), 2, (nx, ny))
    pos = cam.center + rng.normal(0, 0.34, (n, 3))
    mass = rng.lognormal(size=n)
    depth = viz.ImageData(rng.normal(size=(ny, nx)))
    frame = viz.RenderResult(cam, rng.normal(size=(ny, nx, 3)), np.ones((ny, nx)), np.ones((ny, nx)))
    smooth = rng.uniform(0.002, 0.006, subset)
    measure(f"NGP {n}", args.repeats, viz.particle_preview, cam, pos, mass)
    measure(f"NGP {subset}", args.repeats, viz.particle_preview, cam, pos[:subset], mass[:subset])
    measure(f"SPH {subset}", args.repeats, viz.particle_preview, cam, pos[:subset], mass[:subset], smooth=smooth)
    measure("Surface shading", args.repeats, viz.surface_rgb, depth)
    measure("Linear HDR", args.repeats, viz.hdr_rgb, frame)


if __name__ == "__main__":
    main()
