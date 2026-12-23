"""Compare AGORA volume projections and renders with five optional kernels on and off."""

import os
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from _comparison import load_source

KERNELS = ("volume_midpoints", "gradient_sample", "gradient_moments", "stellar_light", "volume_coefficients")


def workloads(snapshot):
    """Prepare the views outside the measurements, keeping the original cell traversal."""
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from examples.evolve_volume import fixed_camera, transfer_function
    from examples.render_stellar_dust import KAPPA, load_population_scene
    from examples.render_volume import build_scene, velocity_transfer
    from pynbodyext.imaging.volume import StellarLayer, TransferFunction, VoronoiVolume

    grid, aligned, _ = build_scene(snapshot, resolution=(96, 64, 48))
    velocity = velocity_transfer(0.45)
    yield "Cartesian velocity", lambda: grid.render(aligned, velocity)

    camera = fixed_camera(snapshot, 96)
    sim = pynbody.load(str(snapshot))
    sim.physical_units()
    vlos = np.asarray(sim.gas["vel"].in_units("km s^-1"), dtype=float) @ camera.normal
    gas = VoronoiVolume(sim.gas["pos"], rho=sim.gas["rho"], vlos=SimArray(vlos, "km s^-1"))
    gas = gas.with_gradients("rho", "vlos", neighbors=12)
    stars = StellarLayer.from_stars(sim.s, reference="1e4 Msol", color="#ffca80", strength=2.4)
    grey = transfer_function()
    yield (
        "Weighted velocity",
        lambda: gas.project(camera, field="vlos", statistic="mean", weight_field="rho", batch_size=512),
    )
    yield "Grey gas and stars", lambda: gas.render(camera, grey, stars=stars, batch_size=512)

    scene, _ = load_population_scene(snapshot)
    dust = TransferFunction().dust("rho", metallicity_field="metals", dust_to_metals=0.3, kappa=KAPPA)
    yield "Conservative RGB dust", lambda: scene.render(camera, dust, batch_size=512)


def compare(result, reference):
    """Check the complete linear frame, or the weighted velocity map in km/s."""
    import numpy as np

    from pynbodyext.plot.image import ImageData

    if isinstance(reference, ImageData):
        for image in (result, reference):
            np.testing.assert_allclose(image.units.ratio("km s^-1"), 1)
        fields = ("data",)
    else:
        fields = ("rgb", "transmittance", "coverage")
    maximum = 0.0
    for name in fields:
        actual, expected = getattr(result, name), getattr(reference, name)
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(f"Nonfinite AGORA {name}")
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, err_msg=name)
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
    return maximum


def measure(name, call, repeats):
    """Probe successful dispatch during warmup and alternate the order of timed pairs."""
    from pynbodyext.imaging.volume import transfer

    lookup = transfer._volume_kernel
    used = set()

    def baseline(key):
        return None if key in KERNELS else lookup(key)

    def probe(key):
        function = lookup(key)
        if key not in KERNELS:
            return function

        def record(*args, **kwargs):
            result = function(*args, **kwargs)
            if result is not None:
                used.add(key)
            return result

        return record

    with patch.object(transfer, "_volume_kernel", baseline):
        reference = call()
    with patch.object(transfer, "_volume_kernel", probe):
        error = compare(call(), reference)
    timings = {baseline: [], lookup: []}
    for i in range(repeats):
        for mode in (lookup, baseline) if i % 2 else (baseline, lookup):
            with patch.object(transfer, "_volume_kernel", mode):
                start = perf_counter()
                result = call()
                timings[mode].append((perf_counter() - start) * 1000)
            error = max(error, compare(result, reference))
            del result
    before, after = median(timings[baseline]), median(timings[lookup])
    print(
        f"{name:22} off {before:8.2f} ms  on {after:8.2f} ms  {before / after:5.2f}x  "
        f"max abs {error:.3e}  {', '.join(sorted(used))}",
        flush=True,
    )
    return used


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("testdata/arepo/agora_100.hdf5"))
    parser.add_argument("--threads", type=int, default=4, help="Requested OpenMP threads.")
    parser.add_argument("--repeats", type=int, default=4, help="Timed runs per path and workload.")
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1:
        parser.error("threads and repeats must be positive")
    if not args.snapshot.is_file():
        parser.error("Prepare AGORA with make test-data or supply --snapshot PATH")

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    required = (*KERNELS, "volume_composite", "VoronoiIndex")
    load_source(Path.cwd(), required)
    from pynbodyext.imaging.volume import transfer

    if any(transfer._volume_kernel(key) is None for key in required):
        parser.error("Rebuild pynbodyext-core with the current volume kernels")
    print(f"{args.snapshot}  OMP_NUM_THREADS={args.threads}  repeats={args.repeats}", flush=True)
    remaining = set(KERNELS)
    for name, call in workloads(args.snapshot):
        remaining -= measure(name, call, args.repeats)
    if remaining:
        raise RuntimeError(f"No successful native calls during warmup for {sorted(remaining)}")


if __name__ == "__main__":
    main()
