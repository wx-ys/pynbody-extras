"""Compare separate AGORA maps and RGB against one shared camera traversal."""

import gc
import os
import tracemalloc
from argparse import ArgumentParser
from contextlib import ExitStack
from math import prod
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from _comparison import load_source


def workloads(snapshot, width):
    """Prepare both measured volumes and compute velocity along the fixed inclined sightline."""
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from examples.evolve_volume import fixed_camera
    from examples.render_volume import velocity_transfer
    from pynbodyext import viz
    from pynbodyext.calculate import Bin1D, Bin3D

    camera = fixed_camera(snapshot, width)
    sim = pynbody.load(str(snapshot))
    sim.physical_units()
    gas = sim.gas
    gas["vlos"] = SimArray(np.asarray(gas["vel"].in_units("km s^-1"), dtype=float) @ camera.normal, "km s^-1")
    request = (
        viz.view(camera)
        .integral("density", name="column")
        .mean("density", name="density_mean")
        .mean("vlos", weight="density", name="velocity")
        .coverage("vlos", name="finite")
        .render(velocity_transfer(0.45))
    )
    axes = [Bin1D(k, edges=np.linspace(c - 18, c + 18, 97)) for k, c in zip("xyz", camera.center, strict=True)]
    cube = Bin3D(*axes)(gas)
    density = cube.queries.deposit("mass", method="cic").density
    velocity = cube.queries.deposit("vlos", method="cic", weight_field="mass").values
    yield "CIC 96³", viz.scene({"density": cube[density], "vlos": cube[velocity]}), request
    mesh = viz.VoronoiVolume(gas["pos"], density=gas["rho"], vlos=gas["vlos"])
    yield "Voronoi", viz.scene(mesh), request


def separate(scene, request):
    """Repeat the pre-sharing observation workflow, including the same result packaging."""
    from pynbodyext import viz

    images = {
        name: scene.project(request.camera, statistic=stat, field=field, weight_field=weight)
        for name, stat, field, weight in request.projections
    }
    frame = scene.render(request.camera, request.transfer)
    return viz.Observation(
        images=images,
        projections=request.projections,
        geometry="cartesian" if isinstance(scene.source, viz.VolumeData) else "voronoi",
        camera=request.camera.to_dict(),
        transfer=request.transfer.to_dict(),
        bands=frame.multiband(request.bands),
        transmittance=frame.transmittance,
        coverage=frame.coverage,
    )


def verify(result, reference):
    """Check every numerical map, image orientation and mask before accepting a timing."""
    import numpy as np

    maximum = 0.0
    if result.images.keys() != reference.images.keys() or result.bands.bands != reference.bands.bands:
        raise ValueError("Observation outputs changed.")
    for key, expected in reference.images.items():
        actual = result.images[key]
        for attr in ("units", "label", "x_units", "y_units", "x_label", "y_label", "x_edges", "y_edges"):
            np.testing.assert_equal(getattr(actual, attr), getattr(expected, attr), err_msg=f"{key}.{attr}")
        if not np.isfinite(expected.data).any():
            raise ValueError(f"All values are missing from the AGORA {key} map.")
        np.testing.assert_allclose(actual.data, expected.data, rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=key)
        maximum = max(maximum, float(np.nanmax(np.abs(actual.data - expected.data))))
    frame, truth = result.to_frame(), reference.to_frame()
    for key in ("rgb", "transmittance", "coverage"):
        actual, expected = getattr(frame, key), getattr(truth, key)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=False, err_msg=key)
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
    return maximum


def warmup(call):
    """Count rays passed to the traversal routines and the native aggregate during an untimed call."""
    from pynbodyext import _native, viz

    counts = {"traced": 0, "reduced": 0}
    with ExitStack() as stack:

        def probe(owner, name, position, counter):
            function = getattr(owner, name)

            def measured(*args, **kwargs):
                result = function(*args, **kwargs)
                if result is None:
                    raise RuntimeError(f"{name} declined the benchmark input")
                counts[counter] += len(args[position])
                return result

            stack.enter_context(patch.object(owner, name, measured))

        probe(viz.VoronoiVolume, "_trace", 1, "traced")
        probe(_native, "grid_projection", 6, "traced")
        probe(_native, "grid_segments", 4, "traced")
        if hasattr(_native, "observation_moments"):
            probe(_native, "observation_moments", 3, "reduced")
        result = call()
    return result, counts


def peak(call):
    """Record a separate traced peak. Untracked C++ allocations are excluded."""
    gc.collect()
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()


def measure(label, scene, request, repeats):
    """Warm both paths, check native traversal, then alternate timed pairs."""

    def original():
        return separate(scene, request)

    def combined():
        return scene.observe(request)

    reference, before = warmup(original)
    result, after = warmup(combined)
    error = verify(result, reference)
    pixels = prod(request.camera.resolution)
    print(f"{label:10} {pixels} pixels  separate {before}  shared {after}", flush=True)
    if before["traced"] != pixels * (len(request.projections) + 1) or after != {"traced": pixels, "reduced": pixels}:
        raise RuntimeError("Expected one native traversal and reduction per pixel. Check the current build.")
    del result
    timings = {original: [], combined: []}
    for i in range(repeats):
        for call in (original, combined) if i % 2 == 0 else (combined, original):
            start = perf_counter()
            result = call()
            timings[call].append((perf_counter() - start) * 1000)
            error = max(error, verify(result, reference))
            del result
    a, b = median(timings[original]), median(timings[combined])
    print(
        f"{label:10} separate {a:.3f} ms  shared {b:.3f} ms  {a / b:.2f}x  "
        f"traced peaks {peak(original):.2f} / {peak(combined):.2f} MiB  max abs {error:.3e}",
        flush=True,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("testdata/arepo/agora_100.hdf5"))
    parser.add_argument("--threads", type=int, default=4, help="Requested OpenMP threads.")
    parser.add_argument("--repeats", type=int, default=5, help="Timed runs per path and workload.")
    parser.add_argument("--width", type=int, default=96, help="Pixel width of the inclined camera.")
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1 or args.width < 2:
        parser.error("Use positive threads and repeats and at least two pixels across.")
    if not args.snapshot.is_file():
        parser.error("Prepare AGORA with make test-data or supply --snapshot PATH")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    load_source(Path.cwd(), ("grid_projection", "grid_segments", "VoronoiIndex", "observation_moments"))
    print(f"{args.snapshot}  OMP_NUM_THREADS={args.threads}  repeats={args.repeats}", flush=True)
    for label, scene, request in workloads(args.snapshot, args.width):
        measure(label, scene, request, args.repeats)


if __name__ == "__main__":
    main()
