"""Time photometric inference stages and compare their numerical results to a checkout."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from _comparison import load_source, timer
from photometric_decomposition import scene


def mock(size, joint, *, centred):
    from pynbodyext.imaging.image import gaussian_psf
    from pynbodyext.imaging.photometry import render

    detector, source = scene(size)
    if not centred:
        for component in source.values():
            component.update(x0=0.23 * 32 / size, y0=-0.17 * 32 / size)
    psf = gaussian_psf(fwhm=2.2)
    image = render(detector, source, psf=psf, order=8)
    if joint:
        second = gaussian_psf(fwhm=3.2)
        red = render(detector, source, psf=second, order=8)
        image = {"g": image, "r": red.with_data(1.3 * red.data)}
        psf = {"g": psf, "r": second}

    return image, psf


def scenario(size, joint, backend, repeats, centred):
    import numpy as np

    from pynbodyext.imaging.photometry import _diagnostics, _fit, _solve, fit, recover
    from pynbodyext.imaging.photometry._model import by_band, geometry

    image, psf = mock(size, joint, centred=centred)
    model = "bulge+disk"
    settings = {"psf": psf, "variance": 0.04, "backend": backend}
    state = {}

    def capture(problem, *args):
        solution = _solve.solve(problem, *args)
        state.update(problem=problem, solution=solution, args=args)
        return solution

    # Capture one real fitted configuration, without reproducing parameter setup.
    with patch.object(_fit, "solve", capture):
        best = fit(image, model, **settings)
    assert best.success and all(abs(b.ratios["B/T"] - 0.25) < 0.005 for b in best.bands.values())
    problem, solution = state["problem"], state["solution"]
    values = problem.params.expand(solution.x)

    def templates():
        return [
            (part.template(grid, geometry(part, values)), group)
            for part in problem.parts
            for grid, group in problem.detectors
        ]

    def convolve(components):
        return [grid.observe(source) for source, group in components for grid in group.values()]

    def estimate():
        return _solve.solve(problem, *state["args"])

    def jacobian():
        return _diagnostics._jacobian(problem, solution.x)

    def uncertainty():
        return _diagnostics._uncertainty(problem, solution, [])

    def linear():
        return [_solve._bounded(*inputs) for inputs in systems]

    def draw():
        # Keep noise per pixel proportional to the fixed-area pixel flux.
        options = {**settings, "variance": 0.04 * (64 / size) ** 4}
        return next(recover(image, {"model": model}, seed=42, **options))["model"]

    systems = []
    for band in problem.bands:
        columns = problem.basis(band, values)
        names = [by_band(part.name + ".flux", band.name) for part in problem.parts]
        idx = [problem.index[name] for name in names]
        data = np.column_stack([columns[k][band.valid] for k in names]) * problem.params.scale[idx]
        target = band.data - band.background[band.valid]
        systems.append(
            (data / band.sigma[:, None], target / band.sigma, problem.params.low[idx], problem.params.high[idx])
        )

    costs = {}
    measure = timer(costs, repeats)
    sources = measure("templates", templates)
    response = measure("convolution", partial(convolve, sources))
    del sources
    amplitudes = measure("linear", linear)
    derivatives = measure("jacobian", jacobian)
    cov = measure("uncertainty", uncertainty)
    rerun = measure("optimizer", estimate)
    result = measure("fit", lambda: fit(image, model, **settings))
    recovered = measure("recovery", draw)
    assert recovered.success and rerun.success and result.success
    np.testing.assert_allclose(rerun.score, best.score, rtol=1e-6, atol=1e-9)
    outputs = {
        "response": np.stack(response),
        "flux": np.array(amplitudes),
        "model": np.stack([b.model.data for b in result.bands.values()]),
        "parameters": np.array(list(result.params.values())),
        "covariance": cov[0]["covariance"],
        "scores": np.array([result.score, recovered.score]),
        "recovered": np.array(list(recovered.params.values())),
        "column_norms": np.linalg.norm(derivatives[0], axis=0),
        "rank": np.array([result.rank, recovered.rank]),
    }
    assert result.names[:2] == ("bulge.x0", "bulge.y0") and tuple(result.params)[:2] == result.names[:2]
    print("nfev", result.trials[result.best]["nfev"], "scores", outputs["scores"], "rank", outputs["rank"], flush=True)
    return costs, outputs


def centred_covariance(outputs, baseline):
    """Identify the 180 degree inversion of a strictly symmetric test scene.

    Two minima at opposite sub-pixel phases can differ in the sign of the
    centre cross terms. Require the raw maps and parameters to pass as well.
    Never rotate a noisy realization, a general fit or the paired benchmark.
    """
    import numpy as np

    old, new = baseline["parameters"][:2], outputs["parameters"][:2]
    cov = outputs["covariance"]
    if old @ new >= 0:
        return cov
    print("centred inversion, offsets", old, new)
    assert np.max(np.abs([old, new])) < 1.0e-4 * 32 / outputs["model"].shape[-1]
    for key in ("response", "model"):
        np.testing.assert_allclose(outputs[key][:, ::-1, ::-1], baseline[key], rtol=0.0002, atol=2.0e-6)
    signs = np.ones(len(cov))
    signs[:2] = -1
    return cov * np.outer(signs, signs)


def compare_reference(path, costs, outputs, *, centred=False):
    import numpy as np

    with np.load(path, allow_pickle=False) as baseline:
        for field, array in outputs.items():
            old = baseline[field]
            relative = np.linalg.norm(array - old) / max(np.linalg.norm(old), 1.0e-15)
            print(field, "relative norm error", relative)
            if field == "rank":
                np.testing.assert_array_equal(array, old)
            else:
                tolerance = 0.002 if field == "covariance" else 0.0002
                checked = centred_covariance(outputs, baseline) if centred and field == "covariance" else array
                np.testing.assert_allclose(checked, old, rtol=tolerance, atol=2.0e-6)
        for key, value in costs.items():
            if key.startswith("ms_"):
                ratio = np.median(baseline[key]) / np.median(value)
                print(f"{key[3:]} speedup {ratio:.3f}x", flush=True)


def paired(size, joint, repeats, backend):
    """Alternate the order in a single process to reduce host load drift."""
    import numpy as np

    from pynbodyext.imaging.photometry import fit

    image, psf = mock(size, joint, centred=False)
    methods = ("projected", backend)
    results = {}
    times = {name: [] for name in methods}
    for i in range(repeats + 1):
        for name in methods if i % 2 else methods[::-1]:
            start = perf_counter()
            result = fit(image, "bulge+disk", psf=psf, variance=0.04, backend=name)
            elapsed = 1000 * (perf_counter() - start)
            if i:
                times[name].append(elapsed)
            assert result.success
            results[name] = result
        ref, test = results["projected"], results[backend]
        assert ref.names == test.names and ref.rank == test.rank
        for label, band in ref.bands.items():
            np.testing.assert_allclose(band.model.data, test.bands[label].model.data, rtol=2.0e-4, atol=2.0e-6)
        np.testing.assert_allclose(test.covariance, ref.covariance, rtol=0.002, atol=2.0e-6)
        np.testing.assert_allclose(list(test.params.values()), list(ref.params.values()), rtol=2.0e-4, atol=2.0e-6)
        np.testing.assert_allclose(test.score, ref.score, rtol=2.0e-4, atol=2.0e-9)
        if i:
            print(i, "ms", {key: round(value[-1], 3) for key, value in times.items()}, flush=True)
    ratios = np.array(times["projected"]) / times[backend]
    print("paired speedup, median and range", np.median(ratios), ratios.min(), ratios.max(), flush=True)
    return dict(times, ratios=ratios.tolist())


def workers(size, counts, backend, repeats):
    """Measure ordered independent draws under a single thread per BLAS call."""
    from pynbodyext.imaging.photometry import calibrate

    image, psf = mock(size, False, centred=False)
    _, source = scene(size)
    models = {"null": "disk", "both": "bulge+disk"}
    fixed = {
        f"{k}.{field}": value
        for k, spec in source.items()
        for field, value in spec.items()
        if field not in ("profile", "flux")
    }
    fixed["disk.x0"] = 0.23 * 32 / size
    fixed["disk.y0"] = -0.17 * 32 / size
    options = {
        "null": {"fixed": {k: v for k, v in fixed.items() if k.startswith("disk.")}},
        "both": {"fixed": fixed, "shared_center": True},
    }
    call = partial(
        calibrate,
        image,
        models,
        options=options,
        psf=psf,
        backend=backend,
        seed=134,
        train=19,
        draws=12,
        alternative=image,
        variance=0.04 * (64 / size) ** 4,
    )
    measure = timer({}, repeats)
    reference = None
    for count in counts:
        result = measure(f"{count} workers", partial(call, workers=count))
        sample = (result.training, result.null, result.alternative, result.observed)
        if reference is None:
            reference = sample
        else:
            assert reference == sample
    print("Identical ordered results", counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--sizes", type=int, nargs="*", default=[64, 128, 256, 512])
    parser.add_argument("--joint", type=int, nargs="*", default=[128])
    parser.add_argument("--backend", default="projected")
    parser.add_argument("--workers", nargs="+", type=int, help="Instead compare worker counts on single-band refits.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--centred", action="store_true", help="Use the symmetric pixel-corner stress case.")
    parser.add_argument("--paired", action="store_true", help="Time alternating full fits against projected.")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(s < 32 for s in args.sizes + args.joint):
        parser.error("Use positive repeats and at least 32 pixels per side.")
    if args.paired and (args.backend == "projected" or args.compare or args.centred):
        parser.error("For paired runs choose an alternative backend and omit --compare and --centred.")
    load_source(args.source, (), threads=1)
    import numpy as np

    if args.workers:
        if args.paired or args.centred or args.compare or args.save or min(args.workers) < 1 or not args.sizes:
            parser.error("Use --workers with positive counts, --sizes, --repeats and --backend only.")
        for size in args.sizes:
            print("Fixed geometry", size, args.backend, flush=True)
            workers(size, args.workers, args.backend, args.repeats)
        return
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    for joint, sizes in [(False, args.sizes), (True, args.joint)]:
        for size in sizes:
            label = ("joint" if joint else "single") + str(size)
            print(label, args.backend, flush=True)
            if args.paired:
                comparisons = paired(size, joint, args.repeats, args.backend)
                if args.save:
                    (args.save / f"{label}.paired.json").write_text(json.dumps(comparisons, indent=2), encoding="utf8")
                continue
            costs, outputs = scenario(size, joint, args.backend, args.repeats, args.centred)
            if args.save:
                np.savez(args.save / f"{label}.npz", **costs, **outputs)
                stats = {k: float(np.median(v)) for k, v in costs.items()}
                (args.save / f"{label}.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
            if args.compare:
                compare_reference(args.compare / f"{label}.npz", costs, outputs, centred=args.centred)


if __name__ == "__main__":
    main()
