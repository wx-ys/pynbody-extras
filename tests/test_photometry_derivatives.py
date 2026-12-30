"""Acceptance of the optional projected derivative against independent stencils."""

import numpy as np
import pytest

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import _fit, compare, fit, render


def setup():
    detector = ImageData(np.zeros((29, 31)), extent=(-15.5, 15.5, -14.5, 14.5))
    model = {
        "bulge": {"profile": "sersic", "re": 2.1, "n": 2.4, "q": 0.77, "pa": 12.0, "flux": 320.0},
        "disk": {"profile": "exponential", "h": 4.6, "q": 0.56, "pa": 43.0, "flux": 1330.0},
    }
    psf = gaussian_psf(fwhm=1.9)
    prediction = render(detector, model, psf=psf, background=2.0, order=8)
    observed = detector.with_data(prediction.data + np.random.default_rng(28).normal(0, 0.08, size=detector.shape))
    return observed, model, psf


@pytest.mark.parametrize("kind", ["plain", "periodic", "tied", "joint", "bound"])
def test_projection_tangent_includes_changing_amplitudes_and_nonzero_residual(kind, monkeypatch):
    from pynbodyext.imaging.photometry import _projection

    image, model, psf = setup()
    opts = {"sky": "plane", "shared_center": True, "psf": psf}
    mask = np.ones(image.shape, bool)
    mask[13, 8] = False
    if kind == "periodic":
        opts["noise_power"] = np.broadcast_to(
            1 + 0.35 * np.cos(2 * np.pi * np.fft.fftfreq(image.shape[1])), image.shape
        )
    if kind == "joint":
        image = {"r": image.with_data(2 * image.data), "i": image}
        opts.update(psf={"r": psf, "i": psf[:, 1:-1]}, variance={"r": 0.02, "i": 0.03})
    if kind == "tied":
        opts["ties"] = {"bulge.flux": "disk.flux", "bulge.q": "disk.q"}
    if kind == "bound":
        opts["bounds"] = {"bulge.flux": (1.0, 20.0)}
    captured = []
    solve = _fit.solve

    def intercept(problem, *args):
        captured.append(problem)
        return solve(problem, *args)

    monkeypatch.setattr(_fit, "solve", intercept)
    fit(image, model, backend="projected_jacobian", mask=mask, max_nfev=1, **opts)
    problem = captured[0]
    params = problem.params
    x = params.start.copy()
    actual = _projection.projected(problem, x)
    reference = []
    for i in np.flatnonzero(~params.linear):
        left, right = x.copy(), x.copy()
        left[i] -= 2.0e-6
        right[i] += 2.0e-6
        reference.append((problem.evaluate(right, project=True) - problem.evaluate(left, project=True)) / 4.0e-6)
    reference = np.column_stack(reference)
    errors = np.linalg.norm(reference - actual, axis=0) / np.maximum(1, np.linalg.norm(reference, axis=0))
    assert max(errors) < 3.0e-5


@pytest.mark.parametrize(
    "value, low, high, backward",
    [
        (-0.4, -1.0, 1.0, True),
        (0.4, -1.0, 1.0, False),
        (0.0, -1.0, 1.0, False),
        (-0.4, -0.4 - 1.0e-10, 1.0, False),
        (0.4, -1.0, 0.4 + 1.0e-10, True),
        (0.4, 0.4 - 5.0e-10, 0.4 + 1.0e-10, True),
    ],
)
def test_one_sided_steps_follow_solver_direction_within_bounds(value, low, high, backward):
    from types import SimpleNamespace

    from pynbodyext.imaging.photometry._projection import _pair

    p = SimpleNamespace(origin=[0.0], scale=[1.0], low=[low], high=[high])
    x = np.array([value])
    a, b = _pair(p, x, 0, central=False)
    assert low <= a < b <= high
    assert (a < value == b) if backward else (a == value < b)
    assert b - a == pytest.approx(min(np.sqrt(np.finfo(float).eps), max(high - value, value - low)), abs=1.0e-16)
    a, b = _pair(p, x, 0, central=True)
    assert low <= a < value < b <= high


def test_fast_fit_preserves_measurement_and_full_covariance():
    image, _, psf = setup()
    settings = {"variance": 0.08**2, "psf": psf, "sky": True, "aperture": np.indices(image.shape)[0] < 13}
    ref = fit(image, "bulge+disk", **settings)
    test = fit(image, "bulge+disk", backend="projected_jacobian", **settings)
    assert test.backend == "projected_jacobian" and ref.success and test.success
    assert test.rank == ref.rank and test.names == ref.names
    assert abs(compare(ref, test)["delta_score"]) < 1.0e-5
    assert test.params == pytest.approx(ref.params, rel=1.0e-4, abs=2.0e-5)
    np.testing.assert_allclose(test.covariance, ref.covariance, rtol=0.002, atol=1.0e-6)
    assert test.band.aperture_ratio_stderr == pytest.approx(ref.band.aperture_ratio_stderr, rel=2.0e-4)
    np.testing.assert_allclose(test.render().data, test.model.data, atol=3.0e-12)
    with pytest.raises(ValueError, match="projection"):
        fit(ImageData(np.ones((3, 3))), "point", backend="projected_jacobian", objective="poisson")


def test_projected_jacobian_signature_and_fixed_geometry():
    grid = Bin1D("x", -2, 2, 8) @ Bin1D("y", -2, 2, 8)
    source = grid["mass.sum"].image

    def key(method):
        return source.decompose("disk", backend=method).signature_key

    assert len({key(k) for k in ("projected", "projected_jacobian", "joint", "auto")}) == 4
    assert CalculatorBase.from_key(key("projected_jacobian")).signature_key == key("projected_jacobian")
    image, _, psf = setup()
    pinned = {"fixed": {"point.x0": 0.1, "point.y0": -0.5}, "psf": psf, "variance": 2.0}
    a = fit(image, "point", backend="projected_jacobian", **pinned)
    b = fit(image, "point", **pinned)
    assert a.params == pytest.approx(b.params)
    np.testing.assert_allclose(a.covariance, b.covariance, rtol=1.0e-9)


@pytest.mark.parametrize("shape", [(11, 9), (1, 9), (9, 1)])
def test_repeated_asymmetric_psf_application_preserves_linear_wings_and_support(shape):
    from scipy.signal import convolve2d

    from pynbodyext.imaging.image.psf import _positive_valid, _ValidFFT

    rng = np.random.default_rng(84)
    kernel = rng.random(shape)
    kernel[0, 0] = 0
    kernel /= kernel.sum()
    prepared = _ValidFFT(kernel, (62, 55))
    previous = prepared.transfer.copy()
    source = rng.uniform(size=prepared.shape)
    for _ in range(3):
        expected = convolve2d(source, kernel, mode="valid")
        actual = _positive_valid(source, kernel, prepared)
        np.testing.assert_allclose(actual, expected, atol=0, rtol=1.0e-12)
        assert (actual[expected == 0] == 0).all()
        source[30:, :] = 0
        source[:25, :] *= 1.0e-12
    source.fill(0)
    source[18, 7] = 2.0
    np.testing.assert_array_equal(_positive_valid(source, kernel, prepared), convolve2d(source, kernel, mode="valid"))
    np.testing.assert_array_equal(prepared.transfer, previous)
    with pytest.raises(ValueError, match="shape"):
        prepared(source[1:])


def test_rank_loss_uses_reprojected_difference(monkeypatch):
    from pynbodyext.imaging.photometry import _projection

    image, model, psf = setup()
    names = ["first", "second"]
    disks = dict.fromkeys(names, model["disk"])
    ties = {"second." + name: "first." + name for name in ("q", "h", "pa")}
    calls = []
    old = _projection._bounded_difference

    def trace(problem, x, residual):
        calls.append(1)
        return old(problem, x, residual)

    monkeypatch.setattr(_projection, "_bounded_difference", trace)
    result = fit(
        image, disks, variance=1.0, psf=psf, ties=ties, shared_center=True, backend="projected_jacobian", max_nfev=2
    )
    assert calls and result.rank < len(result.names)


@pytest.mark.parametrize("supersample", [1, 2])
def test_resolved_template_gradient_matches_full_and_projected_stencils(monkeypatch, supersample):
    from pynbodyext.imaging.photometry import _diagnostics, _projection
    from pynbodyext.imaging.photometry._grid import Grid

    # Nonzero off-centre, descending y, different PSFs, tied coordinates
    # and slopes exercise the physical and scaled derivative conventions.
    detector = ImageData(np.zeros((93, 101)), extent=(-9.5, 10.0, 9.0, -8.0))
    _, model, psf = setup()
    fixed = {"disk.x0": 0.2}
    for part in model.values():
        part.update(x0=0.2, y0=-0.31)
    options = {"psf": psf, "psf_oversample": supersample, "surface_brightness": True}
    expected = render(detector, model, **options)
    observed = expected.with_data(expected.data + np.random.default_rng(19).normal(0, 0.1, expected.shape))
    captured = []
    solve = _fit.solve

    def intercept(problem, *args):
        captured.append(problem)
        return solve(problem, *args)

    monkeypatch.setattr(_fit, "solve", intercept)
    fit(
        observed,
        model,
        backend="projected_jacobian",
        max_nfev=1,
        variance=0.01,
        sky="plane",
        fixed=fixed,
        ties={"bulge.q": "disk.q"},
        shared_center=True,
        **options,
    )
    problem = captured[0]
    params = problem.params
    x = params.start.copy()
    widths = []
    integral = Grid._integrate

    def count(grid, *args):
        widths.append(len(grid.x))
        return integral(grid, *args)

    monkeypatch.setattr(Grid, "_integrate", count)
    problem.evaluate(x, project=True)
    widths.clear()
    actual = _projection.projected(problem, x)
    full, aperture = _projection.full(problem, x)
    assert widths and max(widths) < 12
    problem.accelerated = False
    reference, areas = _diagnostics._jacobian(problem, x)
    relative = np.linalg.norm(reference - full, axis=0) / np.maximum(1.0e-7, np.linalg.norm(reference, axis=0))
    assert max(relative) < 3.0e-5
    np.testing.assert_allclose(areas[""], aperture[""], rtol=5.0e-5, atol=2.0e-7)
    projected = []
    for i in np.flatnonzero(~params.linear):
        left, right = x.copy(), x.copy()
        left[i] -= 1.0e-6
        right[i] += 1.0e-6
        projected.append((problem.evaluate(right, project=True) - problem.evaluate(left, project=True)) / 2.0e-6)
    ref = np.column_stack(projected)
    assert max(np.linalg.norm(actual - ref, axis=0) / np.maximum(1, np.linalg.norm(ref, axis=0))) < 5.0e-5
