"""Analytic and direct Fourier checks on periodic velocity fields."""

import numpy as np
import pytest
from pynbody.array import SimArray
from pynbody.units import UnitsException

from pynbodyext.properties.velocity_spectrum import velocity_spectrum


def test_orthogonal_waves_mean_and_closed_last_edge():
    size = (9, 7, 8)
    x, _, z = np.indices(size)
    v = np.zeros((*size, 3))
    v[..., 0] = 2 * np.sin(2 * np.pi * x / size[0]) + 10
    v[..., 1] = 4 * np.cos(4 * np.pi * z / size[2]) - 1
    box = SimArray(np.full(3, 2000 * np.pi), "pc")
    edges = SimArray([0, 0.0015, 0.002], "pc^-1")
    for subtract in [True, False]:
        out = velocity_spectrum(SimArray(v * 1e3, "m s^-1"), box, edges, subtract_mean=subtract)
        np.testing.assert_allclose(out["mean_velocity"].in_units("km s^-1"), [10, -1, 0], atol=1e-14)
        np.testing.assert_allclose(out["longitudinal_energy"].in_units("km^2 s^-2"), [1, 0], atol=1e-27)
        np.testing.assert_allclose(out["transverse_energy"], [0, 4], atol=1e-27)
        assert float(out["mean_energy"]) == pytest.approx(50.5)
        assert float(out["total_energy"]) == pytest.approx(5 + (0 if subtract else 50.5))
        assert float(out["excluded_energy"]) == pytest.approx(0, abs=1e-27)


def test_non_axis_aligned_modes_use_physical_wavenumbers():
    size = (8, 9, 7)
    grid = np.indices(size)
    phase = 2 * np.pi * (grid[0] / 8 + grid[1] / 9)
    # Physical wavevector (2, 1, 0), and its in-plane perpendicular.
    velocity = np.sin(phase)[..., None] * [2, 1, 0] + np.cos(phase)[..., None] * [2, -4, 0]
    out = velocity_spectrum(velocity, [np.pi, 2 * np.pi, 7], [2, 2.5])
    np.testing.assert_allclose(out["longitudinal_energy"], [1.25], rtol=1e-14)
    np.testing.assert_allclose(out["transverse_energy"], [5], rtol=1e-14)


@pytest.mark.parametrize("shape", [(5, 7, 9), (4, 8, 6), (5, 8, 7)])
def test_parseval_and_conjugate_count_on_random_fields(shape):
    rng = np.random.default_rng(4985)
    v = rng.normal(size=(*shape, 3))
    box = (2.0, 4.0, 3.0)
    edges = [0.0, 2.0, 4.0, 100.0]
    out = velocity_spectrum(v, box, edges)
    reference = 0.5 * np.sum(v.var(axis=(0, 1, 2)))
    assert np.sum(out["energy"]) == pytest.approx(reference, rel=5e-15)
    assert out["mode_count"].sum() == np.prod(shape) - 1
    count = np.prod(shape) - np.prod([n - int(n % 2 == 0) for n in shape])
    assert out["nyquist_mode_count"].sum() == count
    # Independent, full complex transform including both conjugates.
    f = np.fft.fftn(v, axes=(0, 1, 2)) / np.prod(shape)
    f[0, 0, 0] = 0
    k = np.meshgrid(*(2 * np.pi * np.fft.fftfreq(n, L / n) for n, L in zip(shape, box, strict=True)), indexing="ij")
    energy = 0.5 * np.sum(abs(f) ** 2, axis=-1)
    sums = np.histogram(np.linalg.norm(k, axis=0), bins=edges, weights=energy)[0]
    np.testing.assert_allclose(out["energy"], sums, rtol=1e-14)
    limited = velocity_spectrum(v, box, [2.0, 4.0])
    assert float(limited["excluded_energy"]) == pytest.approx(sums[0] + sums[2])


def test_nyquist_plane_sign_ambiguity_is_symmetric():
    i, j, _ = np.indices((4, 4, 5))
    v = ((-1.0) ** (i + j))[..., None] * [1.0, 1.0, 0.0]
    result = velocity_spectrum(v, 2 * np.pi, [0, 10])
    # Equal alias average of parallel and perpendicular sign choices.
    assert result["longitudinal_energy"][0] == pytest.approx(0.5)
    assert result["transverse_energy"][0] == pytest.approx(0.5)


def test_invalid_grids_and_physical_units():
    v = np.zeros((4, 4, 4, 3))
    for bad in [v[0], v[..., 0:2], v.astype(complex), v + np.inf, np.ma.array(v, mask=True)]:
        with pytest.raises(ValueError):
            velocity_spectrum(bad, 2, [0, 10])
    with pytest.raises(UnitsException):
        velocity_spectrum(SimArray(v, "K"), 2, [0, 10])
    for box, edges in [(0, [0, 1]), ([1, 2], [0, 1]), (2, [0, 0]), (2, [-1, 1])]:
        with pytest.raises(ValueError):
            velocity_spectrum(v, box, edges)
