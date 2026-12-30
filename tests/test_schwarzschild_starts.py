"""Launch surfaces, symmetry and exact particle provenance."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.analysis.orbits import integrate_orbit
from pynbodyext.analysis.potential import fit_potential
from pynbodyext.analysis.schwarzschild.starts import orbit_starts, start_space
from pynbodyext.kernels.orbit_units import KPC_PER_MYR


def figure(q):
    force = -q * np.array([90, 105, 128]) ** 2
    return -0.5 * (q * force).sum(axis=1), force


@pytest.mark.parametrize("speed", [0, 32, -27])
def test_launch_invariants_and_signed_inertial_lz(speed):
    options = dict(pattern_speed=speed, start=133.2, phase=-0.7)
    ref = np.array([12500, 16500, 18320])
    lz = np.array([-60, 0, 45])
    starts = start_space(figure, [1, 0, 0.1], ref, lz=lz, angle=np.pi / 2, **options)
    track = integrate_orbit(figure, starts.position, starts.velocity, dt=0.1, steps=200, method="yoshida4", **options)
    np.testing.assert_allclose(track.jacobi[0], ref)
    np.testing.assert_allclose(track.angular_momentum[0, :, 2], lz, atol=1e-12)
    np.testing.assert_allclose(track.max_relative_error, 0, atol=2e-7)
    x, v = track.in_frame()
    np.testing.assert_allclose(x[0], [[1, 0, 0.1]] * 3, atol=1e-12)
    np.testing.assert_allclose(v[0, :, 1], lz - speed, atol=1e-12)
    np.testing.assert_allclose(v[0, :, 0], 0, atol=1e-12)
    assert np.all(v[0, :, 2] > 0)
    assert starts.settings["rotation"] == (speed, -0.7, 133.2)


def test_bundles_dither_preserves_jacobi_and_input_sites():
    q = SimArray([[1000, 0, 0], [0, 500, 0]], "pc")
    opts = dict(
        pattern_speed=25,
        dither=7,
        seed=8,
        jitter="10 pc",
        direction=[0, 1, 0],
        tags={"age": SimArray([4000, 800], "Myr")},
    )
    s = start_space(figure, q, 25000, **opts)
    same = start_space(figure, q, 25000, **opts)
    np.testing.assert_array_equal(s.position, same.position)
    np.testing.assert_array_equal(s.parent, np.repeat([0, 1], 7))
    np.testing.assert_allclose(s.tags["age"], np.repeat([4, 0.8], 7))
    assert np.all(np.abs(np.asarray(s.position) - q.in_units("kpc")[s.parent]) <= 0.01)
    t = integrate_orbit(figure, s.position, s.velocity, dt=0.1, steps=2, pattern_speed=25)
    np.testing.assert_allclose(t.jacobi[0], 25000)
    assert not np.allclose(start_space(figure, q, 25000, **(opts | {"seed": 11})).position, s.position)


def test_axisymmetry_verified_and_never_reverses_stream():
    pos = [[1, 0.3, -0.1]]
    sphere = fit_potential(pos, [1e9], nmax=0, lmax=0)
    axis = fit_potential(pos, [1e9], nmax=0, lmax=2, symmetry="axisymmetric")
    for p in sphere, axis:
        s = start_space(p, [1, 0, 0], 1e4, lz=-20, azimuths=8, start=5, phase=0.2)
        np.testing.assert_allclose(np.cross(s.position, s.velocity)[:, 2], -20)
        np.testing.assert_allclose(np.asarray(s.position).mean(axis=0), 0, atol=1e-14)
        assert len(s.parent) == 8
    for p in figure, fit_potential(pos, [1e9], nmax=0, lmax=2, symmetry="triaxial"):
        with pytest.raises(ValueError, match="axisymmetric"):
            start_space(p, [1, 0, 0], 1e4, azimuths=8)
    with pytest.raises(ValueError, match="Forbidden"):
        start_space(figure, [1, 0, 0], 4100, lz=200)
    with pytest.raises(ValueError, match="positive cylindrical"):
        start_space(figure, [0, 0, 1], 1e4, lz=0)


def test_snapshot_units_unique_ids_repeats_and_source_detachment():
    sim = pynbody.new(star=4)
    sim.properties.update(a=0.5, h=0.7)
    sim["pos"] = SimArray(np.arange(12).reshape(4, 3), "kpc a")
    sim["vel"] = SimArray(np.arange(12).reshape(4, 3) * 1000, "m s^-1")
    ids = 2**63 + np.arange(4, dtype=np.uint64)
    sim.star["iord"] = ids
    s = orbit_starts(sim.star, count=40, replace=True, seed=11)
    np.testing.assert_array_equal(s.ids, ids[s.parent])
    np.testing.assert_array_equal(s.velocity, np.arange(12).reshape(4, 3)[s.parent])
    sim["pos"][:] = 7
    np.testing.assert_array_equal(s.position, 0.5 * np.arange(12).reshape(4, 3)[s.parent])
    assert np.unique(s.duplicate_of).size == 4
    with pytest.raises(ValueError, match="Duplicate"):
        orbit_starts(sim.star, count=40, replace=True, duplicates="error")
    with pytest.raises(ValueError, match="units"):
        orbit_starts(pynbody.new(star=2), id_field=None)
    with pytest.raises(ValueError):
        orbit_starts([[1, 0, 0]] * 2, [[0, 1, 0]] * 2, ids=[3.1, 4])


def test_figure_start_at_nonzero_epoch():
    p = start_space(figure, [1, 0, 0], 9000, direction=[1, 0, 0], pattern_speed=10, start=4)
    np.testing.assert_allclose(p.position[0, 1], np.sin(10 * 4 * KPC_PER_MYR))
