"""Three independent normalisations for the mean-subtracted periodic Green function."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray
from scipy.special import k1

require_native()

from pynbodyext.gravity import Gravity, KernelKind, calculate_gravity

ALL = ("potential", "acceleration", "tidal")
REGULAR = 2.837297479480619


@pytest.mark.parametrize("scale", [0.055, 0.11, 0.21])
def test_one_particle_cubic_regular_part_and_background(scale):
    box = 2.75
    m = 1.75
    g = Gravity([[1.2, -0.3, 4.0]], [m])
    result = g.solve(method="ewald", box_size=box, split_scale=scale * box, quantities=ALL)
    np.testing.assert_allclose(result.potential, [REGULAR * m / box], atol=3e-13, rtol=0)
    np.testing.assert_allclose(result.acceleration, 0, atol=2e-14)
    np.testing.assert_allclose(result.tidal[0], np.eye(3) * 4 * np.pi * m / (3 * box**3), atol=2e-12, rtol=0)
    assert result.diagnostics["gauge"] == "zero_mean"
    assert np.isneginf(g.solve(g.pos, method="ewald", box_size=box).potential[0])


def test_lattice_is_an_exact_smaller_box_and_zero_net_force():
    n = 4
    pos = np.indices((n,) * 3).reshape(3, -1).T / n
    result = Gravity(pos, np.ones(n**3)).solve(method="ewald", box_size=1, quantities=ALL)
    np.testing.assert_allclose(result.acceleration, 0, atol=1e-12)
    np.testing.assert_allclose(result.potential, REGULAR * n, atol=1e-12)
    np.testing.assert_allclose(result.tidal.trace(axis1=1, axis2=2), 4 * np.pi * n**3, rtol=3e-13)


@pytest.mark.parametrize("kernel", [KernelKind.No, KernelKind.Spline, KernelKind.Plummer])
def test_mixed_mass_seams_exclusion_and_split_invariance(kernel):
    rng = np.random.default_rng(931)
    x = rng.random((17, 3))
    x[:2] = [[0.01, 0.2, 0.7], [0.99, 0.2, 0.7]]
    m = np.geomspace(1, 1e-4, len(x))
    h = None if kernel == KernelKind.No else rng.uniform(0.01, 0.12, len(m))
    g = Gravity(x, m, h, kernel)
    settings = {"method": "ewald", "box_size": 1}
    ref = g.solve(**settings, split_scale=0.09, quantities=ALL)
    other = g.prepare(**settings, split_scale=0.15, block_size=4, threads=2)
    rows = np.arange(len(m))[::-1]
    actual = other.evaluate(
        x[rows], source_indices=rows, target_softening=None if h is None else h[rows], quantities=ALL
    )
    for name in ALL:
        np.testing.assert_allclose(getattr(actual, name)[rows], getattr(ref, name), rtol=3e-11, atol=8e-11)
    np.testing.assert_allclose(m @ ref.acceleration, 0.0, atol=6e-12)
    delta = [0.027, -0.73, 1.44]
    wrapped = Gravity((x + delta) % 1.0, m, h, kernel).solve(**settings)
    np.testing.assert_allclose(wrapped.acceleration, ref.acceleration, rtol=1e-10, atol=1e-10)
    p = rng.random((5, 3))
    out = other.evaluate(p, quantities=ALL)
    np.testing.assert_allclose(other.evaluate(p + [3.0, -1.0, 2.0]).potential, out.potential, atol=2e-12)
    for axis, d in enumerate(np.eye(3) * 1e-6):
        a, b = other.evaluate(p + d), other.evaluate(p - d)
        np.testing.assert_allclose((b.potential - a.potential) / 2e-6, out.acceleration[:, axis], rtol=1e-7, atol=2e-8)
        np.testing.assert_allclose(
            (a.acceleration - b.acceleration) / 2e-6, out.tidal[:, :, axis], rtol=2e-7, atol=3e-8
        )


def test_compact_kernel_correction_has_zero_spatial_mean():
    x = np.array([[0.98, 0, 0], [0.4, 0, 0]])
    m, h = np.array([3.0, 1.0]), np.array([0.18, 0.11])
    p = np.array([[0.02, 0, 0], [0.23, 0, 0], [0.39, 0, 0]])
    soft, bare = Gravity(x, m, h, KernelKind.Spline), Gravity(x, m)
    delta = soft.solve(p, method="ewald", box_size=1).potential - bare.solve(p, method="ewald", box_size=1).potential
    correction = soft.direct_potentials(p, box_size=1) - bare.direct_potentials(p, box_size=1)
    np.testing.assert_allclose(delta, correction - 3 * np.pi / 20 * np.dot(m, h * h), atol=3e-12)
    # At coincidence the entire regular part stays. Only the central pair differs.
    self_field = soft.solve(method="ewald", box_size=1)
    external = soft.solve(x, method="ewald", box_size=1, target_softening=h)
    np.testing.assert_allclose(external.potential - self_field.potential, -2.8 * m / h)


def test_plummer_infinite_tail_against_unsplit_fourier_bessel_series():
    # The Fourier transform of 1/sqrt(r²+h²) at nonzero k is 4 pi h K1(kh)/k.
    h = 0.29
    p = np.array([[0.27, 0.3, 0.81], [0.0, 0.0, 0.0]])
    g = Gravity(np.zeros((1, 3)), [1.0], h, KernelKind.Plummer)
    out = g.solve(p, method="ewald", box_size=1, split_scale=0.1)
    k = 2 * np.pi * (np.indices((41,) * 3).reshape(3, -1).T - 20)
    k = k[np.any(k != 0, axis=1)]
    mag = np.linalg.norm(k, axis=1)
    coeff = 4 * np.pi * h * k1(mag * h) / mag
    np.testing.assert_allclose(out.potential, -np.cos(p @ k.T) @ coeff, atol=5e-13, rtol=0)
    np.testing.assert_allclose(out.acceleration, -(np.sin(p @ k.T) * coeff) @ k, atol=2e-12, rtol=0)
    np.testing.assert_allclose(g.solve(method="ewald", box_size=1).potential, out.potential[1] + 1 / h, atol=1e-13)


def test_periodic_snapshot_lengths_and_coverage_are_explicit():
    sim = pynbody.new(dm=1)
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"].units, sim["mass"].units = "kpc a h^-1", "Msol"
    sim["mass"][:] = 1e9
    with pytest.raises(ValueError, match="box_size"):
        calculate_gravity(sim, method="ewald")
    with pytest.raises(ValueError, match="boundary"):
        calculate_gravity(sim, method="ewald", box_size=1, boundary="nearest_image")
    result = calculate_gravity(sim, method="ewald", box_size=SimArray(8.0, "kpc"), split_scale=SimArray(1.0, "kpc"))
    assert result.diagnostics["box_size"] == 4 and result.diagnostics["split_scale"] == 0.5
    expected = (1e9 * REGULAR / 8) * pynbody.units.G.in_units("kpc km^2 s^-2 Msol^-1")
    np.testing.assert_allclose(np.asarray(result.potential), [expected])


@pytest.mark.parametrize("method", ["ewald", "tree_ewald", "fmm_ewald"])
def test_target_spline_support_extends_the_reported_sum_without_mutating_the_field(method):
    g = Gravity([[0.1, 0.2, 0.3], [0.8, 0.1, 0.1]], [1, 2], 0.03, KernelKind.Spline)
    q = [[0.94, 0.7, 0.4], [0.3, 0.3, 0.8], [0.65, 0.1, 0.15], [0.1, 0.3, 0.6]]
    # The largest target has compact support beyond a complete period.
    # Its block precedes a block that needs only the default cutoff.
    h = [1.17, 0.04, 0.01, 0.27]
    ref = g.solve(q, method="ewald", box_size=1, target_softening=h, split_scale=0.13, quantities=ALL)
    field = g.prepare(method, box_size=1, split_scale=0.06, block_size=2, theta=0)
    original = field.diagnostics["real_cutoff"]
    out = field.evaluate(q, target_softening=h, quantities=ALL)
    assert original < max(h) == out.diagnostics["real_cutoff"]
    assert field.diagnostics["real_cutoff"] == field.evaluate(q).diagnostics["real_cutoff"] == original
    for component in ALL:
        np.testing.assert_allclose(getattr(out, component), getattr(ref, component), rtol=5e-12, atol=4e-12)


@pytest.mark.parametrize("method", ["ewald", "tree_ewald", "fmm_ewald"])
def test_spline_tidal_trace_recovers_density_across_images_and_matched_rows(method):
    # The divergence of acceleration is -4 pi (rho - mean). Sum the
    # compact density directly, without using the gravitational kernel.
    x = np.array([[0.99, 0.25, 0.25], [0.32, 0.15, 0.48], [0.45, 0.55, 0.45]])
    m = np.array([1.0, 0.2, 0.6])
    h = np.array([0.19, 0.65, 1.18])
    q = np.vstack([x, [0.02, 0.25, 0.25], x[1]])
    rows = np.array([0, 1, 2, -1, -1])
    floor = np.array([0.19, 0.65, 1.18, 0.33, 1.32])
    lengths = np.maximum(floor[:, None], h)
    images = np.indices((5, 5, 5)).reshape(3, -1).T - 2
    delta = q[:, None, None, :] - x[None, :, None, :] - images
    u = np.linalg.norm(delta, axis=-1) / lengths[..., None]
    density = np.where(u < 0.5, 1 - 6 * u**2 + 6 * u**3, 2 * np.maximum(1 - u, 0) ** 3)
    # A matched probe omits only the central density of its own row.
    matched = np.flatnonzero(rows >= 0)
    density[matched, rows[matched], len(images) // 2] = 0
    rho = np.sum((8 / np.pi * m / lengths**3) * density.sum(axis=2), axis=1)
    result = Gravity(x, m, h, KernelKind.Spline).solve(
        q,
        source_indices=rows,
        target_softening=floor,
        quantities="tidal",
        method=method,
        box_size=1.0,
        theta=0,
        threads=1,
    )
    trace = np.trace(result.tidal, axis1=1, axis2=2)
    np.testing.assert_allclose(trace, 4 * np.pi * (m.sum() - rho), rtol=5e-13, atol=2e-11)
