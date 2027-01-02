"""Compare optional batch kernels with the independent array implementations."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.properties import fit_cylindrical_potential, fit_potential


def test_prepared_field_owns_weights_and_handles_noncontiguous_targets():
    p = np.arange(72.0, dtype=float).reshape(24, 3) - 32
    model = fit_potential(p, np.full(24, 1e7), nmax=5, lmax=3)
    field = model.compile(backend="numpy")
    expected = model.evaluate(p[::-2])
    model.components[0]["coefficients"][:] = 0
    for actual, ref in zip(field(p[::-2]), expected, strict=True):
        np.testing.assert_allclose(actual, ref, rtol=1e-11, atol=1e-10)
    with pytest.raises(ValueError, match="backend"):
        model.compile(backend="missing")


def test_protected_modes_and_spherical_orders_have_the_same_limits():
    from pynbodyext.kernels import _scf
    from pynbodyext.kernels.expansion import protected_modes

    assert _scf.orders(64, 16, "none", "hernquist") == (64, 16)
    assert protected_modes([(64, 16, 16)]) == ((64, 16, 16),)
    for n, degree in [(65, 16), (64, 17)]:
        with pytest.raises(ValueError, match="Supported orders"):
            _scf.orders(n, degree, "none", "hernquist")
        with pytest.raises(ValueError, match="protected mode"):
            protected_modes([(n, degree, 0)])
    with pytest.raises(ValueError, match="protected mode"):
        protected_modes([(64, 16, 17)])


@pytest.mark.parametrize("basis", ["hernquist", "plummer"])
@pytest.mark.parametrize("nmax,lmax", [(0, 0), (1, 1), (8, 4), (15, 7), (64, 16)])
def test_native_scf_parity(nmax, lmax, basis):
    require_native()
    rng = np.random.default_rng(71)
    p = rng.normal(size=(301, 3))
    model = fit_potential(p, rng.uniform(1e4, 1e6, len(p)), scale_radius=0.8, nmax=nmax, lmax=lmax, basis=basis)
    x = np.vstack(([0, 0, 0], [0, 0, -1], [0, 0, 1], [1e-12, 0, 0], [1e8, -2e8, 1e8], p[:20]))
    fast, reference = model.compile(backend="native"), model.compile(backend="numpy")
    for points in [x[::-1], np.broadcast_to(x[1], (13, 3)), x[0], x[:0]]:
        for actual, ref in zip(fast(points), reference(points), strict=True):
            np.testing.assert_allclose(actual, ref, rtol=1e-9, atol=5e-7)


@pytest.mark.parametrize("mmax", [0, 1, 4])
def test_native_cylindrical_parity_and_domain(mmax):
    require_native()
    rng = np.random.default_rng(170)
    p = rng.normal(size=(15, 3))
    grid = fit_cylindrical_potential(
        p,
        np.full(len(p), 1e6),
        radii=[0, 0.2, 0.5, 1, 3, 6],
        heights=[-6, -1, 0, 0.2, 2, 4],
        softening=0.4,
        mmax=mmax,
        nphi=15,
        threads=1,
    )
    x = np.vstack(([0, 0, 0], [0, 0, -6], [0, 0, 4], [0.0, 1.0e-13, 0.4], [6.0, 0.0, 4], p))
    fast, ref = grid.compile(backend="native"), grid.compile(backend="numpy")
    for actual, reference in zip(fast(x), ref(x), strict=True):
        np.testing.assert_allclose(actual, reference, rtol=1e-11, atol=1e-10)
    with pytest.raises(ValueError, match="domain"):
        fast([0, 0, -6.01])


def test_malformed_private_calls_and_unaligned_inputs():
    require_native()
    from pynbodyext import _native

    x = np.zeros((3, 3))
    c = np.ones((4, 3))
    for target, coeff in [
        (x[:, :2], c),
        (x, c[:3]),
        (x, np.zeros((4, 0))),
        (x, np.zeros((4, 66))),
        (x, np.zeros((18**2, 1))),
    ]:
        with pytest.raises(ValueError):
            _native.scf_evaluate(target, coeff, 1.0, 1.0)
    with pytest.raises(ValueError):
        _native.cylindrical_evaluate(x, np.arange(4.0), np.arange(4.0) - 2, np.ones((3, 3, 4, 3, 5)))
    buf = np.zeros(x.nbytes + 1, dtype=np.uint8)
    unaligned = np.ndarray(x.shape, dtype=float, buffer=buf, offset=1)
    for actual, ref in zip(
        _native.scf_evaluate(unaligned, c, 1.0, 1.0), _native.scf_evaluate(x, c, 1.0, 1.0), strict=True
    ):
        np.testing.assert_array_equal(actual, ref)


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_high_order_spline_on_axis_and_across_evaluation_blocks(backend):
    if backend == "native":
        require_native()
    from pynbodyext.kernels import _cylindrical as cy

    # Phi = R² cos(128 phi) is exactly representable by a radial cubic.
    r = np.array([0.0, 0.25, 0.5, 1.0, 3.0])
    z = np.array([-2.0, -0.3, 0.0, 1.0])
    cy.check_grid(r, z, 128, 257, 0.1)
    with pytest.raises(ValueError, match="mmax"):
        cy.check_grid(r, z, 128, 256, 0.1)
    with pytest.raises(ValueError, match="mmax"):
        cy.check_grid(r, z, 129, 259, 0.1)
    table = np.zeros((len(r), len(z), 257))
    table[..., -2] = r[:, None] ** 2
    eval_field = cy.cylindrical_field(r, z, table, backend)
    a = np.linspace(-np.pi, np.pi, 2051)
    radius = np.linspace(0.0, 2.9, len(a))
    cs, sn = np.cos(a), np.sin(a)
    points = np.column_stack((radius * cs, radius * sn, np.cos(3 * a)))
    azimuthal = 128 * radius * np.sin(128 * a)
    radial = -2 * radius * np.cos(128 * a)
    actual, acc = eval_field(points[::-1])
    expected = np.column_stack((cs * radial - sn * azimuthal, sn * radial + cs * azimuthal, np.zeros(len(a))))
    np.testing.assert_allclose(actual[::-1], radius**2 * np.cos(128 * a), rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(acc[::-1], expected, rtol=2e-12, atol=3e-11)
    if backend == "native":
        from pynbodyext import _native

        with pytest.raises(ValueError, match="spline"):
            _native.cylindrical_evaluate(points, r, z, np.empty((3, 4, 4, 4, 259)))
