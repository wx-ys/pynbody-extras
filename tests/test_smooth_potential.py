"""Independent checks of snapshot potential normalization, gradients and persistence."""

import json

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, ValueCodec
from pynbodyext.properties import PotentialExpansion, PotentialModel, fit_cylindrical_potential, fit_potential

G = units.G.in_units("kpc km^2 s^-2 Msol^-1")


def hernquist(scale=4.0, mass=1e10):
    # x=r/(a+r) gives M(<x)=M x². Quadrature integrates the projections exactly.
    u, w = np.polynomial.legendre.leggauss(32)
    x = (u + 1) / 2
    return np.column_stack([scale * x / (1 - x), np.zeros((len(x), 2))]), mass * x * w


def check_gradient(model, points, *, atol=2e-5):
    h = 1e-5
    phi, force = model.evaluate(points)
    np.testing.assert_allclose(phi, model.potential(points))
    np.testing.assert_allclose(force, model.acceleration(points))
    grad = [
        (np.asarray(model.potential(points + d)) - np.asarray(model.potential(points - d))) / (2 * h)
        for d in h * np.eye(3)
    ]
    np.testing.assert_allclose(np.asarray(force), -np.stack(grad, axis=-1), rtol=3e-6, atol=atol)


def test_hernquist_monopole_projection_units_and_centre():
    p, m = hernquist()
    model = fit_potential(
        SimArray(p * 1000, "pc"), SimArray(m / 1e6, "1e6 Msol"), scale_radius="4 kpc", nmax=10, lmax=0
    )
    c = model.components[0]
    assert c["mass"] == pytest.approx(1e10)
    assert c["coefficients"].shape == (11, 1)
    assert c["coefficients"][0, 0] == pytest.approx(1e10)
    np.testing.assert_allclose(c["coefficients"][1:], 0, atol=1e-4)
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [3.0, -4.0, 0.0], [0.0, 40.0, 0.0]])
    phi, acc = model.evaluate(SimArray(points * 1000, "pc"))
    r = np.linalg.norm(points, axis=1)
    np.testing.assert_allclose(phi, -G * 1e10 / (r + 4))
    np.testing.assert_allclose(acc[1:], -G * 1e10 * points[1:] / (r[1:] * (r[1:] + 4) ** 2)[:, None])
    np.testing.assert_array_equal(acc[0], 0)
    assert phi.units == units.Unit("km^2 s^-2")
    assert acc.units == units.Unit("km^2 s^-2 kpc^-1")
    assert model.potential([1, 0, 0]).shape == ()
    assert model.acceleration([1, 0, 0]).shape == (3,)


def test_dipole_amplitude_and_signed_real_harmonics():
    model = fit_potential([[0, 2, 0]], [1e9], nmax=0, lmax=1, scale_radius=2)
    # For l=1 the radial inner product is 12 B(4,4)=3/35.
    c = model.components[0]["coefficients"][0] / 1e9
    np.testing.assert_allclose(c, [1.5, 0, 0, -np.sqrt(3) * 35 / 24], atol=1e-14)
    np.testing.assert_allclose(model.acceleration([0, 0, 0]), [0, G * 1e9 * 35 / 32, 0], atol=1e-10)


@pytest.mark.parametrize("basis", ["hernquist", "plummer"])
def test_multipole_normalization_from_field_energy_and_addition_theorem(basis):
    from scipy.special import eval_legendre, gegenbauer

    # Integrate |grad Phi|² over space to normalize each angular degree.
    # The addition theorem eliminates all real harmonics and their phases.
    source = np.array([0.22, -1.03, 0.41])
    samples = np.array([[0.0, 0.0, 0.25], [0.43, 1.27, -0.56], [-1.8, -2.6, 1.5]])
    length = np.linalg.norm(samples, axis=1)
    d = np.linalg.norm(source)
    mu = (samples @ source) / (length * d)
    x, w = np.polynomial.legendre.leggauss(96)
    r, weights = (1 + x) / (1 - x), 2 * w / (1 - x) ** 2
    expected = np.zeros_like(length)
    power = 1 if basis == "hernquist" else 2
    for degree in range(5):
        angular = (2 * degree + 1) * eval_legendre(degree, mu)
        for order in range(5):
            polynomial = gegenbauer(order, (2 * degree + 1) / power + 0.5)

            def radial(s, degree=degree, polynomial=polynomial):
                a = 1 + s**power
                return s**degree * polynomial(1 - 2 / a) / a ** ((2 * degree + 1) / power)

            gradient = radial(r + 1e-20j).imag / 1e-20
            norm = weights @ ((r * gradient) ** 2 + degree * (degree + 1) * radial(r) ** 2)
            expected += angular * radial(d) * radial(length) / norm
    model = fit_potential(source[None], [1.0e9], scale_radius=1, nmax=4, lmax=4, basis=basis)
    np.testing.assert_allclose(model.potential(samples), -G * 1.0e9 * expected, rtol=2e-12)


def test_plummer_core_projection_and_linear_central_force(tmp_path):
    from scipy.special import roots_jacobi

    # y=(r²-a²)/(r²+a²) gives t dM/M = (3/8) sqrt(1-y²) dy,
    # including the radial factor t of the potential in the projection.
    y, w = roots_jacobi(32, 0.5, 0.5)
    t = np.sqrt((1 - y) / 2)
    radius = 4 * np.sqrt((1 + y) / (1 - y))
    q = np.column_stack([radius, np.zeros((len(y), 2))])
    model = fit_potential(q, 1e10 * 3 * w / (8 * t), scale_radius=4, nmax=10, lmax=0, basis="plummer")
    c = model.components[0]
    assert c["basis"] == "plummer"
    assert c["coefficients"][0, 0] == pytest.approx(1e10)
    np.testing.assert_allclose(c["coefficients"][1:], 0, atol=1e-4)
    p = np.array([[0.0, 0.0, 0.0], [1.0e-9, 0.0, 0.0], [0, 0, 2], [10.0, 5.0, -3.0]])
    den = 16 + (p * p).sum(axis=1)
    phi, acc = model.evaluate(p)
    np.testing.assert_allclose(phi, -G * 1e10 / np.sqrt(den))
    np.testing.assert_allclose(acc, -G * 1e10 * p / den[:, None] ** 1.5, atol=1e-16)
    path = tmp_path / "core.npz"
    model.save(path)
    np.testing.assert_array_equal(PotentialModel.load(path).acceleration(p), acc)


def test_plummer_scale_symmetry_dipole_and_cartesian_gradient():
    dip = fit_potential([[0, 2, 0]], [1.0], scale_radius=2.0, basis="plummer", nmax=0, lmax=1)
    np.testing.assert_allclose(dip.components[0]["coefficients"][0, 3], -np.sqrt(3 / 8) * 256 / (45 * np.pi))
    rng = np.random.default_rng(153)
    p, m = rng.normal(size=(91, 3)), np.full(91, 1.0e6)
    model = fit_potential(p, m, basis="plummer")
    half = np.median(np.linalg.norm(p, axis=1))
    assert model.components[0]["scale_radius"] == pytest.approx(half * np.sqrt(2 ** (2 / 3) - 1))
    check_gradient(model, np.vstack([[0.0, 0.0, 0.0], [0.0, 0.0, 0.25], p[:4]]))
    recipe = PotentialExpansion(basis="plummer", symmetry="triaxial")
    assert CalculatorBase.from_key(recipe.signature_key).basis == "plummer"
    with pytest.raises(ValueError, match="basis"):
        fit_potential(p, m, basis="bad")


def test_full_gradient_symmetry_and_rotation_covariance():
    rng = np.random.default_rng(53)
    p, m = rng.normal(size=(151, 3)), rng.uniform(1e5, 1e7, size=151)
    points = np.vstack([rng.normal(size=(15, 3)), [0, 0, -1.2], [1e-11, 0, 1.3]])
    opt = {"scale_radius": 0.9, "nmax": 7, "lmax": 6}
    model = fit_potential(p, m, **opt)
    check_gradient(model, points)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotated = fit_potential(p @ rotation, m, **opt)
    np.testing.assert_allclose(
        rotated.acceleration(points @ rotation), model.acceleration(points) @ rotation, atol=1e-9
    )
    axial = fit_potential(p, m, **opt, symmetry="axisymmetric")
    np.testing.assert_allclose(axial.potential([[1, 0, 0], [0, -1, 0]]), axial.potential([1, 0, 0]))
    triaxial = fit_potential(p, m, **opt, symmetry="triaxial")
    np.testing.assert_allclose(triaxial.potential(points), triaxial.potential(points * [-1, 1, -1]))


def test_snapshot_context_replay_and_detachment(tmp_path):
    sim = pynbody.new(dm=12)
    sim.properties.update(a=0.5, h=0.75)
    p, m = hernquist()
    sim["pos"] = SimArray(p[:12] * 1.5, "kpc a h^-1")
    sim["mass"] = SimArray(m[:12] * 0.75, "Msol h^-1")
    recipe = PotentialExpansion(scale_radius="4 kpc", nmax=4, lmax=2)
    again = CalculatorBase.from_key(recipe.signature_key)
    assert again.signature_key == recipe.signature_key
    model = again(sim)
    other = fit_potential(p[:12], m[:12], scale_radius=4, nmax=4, lmax=2)
    x = [1, 2, 3]
    np.testing.assert_allclose(model.acceleration(x), other.acceleration(x), rtol=2e-6)
    sim["mass"][:] = 0
    codec = ValueCodec(portable_only=True)
    clone = codec.decode(json.loads(json.dumps(codec.encode(model))))
    path = tmp_path / "field.npz"
    clone.save(path)
    with pytest.raises(FileExistsError):
        model.save(path)
    loaded = PotentialModel.load(path)
    assert isinstance(loaded, PotentialModel)
    np.testing.assert_array_equal(loaded.acceleration(x), model.acceleration(x))
    np.testing.assert_allclose((model + loaded).potential(x), 2 * other.potential(x), rtol=2e-6)
    with pytest.raises(ValueError):
        fit_potential(sim)


@pytest.mark.parametrize("options", [{"scale_radius": 0}, {"nmax": -1}, {"lmax": True}, {"symmetry": "unknown"}])
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        fit_potential([[0.0, 0, 1]], [1.0], **options)


@pytest.mark.parametrize(
    "pos,mass",
    [
        ([[1, 2]], [1]),
        ([[1, 2, 3]], [-1]),
        ([[1, 2, 3]], [0]),
        ([[1, 2, 3]], [np.nan]),
        ([[0, 0, 0]], [1]),
        (np.ma.masked_all((1, 3)), [1]),
        ([[1, 2, 3]], [1, 2]),
    ],
)
def test_invalid_sources(pos, mass):
    with pytest.raises(ValueError):
        fit_potential(pos, mass)


def test_malformed_model_files_are_rejected(tmp_path):
    path = tmp_path / "model.npz"
    model = fit_potential(*hernquist(), nmax=0, lmax=0)
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        fields = dict(archive)
    for change in [
        {"version": 999},
        {"version": np.array([1])},
        {"c0_kind": np.array(["scf"])},
        {"c0_symmetry": np.array(["none"])},
        {"c0_count": 0},
        {"c0_mass": np.array([1.0])},
        {"c0_scale_radius": "2.0"},
        {"unexpected": 0},
        {"c0_coefficients": np.array([[np.nan]])},
        {"c0_coefficients": np.ones((2, 3))},
        {"c0_coefficients": np.array([object()])},
    ]:
        np.savez(path, **(fields | change))
        with pytest.raises(ValueError):
            PotentialModel.load(path)
    with path.open("wb") as stream:
        np.save(stream, np.arange(10))
    with pytest.raises(ValueError, match="archive"):
        PotentialModel.load(path)


def test_empty_cylindrical_archive_is_rejected_before_axis_access(tmp_path):
    path = tmp_path / "empty.npz"
    np.savez(
        path,
        version=1,
        gravity=G,
        count=1,
        c0_kind="cylindrical",
        c0_mass=1.0,
        c0_count=1,
        c0_coefficients=np.zeros((0, 4, 3)),
        c0_radii=np.zeros(0),
        c0_heights=np.arange(-2.0, 2.0),
        c0_nphi=4,
        c0_softening=1.0,
        c0_theta=0.0,
    )
    with pytest.raises(ValueError, match="radii|knots|edges"):
        PotentialModel.load(path)


def test_missing_sampling_kernel_cannot_silently_change_softening_law(tmp_path):
    path = tmp_path / "ambiguous.npz"
    np.savez(
        path,
        version=1,
        gravity=G,
        count=1,
        c0_kind="cylindrical",
        c0_mass=1.0,
        c0_count=1,
        c0_coefficients=np.ones((4, 4, 1)),
        c0_radii=np.arange(4.0),
        c0_heights=np.arange(-2.0, 2.0),
        c0_nphi=4,
        c0_softening=1.0,
        c0_theta=0.0,
    )
    with pytest.raises(ValueError, match="kernel"):
        PotentialModel.load(path)


def test_direct_cubic_spline_uses_full_support_radius_and_newtonian_exterior():
    from native_helpers import require_native

    require_native()
    from pynbodyext.properties import direct_field

    mass = 5e8
    support = 0.7
    source = [[0, 0, 0]]
    spline = direct_field(source, [mass], softening="700 pc", kernel="spline", threads=1)
    q = np.outer([0, 0.25, 0.5, 0.8, 1, 2], [support, 0, 0])
    phi, force = spline(q)
    np.testing.assert_allclose(phi[[0, 4, 5]], -G * mass / support * np.array([2.8, 1, 0.5]))
    np.testing.assert_allclose(force[[0, 4, 5], 0], -G * mass / support**2 * np.array([0, 1, 0.25]))
    shift = np.array([1e-6, 0, 0])
    gradient = (np.asarray(spline(q + shift)[0]) - np.asarray(spline(q - shift)[0])) / (2 * shift[0])
    np.testing.assert_allclose(-gradient, force[:, 0], rtol=1e-8, atol=1e-6)
    both = direct_field(source * 2, [mass, mass], softening=[support, 2 * support], kernel="spline", threads=1)
    np.testing.assert_allclose(both(q[0])[0], -2.8 * G * mass * 1.5 / support)


def test_direct_field_one_source_units_independence_and_orbit():
    from native_helpers import require_native

    require_native()
    from pynbodyext.properties import direct_field, integrate_orbit

    pos = SimArray(np.zeros((1, 3)), "pc")
    m = SimArray([10.0], "1e9 Msol")
    field = direct_field(pos, m, softening="500 pc", threads=1)
    pos[0, 0] = 1800
    m[0] = 50
    q = SimArray(np.array([[[2000.0, 0, 0], [0, 0, 0]]]), "pc")
    phi, acc = field(q)
    radial = G * 1e10 / 4.25**1.5
    np.testing.assert_allclose(phi, [[-G * 1e10 / np.sqrt(4.25), -G * 1e10 / 0.5]])
    np.testing.assert_allclose(acc, [[[-2 * radial, 0, 0], [0, 0, 0]]])
    assert acc.units == units.Unit("km^2 s^-2 kpc^-1")
    assert phi.units == units.Unit("km^2 s^-2")
    result = integrate_orbit(field, q[0, 0], [0, 2 * np.sqrt(radial), 0], method="yoshida4", dt=0.2, steps=600)
    np.testing.assert_allclose(np.linalg.norm(result.position, axis=2), 2, rtol=2e-7)


def test_direct_field_snapshot_source_specific_softening_and_context():
    from native_helpers import require_native

    require_native()
    from pynbodyext.properties import direct_field

    sim = pynbody.new(dm=2)
    sim.properties.update(a=0.5, h=0.7)
    sim["pos"] = SimArray([[-2.0, 0, 0], [2.0, 0, 0]], "kpc a")
    sim["mass"] = SimArray([1e9, 2e9], "Msol")
    phi, force = direct_field(sim, softening=SimArray([0.4, 0.8], "kpc a"), threads=1)([0, 0, 0])
    np.testing.assert_allclose(phi, -G * 1e9 * (1 / np.sqrt(1.04) + 2 / np.sqrt(1.16)))
    np.testing.assert_allclose(force, [G * 1e9 * (2 / 1.16**1.5 - 1 / 1.04**1.5), 0, 0])
    for eps in [0, -0.2, [0.2], [np.nan, 1.0], [0.0, 0.2]]:
        with pytest.raises(ValueError):
            direct_field(sim, softening=eps)


def test_cylindrical_spline_gradient_axis_and_bounded_domain(tmp_path):
    from native_helpers import require_native

    require_native()
    from pynbodyext.gravity import Gravity, KernelKind

    sources = np.array([[0.12, -0.07, 0.03], [-0.05, 0.07, -0.04]])
    masses = np.array([1e9, 2e8])
    direct = Gravity(sources, masses, kernel=KernelKind.Plummer, softening=0.6)
    model = fit_cylindrical_potential(
        sources,
        masses,
        radii=np.linspace(0, 3, 46),
        heights=np.linspace(-2, 2, 51),
        mmax=5,
        nphi=24,
        softening="600 pc",
        threads=1,
    )
    points = np.array([[0.0, 0.0, 0.0], [1.0, -0.1, 0.2], [0.6, 0.7, -0.6], [0.0, 0.0, 0.31]])
    check_gradient(model, points, atol=2e-3)
    np.testing.assert_allclose(model.potential(points), G * direct.direct_potentials(points, threads=1), rtol=2e-5)
    np.testing.assert_allclose(
        model.acceleration(points), G * direct.direct_accelerations(points, threads=1), rtol=3e-3, atol=0.3
    )
    with pytest.raises(ValueError, match="domain"):
        model.potential([0, 0, 3])
    combined = model + fit_potential(sources, masses, scale_radius=1.0, nmax=2, lmax=0)
    path = tmp_path / "mixed.npz"
    combined.save(path)
    np.testing.assert_array_equal(PotentialModel.load(path).acceleration(points), combined.acceleration(points))
