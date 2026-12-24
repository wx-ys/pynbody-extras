"""Radial query keys share the scientific definitions of their Calculator counterparts."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, BinAxis, BinQuery, BinsArray, CalculatorBase, ValueCodec
from pynbodyext.properties import BarStructure, FourierModes, RotationCurve, ToomreQ, VelocityAnisotropy


@pytest.fixture
def disc():
    sim = pynbody.new(star=12, gas=6, dm=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim.dm["mass"][:] = 1e10
    basis = np.tile([[1, 0], [0, 1], [-1, 0], [0, -1]], (3, 1))
    xy = basis * np.repeat([1, 3, 5], 4)[:, None]
    sim.star["pos"][:, :2] = xy
    sim.star["vel"][:, :2] = 15 * xy[:, ::-1] * [-1, 1] + np.tile([[10, 0], [0, 10]], (6, 1))
    sim.star["mass"][:] = np.tile([3, 1, 3, 1], 3) * 1e7
    sim.gas["mass"][:] = 4e7
    sim.gas["x"][:] = np.repeat([1, 3, 5], 2)
    sim.gas["cs"] = SimArray(np.full(6, 1e4), "m s^-1")
    return sim


def rings():
    return Bin1D("rxy", edges=[0, 2, 4, 6])


def test_readonly_particle_inputs_borrow_only_unscaled_double_columns(disc):
    from pynbodyext.calculate.bins._measurements._radial import _physical, gas_scalar

    for name, read, unit in [("vel", _physical, "km s^-1"), ("mass", gas_scalar, "Msol")]:
        view = disc[::2]
        data = read(view, name, unit, readonly=True)
        assert np.shares_memory(data, disc[name]) and not data.flags.writeable
        assert disc[name].flags.writeable
        assert not np.shares_memory(read(view, name, unit), disc[name])
    speed = _physical(disc, "vel", "m s^-1", readonly=True)
    assert not np.shares_memory(speed, disc["vel"])
    np.testing.assert_array_equal(speed, np.asarray(disc["vel"]) * 1000)
    masses = SimArray(np.arange(len(disc), dtype=np.float32), "Msol")
    promoted = gas_scalar(disc, masses, "Msol", readonly=True)
    assert promoted.dtype == np.float64 and not np.shares_memory(promoted, masses)


def test_softening_accepts_scalar_length_quantity():
    axis = rings()
    by_string = axis.queries.rotation_curve(method="midplane", softening="100 pc")
    by_value = axis.queries.rotation_curve(method="midplane", softening=SimArray(100, "pc"))
    assert by_string == by_value


def test_pattern_speed_option_requires_a_boolean():
    with pytest.raises(ValueError, match="pattern_speed"):
        rings().profile.bar(pattern_speed="False")


def test_bar_rejects_overlapping_annuli_in_a_detached_product(disc):
    from pynbodyext.properties import bar_structure

    measured = FourierModes(rings())(disc)
    measured["r_min"][1] = 1
    with pytest.raises(ValueError, match="overlap"):
        bar_structure(measured)


def test_zero_and_custom_harmonics_survive_complex_column_replay(disc):
    axis = rings()
    zero = axis.queries.fourier(m=0)
    high = axis.queries.fourier(m=7)
    selected = axis.select(zero.coefficient, zero.angle, zero.pattern_speed, high.coefficient, high.pattern_speed)
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(CalculatorBase.from_key(selected.signature_key)(disc)))
    np.testing.assert_allclose(saved[zero.coefficient], 1)
    assert np.isnan(saved[zero.angle]).all() and np.isnan(saved[zero.pattern_speed]).all()
    assert np.iscomplexobj(saved[high.coefficient])
    expected = FourierModes(axis, modes=(7,))(disc)
    np.testing.assert_allclose(saved[high.coefficient], expected["coefficient"][:, 0])
    np.testing.assert_allclose(saved[high.pattern_speed], expected["pattern_speed"][:, 0])


def test_integer_cartesian_midpoints_widths_and_spherical_measures_retain_units(disc):
    edges = SimArray(np.array([-2_000_000_000, 1_500_000_000, 2_000_000_000], dtype=np.int32), "pc")
    axis = BinAxis("x", "x", edges[:-1], edges[1:])
    np.testing.assert_allclose(axis.centers.in_units("Mpc"), [-250, 1750])
    np.testing.assert_allclose(axis.widths.in_units("Mpc"), [3500, 500])
    np.testing.assert_allclose(axis.shell_volume.in_units("Mpc^3")[1], (4 * np.pi / 3) * (2000**3 - 1500**3))
    np.testing.assert_allclose(axis.annulus_area.in_units("Mpc^2")[1], np.pi * (2000**2 - 1500**2))
    measured = Bin1D("x", edges=np.asarray(edges))(disc)
    np.testing.assert_allclose(measured.centers, [-250_000_000, 1_750_000_000])


def test_annulus_and_shell_avoid_cancellation_in_thin_layers():
    axis = BinAxis("r", "r", np.array([1e10]), np.array([1e10 + 1]))
    assert axis.annulus_area[0] == pytest.approx(np.pi * (2e10 + 1), rel=1e-13)
    expected = 4 * np.pi * (1e20 + 1e10 + 1 / 3)
    assert axis.shell_volume[0] == pytest.approx(expected, rel=1e-13)


def test_zero_mass_interloper_cannot_set_velocity_origin_for_anisotropy_or_q():
    sim = pynbody.new(star=3, dm=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim.dm["mass"][:] = 1e10
    sim.star["x"][:] = 1
    sim.star["mass"][:] = [1, 1, 0]
    sim.star["vx"][:] = [1, 3, 1e20]
    sim.star["vy"][:] = [0, 2, 1e20]
    sim.star["vz"][:] = [0, 2, 1e20]
    spheres = Bin1D("r", edges=[0, 2, 4, 6])(sim)
    np.testing.assert_allclose(spheres["sigma_r"][0], 1)
    np.testing.assert_allclose(spheres["beta"][0], 0)
    tracer = ToomreQ(rings())(sim)
    np.testing.assert_allclose(tracer["v_r"][0], 2)
    np.testing.assert_allclose(tracer["sigma_r"][0], 1)
    assert rings()(sim)["toomre_q_star"][0] > 0


def test_integer_native_areas_do_not_overflow_large_physical_annuli():
    sim = pynbody.new(star=2)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "pc", "km s^-1", "Msol"
    sim["mass"][:] = 1e10
    sim["x"][:] = 100
    sim["vx"][:] = [-2, 2]
    axis = Bin1D("rxy", edges=np.array([0, 50_000, 120_000], dtype=np.int32))
    result = ToomreQ(axis, rotation_curve=[100, 100])(sim)
    assert result["surface_density"][0] == pytest.approx(2e10 / (np.pi * 50**2))
    assert result["Q"][0] > 0


def test_recipe_and_live_queries_have_runtime_help_and_type_hints(disc):
    axis = rings()
    for queries in (axis.queries, axis(disc).queries):
        for factory in (queries.fourier, queries.rotation_curve):
            cls = get_type_hints(factory)["return"]
            assert type(factory()) is cls
            assert set(get_type_hints(cls).values()) == {BinQuery[BinsArray]}
            assert f"queries.{factory.__name__}(" in factory.__doc__


def test_fourier_keys_share_moments_and_do_not_require_velocity(disc, monkeypatch):
    profile = rings()(disc).star
    expected = FourierModes(rings(), modes=(4, 2))(disc.star)
    original = pynbody.snapshot.SimSnap.__getitem__

    def no_velocity(self, field):
        if isinstance(field, str) and field in ("vel", "vx", "vy", "vz"):
            raise AssertionError("photometric modes must not touch velocities")
        return original(self, field)

    with monkeypatch.context() as photo:
        photo.setattr(pynbody.snapshot.SimSnap, "__getitem__", no_velocity)
        assert profile["A2"] is profile[profile.queries.fourier(m=2).amplitude]
        for i, mode in enumerate((4, 2)):
            for key, field in (("A", "amplitude"), ("angle", "angle"), ("phase", "phase")):
                curve = profile[f"{key}{mode}"]
                assert curve.shape_bins == (3,)
                np.testing.assert_allclose(curve, expected[field][:, i])
    np.testing.assert_allclose(profile["pattern_speed2"].in_units("km s^-1 kpc^-1"), 15)
    np.testing.assert_allclose(profile["A2"], 0.5)
    np.testing.assert_allclose(profile[profile.queries.fourier(m=8).amplitude], 1)
    assert np.isnan(profile[profile.queries.fourier(m=2, min_particles=5).amplitude]).all()


def test_radial_columns_are_bound_to_real_axes(disc):
    aliases = Bin1D("x", edges=[0, 2, 4], alias="rxy")(disc)
    sphere = Bin1D("r", edges=[0, 2, 4, 6])
    shell = sphere(disc)
    assert "A2" not in aliases.queries.names()
    assert "beta" not in rings()(disc).queries.names()
    assert "A2" not in shell.queries.names()
    assert {"beta", "v_circ", "kappa"} <= set(shell.queries.names())
    expected = VelocityAnisotropy(sphere)(disc)
    for key in ("sigma_r", "sigma_theta", "sigma_phi", "beta"):
        np.testing.assert_allclose(shell[key], expected[key])


def test_all_columns_of_the_same_group_share_one_computation(disc, monkeypatch):
    from collections import Counter

    from pynbodyext.calculate.bins._measurements import _bars, _dynamics

    profile = rings()(disc)
    mode = profile.queries.fourier()
    calls = Counter()

    def counted(module, name):
        original = getattr(module, name)

        def call(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, call)

    for name in ("rotation_curve", "tracer_moments", "velocity_anisotropy"):
        counted(_dynamics, name)
    counted(_bars, "fourier_modes")
    for key in ("A2", "phase2", "angle2", mode.coefficient, mode.mass, mode.count):
        profile[key]
    assert calls["fourier_modes"] == 1
    np.testing.assert_allclose(profile[mode.coefficient], 0.75)
    np.testing.assert_array_equal(profile[mode.count], 6)
    np.testing.assert_allclose(profile[mode.mass].in_units("Msol"), 16e7)
    profile["pattern_speed2"]
    profile[mode.inertia_pattern_speed]
    for key in ("toomre_q_rw", "toomre_q_star", "toomre_q_gas", "v_circ", "kappa", "omega"):
        profile[key]
    assert profile["toomre_q_rw"].provenance["gas_support"] == "mass-weighted RMS cs"
    enclosed = profile[profile.queries.rotation_curve().enclosed_mass]
    assert enclosed.in_units("Msol")[0] == 1e10
    sphere = Bin1D("r", edges=[0, 2, 4, 6])(disc)
    for key in ("sigma_r", "sigma_theta", "sigma_phi", "beta"):
        sphere[key]
    assert calls == {"fourier_modes": 2, "rotation_curve": 1, "tracer_moments": 2, "velocity_anisotropy": 1}


@pytest.mark.parametrize("options", [{"m": True}, {"m": -1}, {"min_particles": 0}, {"m": 1.5}])
def test_query_rejects_invalid_harmonics(disc, options):
    with pytest.raises(ValueError):
        rings()(disc).queries.fourier(**options)


def test_rw_requires_resolved_stellar_dispersion(disc):
    disc.star["mass"][:3] = 0
    grid = rings()(disc)
    assert grid["toomre_q_star"][0] == 0
    assert np.isnan(grid["toomre_q_rw"][0])
    assert np.isfinite(grid["toomre_q_rw"][1:]).all()


def test_q_queries_use_full_gravity_and_family_tracers(disc):
    grid = rings()(disc)
    curve = RotationCurve(rings())(disc)
    for key in ("v_circ", "kappa", "omega"):
        np.testing.assert_allclose(grid[key], curve[key])
    for family in ("star", "gas"):
        ref = ToomreQ(rings(), family=family)(disc)
        np.testing.assert_allclose(grid[f"toomre_q_{family}"], ref["Q"])
    assert grid["v_circ"] is grid[grid.queries.rotation_curve().v_circ]
    np.testing.assert_allclose(grid.star["v_circ"], RotationCurve(rings())(disc.star)["v_circ"])
    assert grid["v_circ"][0] > grid.star["v_circ"][0]
    # Equal dispersions and surface densities give half the single-fluid Q.
    np.testing.assert_allclose(grid["toomre_q_rw"], 0.5 * grid["toomre_q_gas"])
    assert np.isnan(grid.star["toomre_q_rw"]).all()


@pytest.mark.parametrize("ratio", [0.25, 2.0])
def test_rw_has_symmetric_coupling_and_requires_both_components(disc, ratio):
    disc.gas["cs"][:] *= ratio
    disc.gas["mass"][-2:] = 0
    grid = rings()(disc)
    star = np.asarray(grid["toomre_q_star"]) * 3.36 / np.pi
    gas = np.asarray(grid["toomre_q_gas"])
    weight = 2 * ratio / (1 + ratio**2)
    expected = 1 / (1 / np.minimum(star, gas) + weight / np.maximum(star, gas))
    np.testing.assert_allclose(grid["toomre_q_rw"], expected)
    assert np.isnan(grid["toomre_q_rw"][-1])


def test_radial_recipe_and_archive_preserve_query_identity(disc):
    axis = rings()
    weak = axis.queries.fourier(m=2, min_particles=30).amplitude
    calc = axis.with_active(["A2", weak, "toomre_q_star", "toomre_q_gas"])
    replay = CalculatorBase.from_key(calc.signature_key)
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(replay(disc)))
    np.testing.assert_allclose(saved["A2"], 0.75)
    assert np.isnan(saved[weak]).all()
    with pytest.raises(KeyError):
        saved["angle2"]


def test_parameterized_midplane_is_a_distinct_curve(disc):
    from native_helpers import require_native

    require_native()
    axis = rings()
    query = axis.queries.rotation_curve(method="midplane", softening="100 pc")
    grid = axis(disc)
    expected = RotationCurve(axis, method="midplane", softening=0.1)(disc)
    np.testing.assert_allclose(grid[query.v_circ], expected["v_circ"])
    assert not np.allclose(grid[query.v_circ], grid["v_circ"])


def test_comoving_fields_and_saved_bar_retain_physical_scale(disc):
    disc.properties.update(a=0.5, h=0.25)
    disc["pos"].units = "kpc a h^-1"
    disc["mass"].units = "Msol h^-1"
    disc["vel"].units = "km s^-1 a^1/2"
    axis = rings()
    grid = axis.with_active(["A2", "angle2", "pattern_speed2"])(disc)
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(grid))
    ref = BarStructure(source=FourierModes(axis))(disc)
    for result in (grid, saved):
        bar = result.profile.bar(pattern_speed=True)
        assert bar.detected
        np.testing.assert_allclose(bar.length.in_units("kpc"), 12)
        np.testing.assert_allclose(bar.peak_radius.in_units("kpc"), 2)
        np.testing.assert_allclose(bar.peak_pattern_speed, ref["pattern_speed"])
    for family in ("star", "gas"):
        q = ToomreQ(axis, family=family)(disc)
        np.testing.assert_allclose(grid[f"toomre_q_{family}"], q["Q"])


def test_gadget_halo_harmonics_and_enclosed_mass_in_native_frame(subfind):
    halo = subfind.halos()[0]
    with pynbody.transformation.GenericTranslation(halo, "pos", -halo["pos"].mean(axis=0)):
        grid = Bin1D("rxy", nbins=6)(halo)
        context = halo.conversion_context()
        centres = np.asarray(grid.centers, dtype=float)
        radii = centres * grid.centers.units.ratio("kpc", **context)
        distance = np.linalg.norm(np.asarray(halo["pos"], dtype=float), axis=1)
        mass = np.asarray(halo["mass"], dtype=float) * halo["mass"].units.ratio("Msol", **context)
        enclosed = np.array([mass[distance < radius].sum() for radius in centres])
        gravity = units.G.in_units("kpc km^2 s^-2 Msol^-1")
        np.testing.assert_allclose(grid["v_circ"], np.sqrt(gravity * enclosed / radii))
        axis = Bin1D("rxy", edges=grid.edges)
        reference = FourierModes(axis, modes=(2,))(halo.star)
        np.testing.assert_allclose(grid.star["A2"], reference["amplitude"][:, 0])
        np.testing.assert_allclose(grid.star["pattern_speed2"], reference["pattern_speed"][:, 0])
        np.testing.assert_allclose(grid["toomre_q_star"], ToomreQ(axis)(halo)["Q"])


@pytest.mark.data
def test_agora_gas_and_two_component_q_against_annular_moments(_test_data):
    """Provide controlled thermal support on a real distribution of masses and velocities."""
    snap = pynbody.load(_test_data / "arepo" / "agora_100.hdf5")
    snap.physical_units()
    for field in ("pos", "vel"):
        snap[field] -= np.median(np.asarray(snap.star[field]), axis=0)
    # This test supplies an ideal-gas cs for gamma=5/3. The measurement must
    # take the supplied cs and never infer an equation of state on its own.
    internal = np.asarray(snap.gas["u"].in_units("km^2 s^-2"), dtype=float)
    sound = np.sqrt((10 / 9) * internal)
    snap.gas["cs"] = SimArray(sound, "km s^-1")
    axis = Bin1D("rxy", 0, "10 kpc", 20)
    grid = axis(snap)
    q_gas = grid["toomre_q_gas"]
    np.testing.assert_allclose(q_gas, ToomreQ(axis, family="gas")(snap)["Q"], rtol=1e-11)

    def sample(particles):
        xy = np.asarray(particles["pos"].in_units("kpc"), dtype=float)[:, :2]
        mass = np.asarray(particles["mass"].in_units("Msol"), dtype=float)
        return np.linalg.norm(xy, axis=1), mass, xy

    rg, mg, _ = sample(snap.gas)
    rs, ms, xy = sample(snap.star)
    vxy = np.asarray(snap.star["vel"].in_units("km s^-1"), dtype=float)[:, :2]
    vr = (xy * vxy).sum(axis=1) / rs
    gravity = units.G.in_units("kpc km^2 s^-2 Msol^-1")
    # Fix the same frequencies, then independently select particles by
    # physical radius and compute both support terms without the bin engine.
    kappa = np.asarray(grid["kappa"].in_units("km s^-1 kpc^-1"))
    reference = []
    for i, frequency in enumerate(kappa):
        inner, outer = i / 2, (i + 1) / 2
        gas = (inner <= rg) & (rg < outer)
        stars = (inner <= rs) & (rs < outer)
        cs = np.sqrt(np.average(sound[gas] ** 2, weights=mg[gas]))
        mean = np.average(vr[stars], weights=ms[stars])
        sigma = np.sqrt(np.average((vr[stars] - mean) ** 2, weights=ms[stars]))
        factor = frequency * (outer**2 - inner**2) / gravity
        a, b = factor * cs / mg[gas].sum(), factor * sigma / ms[stars].sum()
        weight = 2 * cs * sigma / (cs**2 + sigma**2)
        reference.append((a, 1 / (1 / min(a, b) + weight / max(a, b))))

    assert len(reference) == 20 and np.isfinite(reference).all()
    np.testing.assert_allclose(np.column_stack([q_gas, grid["toomre_q_rw"]]), reference, rtol=1e-10)
