"""Masks, registration, mobile boundaries and ambiguous geometry in filament measurements."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.extensions._shared.magnetism import _GAUSS
from pynbodyext.filters import FamilyFilter
from pynbodyext.imaging.image import ImageData
from pynbodyext.properties import (
    FilamentProfile,
    FilamentSkeleton,
    FilamentTransport,
    GridClumps,
    ParticleDeposit,
    PPVCube,
    filament_distance,
    filament_frame,
    filament_graph,
    filament_profile,
    filament_skeleton,
    filament_transport,
    match_filaments,
)


def _line():
    return filament_graph([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]], [[0, 1]])


def _density():
    return SimArray(1.0, "Msol kpc^-3")


def _speed():
    return SimArray([0.0, 0.0, 2.0], "kpc Gyr^-1")


def _field(a):
    return {"axes": tuple("xyz"), "edges": (np.arange(-4.5, 5),) * 3, "values": a}


def test_critical_labels_and_exact_landmark_queries():
    g = filament_graph([[1, 0], [3, 0], [6, 0]], [[0, 1], [1, 2]], critical=["maximum", "saddle", "maximum"])
    assert filament_frame(g)["region"].tolist() == ["node", "saddle", "node"]
    q = filament_distance(g, [2.8, 1], to="saddle")
    np.testing.assert_allclose(q["distance"], np.hypot(0.2, 1))
    assert q["vertex"] == 1
    p = filament_distance(g, [3.5, 0], to="node")
    assert p["vertex"] == 0 and p["tie"]
    assert np.isnan(filament_distance(g, [1, 1], to="junction")["distance"])
    assert filament_distance(g, [4, 0], to="endpoint")["vertex"] == 2
    with pytest.raises(ValueError, match="critical"):
        filament_graph([[0, 0], [2, 0]], [[0, 1]], critical=["maximum", "junction"])


def test_periodic_image_query_crosses_box_and_reports_junction_tie():
    g = filament_graph([[0.3, 0], [9.7, 0], [1.0, 1.0], [1.0, -1.0]], [[0, 1], [2, 0], [0, 3]], boxsize=10)
    q = filament_distance(g, [10.3, 0])
    assert q["tie"] and q["branch"] == 0
    np.testing.assert_allclose(filament_distance(g, [9.8, 0], to="junction")["offset"], [-0.5, 0])
    assert not filament_distance(g, [0.3, 0], branch=1)["tie"]


@pytest.mark.parametrize("method", ["geometric", "ridge", "persistence"])
def test_empty_support_and_masked_field_have_no_contaminating_zero(method):
    grid = _field(np.ma.masked_all((9,) * 3))
    g = filament_skeleton(grid, 0.1, method=method, field="values", scales=1)
    assert g["masked_cells"] == 729
    assert g["vertices"].shape == (0, 3) and g["links"].shape == (0, 2) and g["ends"].shape == (0, 2)
    assert g["branch_ptr"].tolist() == [0]
    assert filament_distance(g, [1, 2, 3])["branch"] == -1
    assert len(match_filaments(g, g, 0.1)["match"]) == 0
    with pytest.raises(ValueError, match="branch"):
        filament_frame(g)


def test_sharing_selections_clump_group_and_signature_snapshots():
    sim = pynbody.new(gas=10, dm=1)
    sim["pos"] = SimArray([[x + 0.5, y, 0.5] for x in range(5) for y in (0.5, 4.5)] + [[2.5, 2.5, 0.5]], "kpc")
    sim["mass"] = SimArray(np.ones(11), "Msol")
    sim["vel"] = SimArray(np.tile([1, 0, 0], (11, 1)), "km s^-1")
    x, y, z = [Bin1D(k, edges=np.arange(6)) for k in "xyz"]
    bins = x @ y @ z
    mass = ParticleDeposit(bins, method="ngp")
    selected = mass.filter(FamilyFilter("gas"))
    groups = GridClumps([0.5], source=selected)
    s = FilamentSkeleton(0.5, source=Pipeline({"grid": selected, "groups": groups}), group=2)
    np.testing.assert_allclose(CalculatorBase.from_key(s.signature_key)(sim)["vertices"][:, 1], 4.5)
    a = SimArray([1000.0, 2000.0], "pc")
    plan = FilamentSkeleton(0.1, method="ridge", scales=a, source=mass)
    a[:] = 0
    assert plan.scales == (1.0, 2.0)
    upstream = Pipeline({"skeleton": s, "density": mass, "velocity": ParticleDeposit(bins, "vel", weight_field="mass")})
    radii = SimArray([0, 100, 200], "pc")
    p = FilamentProfile(radii, source=upstream)
    radii[:] = 0
    q = CalculatorBase.from_key(p.signature_key)
    np.testing.assert_allclose(q.radii, [0, 0.1, 0.2])
    origin = np.array([1.0, 2.0, 3.0])
    flux = FilamentTransport("500 pc", center=origin, source=upstream)
    origin[:] = 0
    assert CalculatorBase.from_key(flux.signature_key).center == (1.0, 2.0, 3.0)


def test_partial_interpolation_preserves_field_masks_and_line_mass_support():
    g = _line()
    a = np.ones((9, 9, 9))
    a[6:] = np.nan
    q = filament_profile(
        g,
        [0, 1, 2, 3],
        density={**_field(a), "density": SimArray(a, "Msol kpc^-3")},
        fields={"Z": _field(SimArray(np.ones_like(a) * 0.01, "1"))},
        keep_samples=True,
    )
    assert np.all(q["coverage"]["density"][:, -1] < 1)
    assert np.all(q["coverage"]["Z"] == 1)
    assert np.isnan(q["line_mass"]).all()
    np.testing.assert_allclose(q["enclosed_line_mass"][:, 1], np.pi)
    assert np.isnan(q["width"]).all()
    assert np.isnan(q["samples"]["density"]).any()


def test_missing_flow_is_undefined_and_zero_field_has_no_direction():
    v = SimArray([0.0, 0.0, np.nan], "km s^-1")
    out = filament_transport(_line(), v, _density(), 0.5, magnetic_field=SimArray(np.zeros(3), _GAUSS))
    assert (out["disk"]["mass"]["coverage"] == 0).all()
    assert np.isnan(out["disk"]["mass"]["net"]).all()
    assert np.isnan(out["side"]["magnetic_alignment"]).all()
    assert (out["side"]["magnetic_coverage"] == 0).all()


def test_per_station_motion_and_momentum_about_a_shifted_origin():
    g = _line()
    moving = SimArray([[0, 0, 0], [0, 0, 2], [0, 0, 4]], "kpc Gyr^-1")
    q = filament_transport(
        g, _speed(), _density(), 0.5, surface_velocity=moving, spacing=2, center=[1, 0, 0], keep_samples=True
    )
    rate = np.array([2, 0, -2]) * np.pi / 4
    np.testing.assert_allclose(q["disk"]["mass"]["net"].in_units("Msol Gyr^-1"), rate, atol=1e-14)
    np.testing.assert_allclose(
        q["disk"]["angular_momentum"]["net"][:, 1].in_units("Msol kpc^2 Gyr^-2"), rate * 2, atol=1e-14
    )
    np.testing.assert_allclose(q["disk"]["spin"]["net"], 0)
    np.testing.assert_allclose(q["disk"]["samples"]["mass"].sum(axis=1), q["disk"]["mass"]["net"])
    assert q["disk"]["momentum"]["inflow"][-1, 2] < 0


def test_curved_strip_area_incidence_and_fold_rejection():
    t = np.arange(64) * 2 * np.pi / 64
    g = filament_graph(
        np.column_stack([4 * np.cos(t), 4 * np.sin(t), t * 0]),
        np.column_stack([np.arange(64), np.roll(np.arange(64), -1)]),
    )
    q = filament_transport(g, _speed(), _density(), 1, keep_samples=True)
    side = q["side"]
    np.testing.assert_allclose(side["area"].sum(), 2 * np.pi * g["length"][0], rtol=1e-13)
    np.testing.assert_allclose(side["samples"]["area"].max() / side["samples"]["area"].min(), 5 / 3, rtol=0.001)
    assert not q["folded"].any()
    folded = filament_transport(g, _speed(), _density(), 5)
    assert folded["folded"].all()
    assert np.isnan(folded["side"]["mass"]["net"]).all()
    assert (folded["side"]["owned_area"] == 0).all()
    assert (folded["disk"]["mass"]["coverage"] == 1).all()


def test_overlap_is_integrated_only_over_owned_area_without_renormalizing():
    g = filament_graph([[0, 0, 0], [0, 0, 4], [1, 0, 0], [1, 0, 4]], [[0, 1], [2, 3]])
    q = filament_transport(g, _speed(), _density(), 1, overlap="nearest", azimuths=64, radial_bins=32)
    area = q["disk"]["owned_area"]
    assert (area < np.pi).all()
    np.testing.assert_allclose(area, np.pi - (np.pi / 3 - np.sqrt(3) / 4), rtol=0.01)
    np.testing.assert_allclose(q["disk"]["mass"]["net"].in_units("Msol Gyr^-1"), 2 * np.asarray(area))
    p = filament_profile(g, [0, 0.25, 1], density=_density(), overlap="nearest")
    assert np.isnan(p["line_mass"]).all()
    assert np.all(p["owned_fraction"][:, -1] < 1)


def test_map_signs_and_vector_components_on_a_reordered_nonuniform_grid():
    g = filament_graph([[0, 0], [0, 2]], [[0, 1]], axes=("x", "z"))
    grid = {
        "axes": ("z", "x"),
        "edges": ([-1, 1, 3], [-2, -1, 1, 3]),
        "values": SimArray(np.broadcast_to([4.0, 5.0, 6.0], (2, 3, 3)), "km s^-1"),
    }
    q = filament_profile(g, [0, 0.25, 0.75], velocity=grid, fields={"vector": grid}, keep_samples=True)
    np.testing.assert_allclose(q["profile"]["axial_velocity"], 6.0)
    np.testing.assert_allclose(q["samples"]["radial_velocity"][0, 1], [4, -4])
    np.testing.assert_allclose(q["profile"]["vector"][0, 2], [4, 5, 6])
    assert np.isnan(q["axis"]["radial_velocity"]).all()
    assert "azimuthal_velocity" not in q["profile"]


def test_reject_ppv_in_all_spatial_consumers():
    x, y = [Bin1D(k, edges=[0, 1, 2]) for k in "xy"]
    sim = pynbody.new(gas=1)
    sim["pos"] = SimArray([[0.5, 0.5, 0.5]], "kpc")
    sim["vel"] = SimArray([[0.0, 0.0, 1.0]], "km s^-1")
    sim["mass"] = SimArray([1.0], "Msol")
    cube = PPVCube(x @ y, [-2.0, 0.0, 2.0])(sim)
    with pytest.raises(ValueError, match="PPV|spatial"):
        filament_skeleton(cube, 0, field="cube")
    with pytest.raises(ValueError, match="PPV|spatial"):
        filament_profile(_line(), [0, 1], fields={"spectra": cube})
    with pytest.raises(ValueError, match="PPV|spatial"):
        filament_transport(_line(), cube, _density(), 1)
    with pytest.raises((ValueError, units.UnitsException)):
        filament_skeleton(ImageData(np.eye(5), extent=(0, 5, 0, 5), x_units="kpc", y_units="km s^-1"), 0.5)


def test_bad_density_hidden_by_interpolation_and_unregistered_spatial_fields():
    a = np.ones((9, 9, 9))
    a[0, 0, 0] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        filament_transport(_line(), _speed(), {**_field(a), "density": SimArray(a, "Msol kpc^-3")}, 1)
    with pytest.raises(ValueError, match="units"):
        filament_transport(_line(), [0, 0, 1], _density(), 1)
    with pytest.raises(ValueError, match="periodic"):
        filament_profile(_line(), [0, 1], fields={"bad": {**_field(a), "periodic": True}})
    with pytest.raises(ValueError, match="positive"):
        filament_transport(_line(), _speed(), _density(), 0)


def test_smoothing_tracks_landmarks_in_the_original_arc_coordinate():
    p = [[x, 0] for x in [0, 0.01, 0.02, 2, 10]]
    g = filament_graph(p, [[0, 1], [1, 2], [2, 3], [3, 4]], critical=["maximum", "none", "saddle", "none", "maximum"])
    f = filament_frame(g, smoothing=1)
    np.testing.assert_allclose(f["position"][:, 0], [0, 2.5, 5, 7.5, 10])
    assert f["vertex"].tolist() == [0, 3, 3, 4, 4]
    fine = filament_frame(g, smoothing=1, spacing=0.01, reverse=True)
    assert fine["region"][-3] == "saddle" and fine["region"][500] == "interior"


def test_moving_control_volume_divergence_and_inertial_momentum():
    p = np.moveaxis(np.indices((9,) * 3), 0, -1) - 4
    drift = np.array([3.0, 4.0, 5.0])
    # Diagonal strain has trace 3.5. The constant drift moves the surface.
    gradient = np.array([-1.0, 0.5, 4.0])
    v = SimArray(p * gradient + drift, "kpc Gyr^-1")
    rho = SimArray(2.0, "Msol kpc^-3")
    q = filament_transport(_line(), _field(v), rho, 1, surface_velocity=SimArray(drift, "kpc Gyr^-1"), spacing=0.25)
    axial = q["disk"]["mass"]["net"].in_units("Msol Gyr^-1")
    side = q["side"]["mass"]["net"].in_units("Msol Gyr^-1")
    np.testing.assert_allclose(axial[-1] - axial[0] + side.sum(), 2 * gradient.sum() * np.pi * 4, rtol=1e-13)
    np.testing.assert_allclose(
        q["disk"]["momentum"]["net"][-1].in_units("Msol kpc Gyr^-2"), axial[-1] * np.array([3.0, 4.0, 21.0])
    )


@pytest.mark.parametrize(
    "name",
    [
        "filament_graph",
        "filament_distance",
        "filament_frame",
        "filament_skeleton",
        "filament_profile",
        "filament_transport",
        "match_filaments",
        "filament_history",
        "FilamentSkeleton",
        "FilamentProfile",
        "FilamentTransport",
    ],
)
def test_public_examples_execute_with_a_shared_particle_selection(name):
    import doctest
    import inspect

    from pynbodyext import properties

    sim = pynbody.new(gas=3)
    sim["pos"] = SimArray([[x, 0.5, 0.5] for x in (0.5, 1.5, 2.5)], "kpc")
    sim["vel"] = SimArray(np.tile([1, 0, 0], (3, 1)), "km s^-1")
    sim["mass"] = SimArray(np.ones(3), "Msol")
    x, y, z = [Bin1D(k, edges=[0, 1, 2, 3]) for k in "xyz"]
    mass = ParticleDeposit(x @ y @ z)
    graph = FilamentSkeleton(0.1, source=mass)
    velocity = ParticleDeposit(x @ y @ z, "vel", weight_field="mass")
    scope = {"sim": sim, "graph": graph, "mass": mass, "velocity": velocity}
    obj = getattr(properties, name)
    test = doctest.DocTestParser().get_doctest(inspect.getdoc(obj), scope, name, inspect.getfile(obj), 0)
    result = doctest.DocTestRunner().run(test)
    assert result.attempted and not result.failed


def test_sliding_floor_uses_arc_weight_and_continuous_window_not_the_peak_half_width():
    g = filament_graph([[0, 0], [1, 0], [4, 0]], [[0, 1], [1, 2]])
    radii = np.array([0, 1, 2, 3, 4, 5])
    # Linear in axial distance, with a V-shaped radial background minimum at r=4.
    values = (np.arange(5)[:, None] + 1) * np.array([8.0, 6.0, 4.0, 2.0, 1.0, 2.0])[abs(np.arange(-5, 6))]
    density = {
        "axes": ("x", "y"),
        "edges": (np.arange(6) - 0.5, np.arange(12) - 5.5),
        "density": SimArray(values, "Msol kpc^-2"),
    }
    p = filament_profile(g, radii, density=density, floor_window="1000 pc")
    np.testing.assert_allclose(p["width"], 4)
    np.testing.assert_allclose(p["branch_density"], [24, 18, 12, 6, 3, 6])
    np.testing.assert_allclose(p["floor_interval"], [3.5, 4.5])
    np.testing.assert_allclose(p["floor_density"], 3.75)
    np.testing.assert_allclose(p["floor_radius"], 2.75)
    # Missing either side invalidates the branch-wide background, even beyond the first crossing.
    density["density"][4, -1] = np.nan
    q = filament_profile(g, radii, density=density, floor_window=1)
    assert np.isnan(q["floor_radius"]) and np.isnan(q["floor_density"])
    np.testing.assert_allclose(q["width"], 4)
    assert q["branch_coverage"][-1] < 1
    with pytest.raises(ValueError, match="floor_window"):
        filament_profile(g, radii, density=density, floor_window=6)


def test_background_and_label_requirements_are_explicit():
    with pytest.raises(ValueError, match="density"):
        filament_profile(_line(), [0, 1], velocity=_speed(), floor_window=1)
    p = filament_profile(_line(), [0, 1], density=_density(), floor_window=0.25)
    assert np.isnan(p["floor_radius"])
    np.testing.assert_allclose(p["floor_density"], 1)
    mass = ParticleDeposit(Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1]))
    src = Pipeline({"skeleton": FilamentSkeleton(0.5, source=mass), "density": mass})
    plan = FilamentProfile([0, 1], floor_window="100 pc", source=src)
    np.testing.assert_allclose(CalculatorBase.from_key(plan.signature_key).floor_window, 0.1)


def test_combined_products_share_deposition_after_portable_reconstruction(monkeypatch):
    sim = pynbody.new(gas=3)
    sim["pos"] = SimArray([[x, 0.5, 0.5] for x in (0.5, 1.5, 2.5)], "kpc")
    sim["vel"] = SimArray(np.tile([1.0, 0, 0], (3, 1)), "km s^-1")
    sim["mass"] = SimArray(np.ones(3), "Msol")
    x, y, z = [Bin1D(k, 0, 3, 3, units="kpc") for k in "xyz"]
    bins = x @ y @ z
    gas = FamilyFilter("gas")
    m = ParticleDeposit(bins).filter(gas)
    v = ParticleDeposit(bins, "vel", weight_field="mass").filter(gas)
    g = FilamentSkeleton(0.1, source=m)
    fields = Pipeline({"skeleton": g, "density": m, "velocity": v})
    plan = Pipeline(
        {
            "graph": g,
            "profiles": FilamentProfile([0, 0.1], source=fields),
            "rates": FilamentTransport(0.1, source=fields),
        }
    )
    calls = []
    original = ParticleDeposit.calculate

    def counted(self, *args, **kw):
        calls.append(self)
        return original(self, *args, **kw)

    monkeypatch.setattr(ParticleDeposit, "calculate", counted)
    actual = CalculatorBase.from_key(plan.signature_key)(sim)
    assert len(calls) == 2
    np.testing.assert_allclose(actual["profiles"]["frame"]["length"], actual["graph"]["length"][0])
    assert actual["rates"]["disk"]["mass"]["net"].shape == (3,)


def test_repeated_large_fields_use_unnamed_combination_even_below_cache_threshold():
    sim = pynbody.new(gas=3)
    sim["pos"] = SimArray([[x, 0.5, 0.5] for x in (0.5, 1.5, 2.5)], "kpc")
    sim["vel"] = SimArray(np.tile([1.0, 0, 0], (3, 1)), "km s^-1")
    sim["mass"] = SimArray(np.ones(3), "Msol")
    x, y, z = [Bin1D(k, 0, 3, 3, units="kpc") for k in "xyz"]
    m = ParticleDeposit(x @ y @ z)
    v = ParticleDeposit(x @ y @ z, "vel", weight_field="mass")
    c = GridClumps([0.2], source=m)
    g = FilamentSkeleton(0.1, source=m & c, group=1)
    fields = g & m & v
    f = FilamentProfile([0, 0.1], source=fields)
    p = FilamentTransport(0.1, source=fields)
    names = ["skeleton", "extra"]
    extra = FilamentProfile([0, 0.1], source=g & m, input_names=names)
    names[1] = "overwritten"
    both = Pipeline({"graph": g, "profiles": f, "rates": p, "aux": extra})
    q = CalculatorBase.from_key(both.signature_key).run(sim, cache_small_value_bytes=1).value
    assert q["graph"]["length"].tolist() == [2]
    assert q["rates"]["disk"]["mass"]["net"].shape == (3,)
    np.testing.assert_allclose(q["aux"]["axis"]["extra"], 1)
    np.testing.assert_allclose(q["profiles"]["axis"]["density"], 1)
    with pytest.raises(ValueError, match="input_names"):
        FilamentProfile([0, 1], source=g & m, input_names=("skeleton", "skeleton"))
    with pytest.raises(ValueError, match="input_names"):
        FilamentTransport(0.1, source=fields, input_names=("skeleton", "velocity"))(sim)


def test_periodic_profiles_follow_physical_units_after_graph_conversion():
    g = filament_graph([[8, 5, 5], [9, 5, 5], [1, 5, 5]], [[0, 1], [1, 2]], boxsize=10)
    for key in ("vertices", "boxsize", "length"):
        g[key] = g[key].in_units("pc")
    e = SimArray(np.arange(11) * 1000.0, "pc")
    data = {
        "axes": ("z", "x", "y"),
        "edges": (e,) * 3,
        "periodic": True,
        "density": SimArray(np.broadcast_to((np.arange(10) + 1)[None, :, None], (10, 10, 10)), "Msol kpc^-3"),
    }
    q = filament_profile(g, [0, 0.5], density=data, spacing=1)
    np.testing.assert_allclose(q["frame"]["position"][:, 0], [8, 9, 10, 11])
    np.testing.assert_allclose(q["axis"]["density"], [8.5, 9.5, 5.5, 1.5])
    assert np.all(q["coverage"]["density"] == 1)


def test_cosmological_scalar_grid_uses_physical_axes_and_field_context():
    sim = pynbody.new(gas=1)
    sim.properties.update(a=0.5, h=0.25)
    edges = SimArray(np.arange(6, dtype="f4"), "kpc a h^-1", sim=sim)
    raw = np.full((5, 5), 4.0)
    raw[:, 2] = 12.0
    field = SimArray(raw, "Msol kpc^-2 a^-2 h", sim=sim)
    grid = {"axes": ("x", "y"), "edges": (edges, edges), "density": field}
    g = filament_skeleton(grid, "8 Msol kpc^-2")
    np.testing.assert_allclose(g["length"], [8])
    np.testing.assert_allclose(g["height"].in_units("Msol kpc^-2"), 12)
    v = filament_profile(g, [0, 2], density=grid, fields={"tracer": grid}, field_keys={"tracer": "density"})
    np.testing.assert_allclose(v["line_mass"].in_units("Msol kpc^-1"), 32)
    np.testing.assert_allclose(v["axis"]["tracer"].in_units("Msol kpc^-2"), 12)


def test_velocity_edges_override_a_mislabelled_spatial_cube():
    cube = {
        **_field(SimArray(np.ones((9, 9, 9)), "Msol kpc^-3")),
        "velocity_edges": SimArray(np.linspace(-45, 45, 10), "km s^-1"),
    }
    with pytest.raises(ValueError, match="PPV"):
        filament_skeleton(cube, 0.5, field="values")
    with pytest.raises(ValueError, match="PPV"):
        filament_transport(_line(), _speed(), cube, 1, field_keys={"density": "values"})


def test_map_mask_orientation_masked_values_and_independent_profile_fields():
    data = np.full((6, 10), 1.0)
    data[2] = 4.0
    data[4] = 6.0
    mask = np.zeros(data.shape, dtype=bool)
    mask[2, 1:9] = True
    image = ImageData(data, extent=(0, 10, 0, 6), x_units="kpc", y_units="kpc", units="Msol kpc^-2")
    g = filament_skeleton(image, 2, mask=mask)
    np.testing.assert_allclose(g["vertices"][:, 1], 2.5)
    p = filament_profile(g, [0, 1], density=image, fields={"constant": 0.01})
    np.testing.assert_allclose(p["line_mass"], 5)
    np.testing.assert_allclose(p["width"], 4 / 3)
    np.testing.assert_allclose(p["profile"]["constant"], 0.01)
    with pytest.raises(ValueError, match="mask"):
        filament_skeleton(image, 2, mask=mask.T)
    with pytest.raises(ValueError, match="spatial"):
        filament_skeleton(ImageData(data), 2)


def test_smoothing_a_winding_branch_preserves_length_and_periodic_sign():
    x = np.arange(12)
    pos = np.stack((x, np.full_like(x, 2), np.full_like(x, 5)), axis=-1)
    graph = filament_graph(pos, np.stack((x, np.roll(x, 1)), axis=1), boxsize=[12, 9, 11])
    for reverse in (False, True):
        frame = filament_frame(graph, smoothing=1.2, spacing=0.5, reverse=reverse)
        np.testing.assert_allclose(frame["ds"], 0.5)
        np.testing.assert_allclose(frame["tangent"][:, 0], -1 if reverse else 1)
        np.testing.assert_allclose(frame["curvature"], 0, atol=1e-14)
        assert len(frame["s"]) == 24
    with pytest.raises(ValueError, match="periodic"):
        filament_profile(graph, [0, 4.5], density=_density())
    assert np.isnan(filament_distance(graph, [2, 2, 5], branch=0, to="endpoint")["distance"])


def test_combined_inputs_and_missing_measurements_have_clear_errors():
    m = ParticleDeposit(Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1]))
    with pytest.raises(ValueError, match="skeleton"):
        FilamentProfile([0, 1], source=m).process({"density": _density()})
    with pytest.raises(ValueError, match="velocity"):
        FilamentTransport(0.5, source=m).process((_line(), _density()))
    with pytest.raises(ValueError, match="skeleton"):
        FilamentTransport(0.5, source=m).process({"density": _density(), "velocity": _speed()})
    with pytest.raises(ValueError, match="input"):
        FilamentTransport(0.5, source=m).process(
            {"density": _density(), "skeleton": _line(), "velocity": _speed(), "typo": 1}
        )


def test_unit_bearing_threshold_background_and_field_keys_are_replayable_snapshots():
    x, y, z = [Bin1D(k, 0, 3, 3, units="kpc") for k in "xyz"]
    m = ParticleDeposit(x @ y @ z)
    cut = SimArray(0.7, "Msol kpc^-3")
    bg = SimArray(0.1, "Msol kpc^-3")
    keys = {"temp": "temperature"}
    g = FilamentSkeleton(cut, source=m)
    fields = Pipeline({"skeleton": g, "density": m, "temp": m})
    p = FilamentProfile([0, 0.5], background=bg, spacing="25 pc", field_keys=keys, source=fields)
    bg[...] = 33
    cut[...] = 44
    keys["temp"] = "velocity"
    new = CalculatorBase.from_key(p.signature_key)
    assert new.field_keys == {"temp": "temperature"}
    np.testing.assert_allclose(new.background.in_units("Msol kpc^-3"), 0.1)
    np.testing.assert_allclose(new.source.outputs["skeleton"].threshold.in_units("Msol kpc^-3"), 0.7)
    assert new.spacing == pytest.approx(0.025)


def test_station_blocks_keep_global_frame_motion_ownership_and_all_samples(monkeypatch):
    from pynbodyext.extensions.postprocessors import _filament_fields, filament_transport as implementation

    t = np.linspace(0, 1.5, 17)
    curve = np.column_stack((2 * np.cos(t), 2 * np.sin(t), t / 2))
    secondary = curve + [0.0, 0.0, 0.65]
    links = np.column_stack((np.arange(16), np.arange(1, 17)))
    g = filament_graph(np.vstack((curve, secondary)), np.vstack((links, links + 17)))
    v = SimArray(np.linspace([0, 0, 0], [2, 1, -1], 17), "km s^-1")
    args = {
        "radius": 0.5,
        "overlap": "nearest",
        "surface_velocity": v,
        "magnetic_field": SimArray([0.1, 2, 1], _GAUSS),
        "azimuths": 8,
        "radial_bins": 3,
        "keep_samples": True,
        "smoothing": 0.2,
    }
    expected = filament_transport(g, _speed(), _density(), **args)
    sizes = []
    original = implementation._advective_fluxes

    def inspect(positions, *a, **kw):
        sizes.append(len(positions))
        return original(positions, *a, **kw)

    monkeypatch.setattr(implementation, "_advective_fluxes", inspect)
    monkeypatch.setattr(_filament_fields, "_MAX_SECTION_NODES", 100)
    actual = filament_transport(g, _speed(), _density(), **args)
    assert len(sizes) > 2 and max(sizes) <= 100

    def compare(x, y):
        if isinstance(x, dict):
            assert x.keys() == y.keys()
            for k in x:
                compare(x[k], y[k])
        elif isinstance(x, np.ndarray):
            assert getattr(x, "units", None) == getattr(y, "units", None)
            if x.dtype.kind in "biuf":
                np.testing.assert_allclose(x, y, equal_nan=True, atol=1e-14, rtol=1e-13)
            else:
                np.testing.assert_array_equal(x, y)
        else:
            assert x == y

    compare(actual, expected)


def test_profile_blocks_bound_interpolation_and_preserve_branch_statistics(monkeypatch):
    from pynbodyext.extensions.postprocessors import _filament_fields as fields

    calls = []
    sample = fields.sample_grid

    def measured(grid, points, *args, **kwargs):
        calls.append(np.prod(points.shape[:-1]))
        return sample(grid, points, *args, **kwargs)

    monkeypatch.setattr(fields, "sample_grid", measured)
    r = np.linspace(0, 2, 65)
    centers = np.arange(-4, 5)
    x, y, z = np.meshgrid(centers, centers, centers, indexing="ij")
    rho = _field(SimArray(5 - np.abs(x) - np.abs(y) + 0.5 * z + 6, "Msol kpc^-3"))
    temp = _field(SimArray(np.stack((x, y, z), axis=-1), "K"))
    n = 33
    sequence = SimArray(np.arange(n * len(r) * 32, dtype=float), "1")
    p = filament_profile(
        _line(),
        r,
        spacing=4 / (n - 1),
        density=rho,
        velocity=_speed(),
        field_keys={"density": "values"},
        fields={"T": temp, "sample": sequence},
        floor_window=0.5,
        keep_samples=True,
    )
    assert len(calls) > 2 and max(calls) <= 32768
    np.testing.assert_allclose(p["axis"]["T"][:, 2], np.linspace(0, 4, n))
    np.testing.assert_allclose(p["samples"]["sample"], sequence.reshape(n, len(r), 32))
    np.testing.assert_allclose(p["profile"]["axial_velocity"].in_units("kpc Gyr^-1"), 2)
    theta = np.arange(32) * (2 * np.pi / 32)
    slope = np.mean(np.abs(np.cos(theta)) + np.abs(np.sin(theta)))
    np.testing.assert_allclose(p["branch_density"], 12 - slope * r)
    np.testing.assert_allclose(p["floor_interval"], [1.5, 2])
    np.testing.assert_allclose(p["floor_density"], 12 - slope * 1.75)
    np.testing.assert_allclose(p["branch_coverage"], 1)


def test_uniform_throughflow_balances_opposite_sides_to_roundoff():
    q = filament_transport(
        _line(),
        SimArray([30.0, -11.0, 8.0], "km s^-1"),
        _density(),
        2.0,
        surface_velocity=SimArray([0.0, -9.0, 1.0], "km s^-1"),
        spacing=0.02,
    )
    for term in ("mass", "kinetic", "momentum"):
        side = q["side"][term]
        gross = abs(np.asarray(side["outflow"])) + abs(np.asarray(side["inflow"]))
        assert np.all(gross > 0)
        assert np.max(abs(np.asarray(side["net"])) / gross) < 10 * np.finfo(float).eps


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("angles", [5, 8])
def test_reversing_a_curved_branch_preserves_sample_support_and_flux_parity(closed, angles):
    points = [[-2, -1, 0], [-1, 1, 0], [1, 2, 1], [2, 0, 2], [1, -2, 0]]
    links = [[0, 1], [1, 2], [2, 3], [3, 4]] + ([[4, 0]] if closed else [])
    g = filament_graph(points, links)
    x, y, z = np.indices((9, 9, 9), dtype=float) - 4
    v = _field(SimArray(np.stack([x * z + 3, y - x, x * y], axis=-1), "km s^-1"))
    density = 1 + x**2 + 2 * y**2 + z**2
    density[4, 5, 4] = np.nan
    rho = {**_field(density), "density": SimArray(density, "Msol kpc^-3")}
    options = {"spacing": 0.32, "smoothing": 0.8, "azimuths": angles, "keep_samples": True}
    forward, back = (filament_transport(g, v, rho, 0.65, reverse=rev, **options) for rev in (False, True))
    order = np.arange(len(forward["frame"]["s"]))[::-1]
    if closed:
        order = np.roll(order, 1)
    for part, sign in (("side", 1), ("disk", -1)):
        a, b = forward[part], back[part]
        np.testing.assert_allclose(b["mass"]["coverage"], a["mass"]["coverage"][order], atol=1.0e-14)
        for name in ("mass", "momentum", "angular_momentum", "spin"):
            factor = -sign if name == "spin" else sign
            np.testing.assert_allclose(b[name]["net"], factor * a[name]["net"][order], rtol=1e-11, atol=1e-20)
        np.testing.assert_allclose(
            b["mass"]["inflow"], sign * a["mass"]["inflow" if sign == 1 else "outflow"][order], atol=1e-20
        )
        azimuth = (-np.arange(angles)) % angles

        def nodes(q):
            return np.asarray(q["samples"]["position"]).reshape(len(order), -1, angles, 3)

        np.testing.assert_array_equal(nodes(b), nodes(a)[order][:, :, azimuth])
    p, q = (
        filament_profile(g, [0, 0.25, 0.65], density=rho, velocity=v, reverse=rev, **options) for rev in (False, True)
    )
    for name, factor in (("density", 1), ("axial_velocity", -1), ("radial_velocity", 1), ("azimuthal_velocity", -1)):
        np.testing.assert_allclose(q["profile"][name], factor * p["profile"][name][order], atol=1e-13)


@pytest.mark.parametrize("closed", [False, True])
def test_reversing_a_periodic_path_keeps_the_first_image_and_station_weights(closed):
    points = [[1, 1, 0], [4, 2, 0], [7, 1, 1], [9, 0, 0], [0.5, 1, 1]]
    links = [[0, 1], [1, 2], [2, 3], [3, 4]] + ([[4, 0]] if closed else [])
    g = filament_graph(points, links, boxsize=[10, 20, 30])
    f, r = (filament_frame(g, reverse=rev) for rev in (False, True))
    order = [0, 4, 3, 2, 1] if closed else [4, 3, 2, 1, 0]
    target = np.asarray(f["position"])[order].copy()
    target[int(closed) :, 0] -= 10
    np.testing.assert_allclose(r["position"], target)
    np.testing.assert_allclose(r["normal"], f["normal"][order], atol=1.0e-14)
    np.testing.assert_allclose(r["binormal"], -f["binormal"][order], atol=1.0e-14)
    np.testing.assert_allclose(r["ds"], f["ds"][order])
    np.testing.assert_allclose(r["s"][int(closed) :], f["length"] - f["s"][order[int(closed) :]])


def test_reversing_at_the_midpoint_keeps_the_same_landmark_label():
    g = filament_graph([[0, 0], [1, 0]], [[0, 1]], critical=["saddle", "maximum"])
    f, r = (filament_frame(g, spacing=0.5, reverse=rev) for rev in (False, True))
    np.testing.assert_array_equal(r["region"], f["region"][::-1])
    np.testing.assert_allclose(r["normal"], -f["normal"][::-1])


@pytest.mark.parametrize("image", [False, True])
def test_field_epoch_applies_to_threshold_and_background_in_the_same_units(image):
    sim = pynbody.new(gas=1)
    sim.properties.update(a=0.5, h=0.5)
    edges = SimArray(np.arange(7), "kpc a h^-1", sim=sim)
    raw = np.full((6, 6), 4.0)
    raw[:, 2] = 12.0
    u = "Msol kpc^-2 a^-2 h"
    field = SimArray(raw, u, sim=sim)
    grid = {"axes": ("x", "y"), "edges": (edges, edges), "rho": field}
    data = ImageData(field.T, x_edges=edges, y_edges=edges) if image else grid
    g = filament_skeleton(data, "8 " + u, field="rho")
    np.testing.assert_allclose(g["threshold"].in_units("Msol kpc^-2"), 16)
    np.testing.assert_allclose(g["height"].in_units("Msol kpc^-2"), 24)
    opts = {"density": data, "field_keys": {"density": "rho"}}
    p = filament_profile(g, [0, 1], background="4 " + u, **opts)
    np.testing.assert_allclose(p["background"].in_units("Msol kpc^-2"), 8)
    np.testing.assert_allclose(p["width"], 1)
    other = pynbody.new(gas=1)
    other.properties.update(a=1.0, h=0.5)
    bad = SimArray(2.0, u, sim=other)
    with pytest.raises(ValueError, match="Conflicting"):
        filament_skeleton(data, bad, field="rho")
    with pytest.raises(ValueError, match="Conflicting"):
        filament_profile(g, [0, 1], background=bad, **opts)


def test_masked_image_gap_excludes_hidden_pixels_from_spines_and_apertures():
    raw = np.ma.array(np.ones((5, 11), dtype=np.int32), mask=False)
    raw[2, :] = 4
    raw[2, 5] = 999
    raw.mask[2, 5] = True
    image = ImageData(raw, extent=(0, 11, 0, 5), x_units="kpc", y_units="kpc", units="Msol kpc^-2")
    g = filament_skeleton(image, 2)
    assert g["masked_cells"] == 1
    np.testing.assert_allclose(g["length"], [4, 4])
    axis = filament_graph([[0.5, 2.5], [10.5, 2.5]], [[0, 1]])
    q = filament_profile(axis, [0, 1], spacing=1, density=image)
    np.testing.assert_allclose(q["line_mass"][[4, 6]], 5)
    assert q["coverage"]["density"][5, 0] == 0 and np.isnan(q["line_mass"][5])
