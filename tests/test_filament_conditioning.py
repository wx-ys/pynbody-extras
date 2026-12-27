"""Scientific invariance and support near geometric and numerical limits."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.properties import (
    filament_distance,
    filament_frame,
    filament_graph,
    filament_profile,
    filament_skeleton,
    filament_transport,
    match_filaments,
)


def _cycle(n, radius, shift):
    t = 2 * np.pi * np.arange(n) / n
    vertices = radius * np.column_stack((np.cos(t), np.sin(t), np.zeros(n))) + shift
    return filament_graph(vertices, np.column_stack((np.arange(n), np.roll(np.arange(n), -1))))


@pytest.mark.parametrize("n,shift", [(64, 0.0), (256, 0.0), (128, 50000.0)])
def test_focal_radius_is_excluded_everywhere_on_a_circle(n, shift):
    graph = _cycle(n, 4.0, shift)
    density = SimArray(2.0, "Msol kpc^-3")
    velocity = SimArray([1.0, 0.0, 3.0], "km s^-1")
    q = filament_transport(graph, velocity, density, 4.0, radial_bins=1, azimuths=8)
    assert q["folded"].all()
    assert (q["side"]["owned_area"] == 0).all()
    assert np.isnan(q["side"]["mass"]["net"]).all()
    assert (q["disk"]["mass"]["coverage"] == 1).all()
    p = filament_profile(graph, [0.0, 3.9999, 4.0], density=density, floor_window=1.0)
    assert not p["folded"][:, :2].any()
    assert p["folded"][:, 2].all()
    assert np.isnan(p["floor_density"])
    np.testing.assert_allclose(p["branch_coverage"], [1.0, 1.0, 0.0])


def test_sliding_floor_retains_faint_interval_between_bright_structures():
    g = filament_graph([[0.0, 0.0], [1.0, 0.0]], [[0, 1]])
    profile = np.array([8.0, 3.0, 1.0, 1.0, 2.0, 1.0e20])
    source = {
        "axes": ("x", "y"),
        "edges": (np.arange(3) - 0.5, np.arange(12) - 5.5),
        "density": SimArray(np.tile(profile[abs(np.arange(-5, 6))], (2, 1)), "Msol kpc^-2"),
    }
    p = filament_profile(g, np.arange(6.0), density=source, floor_window=1.0)
    assert p["floor_density"] == pytest.approx(1.0)
    np.testing.assert_allclose(p["floor_interval"], [2.0, 3.0])
    assert p["floor_radius"] == pytest.approx(1.5)
    # A minimum within a single interval, plus a bright outer edge, cannot
    # be recovered by subtracting two large suffixes of the radial integral.
    short = filament_profile(g, np.arange(6.0), density=source, floor_window=0.25)
    assert short["floor_density"] == pytest.approx(1.0)


@pytest.mark.parametrize("box", [None, 100.0])
def test_endpoint_projection_is_exact_after_translation(box):
    x = 50000.0 + np.arange(8) * 0.1
    vertices = np.column_stack((x, np.zeros_like(x)))
    graph = filament_graph(vertices, np.column_stack((np.arange(7), np.arange(1, 8))), boxsize=box)
    query = filament_distance(graph, vertices)
    np.testing.assert_array_equal(query["distance"], np.zeros(len(x)))
    np.testing.assert_array_equal(query["offset"], np.zeros_like(vertices))
    np.testing.assert_array_equal(query["closest"], vertices)


def test_zero_curvature_for_short_intervals_after_long_straight_sections():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0e6, 0.0, 0.0], [1.0e6, 1.0e-3, 0.0], [1.0e6, 1.1e-3, 0.0], [1.0e6, 1.2e-3, 0.0]]
    )
    graph = filament_graph(positions, [[0, 1], [1, 2], [2, 3], [3, 4]])
    f = filament_frame(graph)
    np.testing.assert_allclose(f["curvature"][2:], 0, atol=1.0e-11)
    np.testing.assert_allclose(f["ds"][2:], [5.5e-4, 1.0e-4, 5.0e-5], rtol=1.0e-12, atol=0.0)


def test_local_spin_and_angular_momentum_keep_the_small_physical_arm():
    # Input values are prescribed at all nodes. Translating the coordinates
    # cannot change their physical moment arms relative to the station.
    def measure(shift):
        g = filament_graph(shift + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]]), [[0, 1]])
        return filament_transport(
            g,
            SimArray([2.0, -4.0, 3.0], "km s^-1"),
            SimArray(2.0, "Msol kpc^-3"),
            0.001,
            center=np.full(3, shift),
            azimuths=7,
            radial_bins=2,
            keep_samples=True,
        )

    here, far = measure(0.0), measure(1.0e7)
    for patch in ("disk", "side"):
        for field in ("spin", "angular_momentum"):
            a = np.asarray(here[patch]["samples"][field])
            b = np.asarray(far[patch]["samples"][field])
            np.testing.assert_allclose(b, a, rtol=1.0e-12, atol=1.0e-13 * np.max(abs(a)))


@pytest.mark.parametrize("mode", ["distance", "match"])
def test_remote_long_segment_does_not_force_all_pairs(monkeypatch, mode):
    from pynbodyext.kernels import filament_matching, filaments

    n = 256
    vertices = np.column_stack([np.arange(n + 1), np.zeros(n + 1)])
    links = np.column_stack([np.arange(n), np.arange(1, n + 1)])
    a = filament_graph(vertices, links)
    b = filament_graph(np.vstack([vertices, [[1.0e4, 2.0e4], [2.0e4, 2.0e4]]]), np.vstack([links, [n + 1, n + 2]]))
    calls = 0
    project = filaments._project

    def counted(q, *args):
        nonlocal calls
        calls += q.size // 2
        return project(q, *args)

    monkeypatch.setattr(filaments, "_project", counted)
    monkeypatch.setattr(filament_matching, "_project", counted)
    if mode == "distance":
        result = filament_distance(b, vertices[:-1] + [0.1, 0.2])
        np.testing.assert_allclose(result["distance"], 0.2)
        np.testing.assert_array_equal(result["segment"], np.arange(n))
    else:
        result = match_filaments(a, b, 0.5, spacing=1.0e4, min_coverage=1)
        np.testing.assert_array_equal(result["coverage"], [[1.0, 1.0]])
        np.testing.assert_array_equal(result["match"], [0])
    # Bound the actual projection work rather than timing the host.
    assert calls < 32 * n


@pytest.mark.parametrize("box", [None, 1000.0])
def test_long_and_short_segments_compete_at_a_bend_and_across_branches(box):
    ref = filament_graph([[0.4, -0.1], [0.6, -0.1]], [[0, 1]], boxsize=box)
    g = filament_graph([[0, 0], [0.4, 0], [0.4, 100], [-50, 0], [50, 0]], [[0, 1], [1, 2], [3, 4]], boxsize=box)
    q = filament_distance(g, [[0.2, -0.1], [0.5, 1.0]])
    np.testing.assert_array_equal(q["tie"], [True, False])
    np.testing.assert_array_equal(q["segment"], [0, 1])
    # The forward probe projects onto the shared corner of links 0 and 1.
    # Its weight belongs only to link 0 even if they use different bounds.
    pairs = match_filaments(ref, g, 1.0, spacing=200.0, min_coverage=0)["pairs"]
    np.testing.assert_allclose(pairs["coverage"], [[1.0, 0.4 / 100.4], [1.0, 1.0]])
    np.testing.assert_allclose(pairs["alignment"], 1.0)
    expected = (0.2 * np.hypot(0.1, 0.1) + 0.4 * np.hypot(0.2, 0.1)) / 0.6
    assert pairs["distance"][0] == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["match", "frame"])
def test_spacing_that_cannot_index_distinct_subdivisions_is_rejected(mode):
    g = filament_graph([[0.0, 0.0], [1.0, 0.0]], [[0, 1]])
    with np.errstate(all="raise"), pytest.raises(ValueError, match="spacing"):
        if mode == "match":
            match_filaments(g, g, 1, spacing=1.0e-25)
        else:
            filament_frame(g, spacing=1.0e-25)


@pytest.mark.parametrize("periodic", [False, True])
def test_persistence_block_boundaries_do_not_change_plateau_merges(monkeypatch, periodic):
    from pynbodyext.kernels import _filament_detection as detection
    from pynbodyext.properties import filament_skeleton

    rng = np.random.default_rng(105)
    field = rng.integers(0, 5, size=(10, 11, 12)).astype(float)
    field[3:6, :, :] = np.nan
    field[8:, :, :] = np.nan
    field[6:8, :, 6] = 2
    field[0, 1, 1] = 9
    field[2, 6, 8] = 8
    field[6, 1, 7] = 7
    field[7, 8, 1] = 8
    grid = {
        "axes": tuple("xyz"),
        "edges": tuple(np.arange(n + 1) for n in field.shape),
        "density": field,
        "periodic": periodic,
    }

    def forest():
        return filament_skeleton(grid, 0, method="persistence", persistence=1.0)

    one = forest()
    assert len(np.unique(one["component"])) == 2
    assert np.count_nonzero(one["pairs"]["selected"]) >= 2
    assert len(one["links"]) == len(one["vertices"]) - 2
    assert np.count_nonzero(one["critical"] == "maximum") == 2 + np.count_nonzero(one["pairs"]["selected"])
    monkeypatch.setattr(detection, "_BLOCK_SIZE", 19)
    many = forest()
    for k in ("cell", "critical", "links", "length", "component", "thick", "degree", "branch_vertices"):
        np.testing.assert_array_equal(many[k], one[k])
    for k, v in one["pairs"].items():
        np.testing.assert_array_equal(many["pairs"][k], v)


@pytest.mark.parametrize("method", ["cic", "ngp"])
def test_strided_masked_grid_keeps_hidden_units_and_channel_masks(method):
    from pynbodyext.properties import sample_grid

    raw = SimArray(np.arange(48).reshape(3, 4, 2, 2), "K").transpose(2, 0, 1, 3)
    mask = np.zeros(raw.shape, dtype=bool, order="F")
    mask[0, 1, 2, 1] = True
    grid = {"edges": tuple(np.arange(n + 1) for n in raw.shape[:3]), "values": np.ma.array(raw, mask=mask)}
    got = sample_grid(grid, [[0.5, 1.5, 2.5], [1.5, 1.5, 2.5], [1.0, 1.5, 2.5]], method=method)
    expected = np.array([raw[0, 1, 2], raw[1, 1, 2], raw[1, 1, 2]], float)
    expected[0, 1] = np.nan
    if method == "cic":
        expected[2] = expected[:2].mean(axis=0)
    np.testing.assert_allclose(got.in_units("K"), expected, equal_nan=True)


def test_missing_constant_fields_and_tracers_do_not_leak_hidden_values():
    g = filament_graph([[0, 0, 0], [0, 0, 1]], [[0, 1]])
    p = filament_profile(
        g,
        [0, 0.25],
        fields={"A": np.ma.masked, "B": np.ma.array(7.0, mask=True), "T": np.ma.array(SimArray(99.0, "K"), mask=True)},
    )
    for key in ["A", "B", "T"]:
        assert (p["coverage"][key] == 0).all()
        assert np.isnan(p["profile"][key]).all()
    assert np.isnan(p["axis"]["T"].in_units("K")).all()


def test_masked_physical_columns_are_valid_missing_samples_in_both_budgets():
    from pynbodyext.properties import surface_transport, triangular_surface

    g = filament_graph([[0, 0, 0], [0, 0, 1]], [[0, 1]])
    v = SimArray([1.0, 2.0, 3.0], "km s^-1")
    rho = np.ma.array(SimArray(123.0, "Msol kpc^-3"), mask=True)
    f = filament_transport(g, v, rho, 0.25)
    for patch in ("disk", "side"):
        assert (f[patch]["mass"]["coverage"] == 0).all()
        assert np.isnan(f[patch]["mass"]["net"]).all()
    mesh = triangular_surface([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    s = surface_transport(mesh, v, rho)
    assert s["mass"]["coverage"] == 0
    assert np.isnan(s["mass"]["net"])


def test_masked_temperature_converts_the_same_way_on_a_grid_or_as_a_constant():
    import pynbody

    sim = pynbody.new(gas=1)
    sim.properties.update(a=0.25, h=0.7)
    g = filament_graph([[0, 0, 0], [0, 0, 1]], [[0, 1]])
    t = SimArray(12.0, "K a", sim=sim)
    field = np.ma.array(SimArray(np.full((4,) * 3, 12.0), "K a", sim=sim), mask=False)
    grid = {"axes": tuple("xyz"), "edges": (np.arange(5) - 2,) * 3, "values": field}
    p = filament_profile(g, [0, 0.25], fields={"A": t, "B": np.ma.array(t, mask=False), "C": grid})
    for key in "ABC":
        np.testing.assert_allclose(p["profile"][key].in_units("K"), 3.0)


@pytest.mark.parametrize("plan_type", ["skeleton", "profile"])
def test_snapshot_bound_scalar_replay_preserves_the_original_epoch(plan_type):
    import pynbody

    from pynbodyext.calculate import Bin1D, CalculatorBase
    from pynbodyext.properties import FilamentProfile, FilamentSkeleton, ParticleDeposit

    sim = pynbody.new(gas=1)
    sim.properties.update(a=0.25, h=0.5)
    bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2])
    deposit = ParticleDeposit(bins)
    key = "threshold" if plan_type == "skeleton" else "background"
    grid = {
        "axes": tuple("xy"),
        "edges": (np.arange(5) - 0.5,) * 2,
        "density": SimArray(np.full((4, 4), 9.0), "Msol kpc^-2"),
    }
    inputs = (
        grid if plan_type == "skeleton" else {"density": grid, "skeleton": filament_graph([[1, 1], [2, 1]], [[0, 1]])}
    )

    def build():
        cut = SimArray(8.0, "Msol kpc^-2 a", sim=sim)
        if plan_type == "skeleton":
            return FilamentSkeleton(cut, source=deposit)
        return FilamentProfile([0.0, 0.5], background=cut, source=deposit)

    plan = build()
    signature = plan.signature_key
    sim.properties["a"] = 0.5
    other = build()
    assert signature != other.signature_key
    replay = CalculatorBase.from_key(signature)
    assert replay.signature_key == signature
    for actual in (plan, replay):
        assert actual.process(inputs)[key].in_units("Msol kpc^-2") == pytest.approx(2.0)
    assert other.process(inputs)[key].in_units("Msol kpc^-2") == pytest.approx(4.0)
    grid["density"] = SimArray(np.full((4, 4), 9.0), "Msol kpc^-2 a", sim=sim)
    for actual in (plan, replay):
        with pytest.raises(ValueError, match="Conflicting"):
            actual.process(inputs)


def test_detached_cut_calibration_and_conflicting_or_invalid_metadata():
    from pynbodyext.properties import filament_skeleton

    grid = {"axes": tuple("xy"), "edges": (np.arange(6),) * 2, "density": SimArray(7.0 * np.eye(5), "Msol kpc^-2")}
    context = {"a": 0.5, "h": 0.75}
    g = filament_skeleton(grid, "8 Msol kpc^-2 a h^-1", cut_context=context)
    assert float(g["threshold"]) == pytest.approx(8 * 0.5 / 0.75)
    p = filament_profile(g, [0.0, 0.5], density=grid, background="3 Msol kpc^-2 a h^-1", cut_context=context)
    assert float(p["background"]) == pytest.approx(2.0)
    for bad in ({"a": -1.0}, {"h": np.inf}, {"unknown": 0.2}):
        with pytest.raises(ValueError):
            filament_skeleton(grid, 1.0, cut_context=bad)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("spacing", [None, 0.05])
@pytest.mark.parametrize("uniform", [True, False])
def test_circle_tangents_and_curvature_are_independent_of_station_and_vertex_spacing(dim, spacing, uniform):
    n = 32
    increments = np.tile([2.0, 2.0] if uniform else [1.0, 3.0], n // 2)
    angles = 2 * np.pi * np.r_[0.0, increments.cumsum()[:-1]] / increments.sum()
    vertices = 4 * np.column_stack((np.cos(angles), np.sin(angles)))
    if dim == 3:
        # Oblique circle, so every component participates in the rotation.
        vertices = vertices @ np.array([[0.6, 0.8, 0.0], [-0.64, 0.48, 0.6]])
    graph = filament_graph(vertices, np.column_stack([np.arange(n), np.roll(np.arange(n), -1)]))
    f = filament_frame(graph, spacing=spacing)
    p = np.asarray(f["position"])
    np.testing.assert_allclose(np.sum(f["tangent"] * p, axis=1), 0.0, atol=1.0e-12)
    np.testing.assert_allclose(f["curvature"], 0.25, atol=1.0e-12, rtol=0.0)
    np.testing.assert_allclose(f["curvature_vector"], -0.25 * p / np.linalg.norm(p, axis=1)[:, None], atol=1.0e-12)
    assert np.sum(f["ds"]) == pytest.approx(float(graph["length"][0]))
    if dim == 3:
        q = filament_transport(
            graph,
            SimArray([0.0, 0.0, 1.0], "km s^-1"),
            SimArray(1.0, "Msol kpc^-3"),
            4.0,
            spacing=spacing,
            azimuths=6,
            radial_bins=1,
        )
        assert q["folded"].all()
        assert not q["side"]["mass"]["coverage"].any()


def test_transported_curvature_can_change_sign_and_still_flags_reversals():
    # Opposite curvatures must cancel at the inflection in either orientation.
    g = filament_graph([[-1.0, -1.0], [0.0, 0.0], [1.0, 0.0], [2.0, 1.0]], [[0, 1], [1, 2], [2, 3]])
    for reverse in (False, True):
        f = filament_frame(g, spacing=1.0, reverse=reverse)
        np.testing.assert_allclose(f["curvature_vector"][2], 0, atol=1.0e-14)
    cusp = filament_graph([[0.0, 0.0], [3.0, 0.0], [2.0, 0.0]], [[0, 1], [1, 2]])
    with pytest.raises(ValueError, match="reversal"):
        filament_frame(cusp, spacing=0.1)


def test_surface_statistics_keep_native_units_when_no_physical_target_is_requested():
    from pynbodyext.properties import surface_statistics, triangular_surface

    mesh = triangular_surface([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    native = SimArray(6.0, "K a")
    result = surface_statistics(mesh, {"temperature": native})["temperature"]
    assert result["values"].units == native.units
    native[...] = 0.0
    np.testing.assert_array_equal(result["values"], [6.0])


def test_unit_metadata_on_a_masked_column_survives_station_slices(monkeypatch):
    from pynbody import units

    from pynbodyext.extensions.postprocessors import _filament_fields

    g = filament_graph([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [[0, 1]])
    v = SimArray([1.0, 2.0, 3.0], "km s^-1")
    rho = np.ma.array(np.full(16, 5.0), mask=False)
    rho.units = units.Unit("Msol kpc^-3")
    rho.mask[0] = True
    moving = np.ma.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], mask=False)
    moving.units = units.Unit("km s^-1")
    moving.mask[1, 2] = True
    monkeypatch.setattr(_filament_fields, "_MAX_SECTION_NODES", 8)
    q = filament_transport(g, v, rho, 0.1, surface_velocity=moving, radial_bins=1, azimuths=4)
    np.testing.assert_allclose(q["disk"]["mass"]["coverage"], [0.75, 0.0])
    np.testing.assert_allclose(q["side"]["mass"]["coverage"], [1.0, 0.0])
    assert q["disk"]["crossing_velocity"][0] == pytest.approx(2.0)


def test_physical_surface_measurements_use_the_source_grid_epoch():
    import pynbody

    from pynbodyext.properties import surface_transport, triangular_surface

    mesh = triangular_surface([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    sim = pynbody.new(gas=1)
    sim.properties.update(a=0.25, h=0.5)
    rho = SimArray([[[4.0]]], "Msol kpc^-3 a^-1", sim=sim)
    grid = {"axes": tuple("xyz"), "edges": ([0.0, 1.0],) * 3, "density": np.ma.array(rho, mask=False)}
    flux = surface_transport(mesh, SimArray([0.0, 0.0, 2.0], "km s^-1"), grid)
    assert float(flux["mass"]["net"].in_units("Msol km s^-1 kpc^-1")) == pytest.approx(16.0)


@pytest.mark.parametrize("phase", [0.0, 0.43, 0.87])
def test_inclined_tube_has_no_parallel_shoulder_tracks(phase):
    edge = np.linspace(-8, 8, 49)
    c = (edge[1:] + edge[:-1]) / 2
    axis = np.array([0.03, 1.0, 0.94])
    axis /= np.linalg.norm(axis)
    center = phase * np.sin(np.arange(1, 4)) / 3

    def radial_distance(x):
        p = np.asarray(x) - center
        return np.linalg.norm(p - (p @ axis)[..., None] * axis, axis=-1)

    r = radial_distance(np.stack(np.meshgrid(c, c, c, indexing="ij"), axis=-1))
    grid = {"axes": tuple("xyz"), "edges": (edge,) * 3, "density": np.exp(-0.5 * (r / 1.15) ** 2)}
    g = filament_skeleton(grid, 0.34, method="ridge", scales=0.7)
    truth = center + np.linspace(-4, 4, 101)[:, None] * axis
    assert filament_distance(g, truth)["distance"].max() < 0.004
    # Testing only the axis-to-graph direction misses additional tracks.
    keep = ~g["boundary"]
    assert keep.sum() > 20
    assert radial_distance(g["vertices"][keep]).max() < 0.004
    assert np.all(g["degree"][keep] <= 2)


def test_weak_quadratic_normal_with_strong_axial_saddle_is_resolved():
    x, y, z = np.indices((21, 21, 21)) - 10
    field = 2.0 + 0.04 * x**2 - y**2 - 1e-4 * z**2
    grid = {"axes": tuple("xyz"), "edges": (np.arange(22) - 10.5,) * 3, "density": field}
    g = filament_skeleton(grid, 1.0, method="ridge", scales=0.75)
    center = np.all(g["cell"] == 10, axis=1)
    assert center.sum() == 1
    np.testing.assert_allclose(g["tangent_ratio"][center], 400.0, rtol=1e-9)
    np.testing.assert_allclose(g["vertices"][center], 0.0, atol=1e-9)


def test_unavailable_coarse_stencil_retains_supported_fine_ridge_with_boundary_flag():
    x, y = np.indices((17, 9))
    field = np.where(np.abs(y - 4) <= 1, 1.0 - (y - 4) ** 2, np.nan)
    g = filament_skeleton(
        {"axes": ("x", "y"), "edges": (np.arange(18), np.arange(10)), "density": field}, 0.5, method="ridge", scales=0.1
    )
    assert len(g["vertices"]) == len(x)
    assert g["boundary"].all()
    np.testing.assert_allclose(g["vertices"][:, 1], 4.5)


@pytest.mark.parametrize("spacing", [None, 0.013])
def test_fine_circle_far_from_origin_retains_only_resolvable_inner_strips(spacing):
    graph = _cycle(1024, 4.0, 50000.0)
    density = SimArray(1.0, "Msol kpc^-3")
    velocity = SimArray([1.0, 0.0, 2.0], "km s^-1")
    q = filament_transport(graph, velocity, density, 4.0, spacing=spacing, reverse=True, radial_bins=1, azimuths=4)
    assert q["folded"].all()
    assert (q["side"]["owned_area"] == 0).all()
    assert np.isnan(q["side"]["mass"]["net"]).all()
    p = filament_profile(graph, [0.0, 3.99999, 4.0], density=density, spacing=spacing, azimuths=4)
    np.testing.assert_allclose(p["branch_coverage"], [1.0, 1.0, 0.0])
    assert p["folded"][:, 2].all() and not p["folded"][:, :2].any()
    error = p["frame"]["curvature_roundoff"]
    assert error.units == "kpc^-1"
    assert np.all(np.abs(np.asarray(p["frame"]["curvature"]) - 0.25) <= error)
    order = -np.arange(len(error))
    np.testing.assert_array_equal(q["frame"]["curvature_roundoff"], error[order])


def test_periodic_loop_moments_use_the_image_of_each_station_on_reversal():
    t = np.arange(40) / 40
    points = np.column_stack((10 * t, 0.25 * np.sin(2 * np.pi * t), 0.35 * np.cos(4 * np.pi * t))) + [0.7, 2, 3]
    box = np.array([10.0, 12.0, 14.0])
    links = np.column_stack((np.arange(40), np.roll(np.arange(40), -1)))
    graph = filament_graph(points % box, links, boxsize=box)
    v = SimArray([8.0, -3.0, 2.0], "km s^-1")
    density = SimArray(1.3, "Msol kpc^-3")
    options = {"azimuths": 9, "radial_bins": 2, "spacing": 0.18, "smoothing": 0.35}
    f = filament_transport(graph, v, density, 0.47, **options)
    r = filament_transport(graph, v, density, 0.47, reverse=True, **options)
    order = -np.arange(len(f["frame"]["s"]))
    shift = np.asarray(r["frame"]["position"])[order] - np.asarray(f["frame"]["position"])
    np.testing.assert_array_equal(shift[0], 0.0)
    np.testing.assert_allclose(shift[1:], np.broadcast_to([-10, 0, 0], shift[1:].shape))
    for face, sign in (("disk", -1), ("side", 1)):
        correction = np.cross(shift, np.asarray(f[face]["momentum"]["net"]))
        expected = sign * (np.asarray(f[face]["angular_momentum"]["net"]) + correction)
        np.testing.assert_allclose(
            r[face]["angular_momentum"]["net"][order], expected, atol=1e-13 * abs(expected).max()
        )
