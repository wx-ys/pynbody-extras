"""Independent budgets, detector geometry, shared recipes and stellar diagnostics."""

import numpy as np
import pytest
from pynbody.array import SimArray
from stellar_helpers import field, planted, tracers

from pynbodyext import properties as p, viz
from pynbodyext.analysis.frequencies import FrequencyMap
from pynbodyext.calculate import CalculatorBase, Pipeline, ValueCodec


def classified():
    sim = tracers([0.8, 0.5, 0.6, 0.7, 0.3, -0.8], [1, 1, 2, 3, 5, 12])
    sim["mass"][:] = [1, 2, 3, 4, 5, 6]
    f = p.StellarKinematics(field(), axis=(0, 0, 1), aperture=4)(sim)
    c = f.with_membership(
        ("disk", "bulge"), [[1.0, 0], [0.55, 0.45], [0, 0], [0.1, 0.9]], rule="two/v1", min_probability=0.7
    )
    return sim, c


@pytest.mark.parametrize("soft", [False, True])
@pytest.mark.parametrize("view", ["face-on", "edge-on", (1, 2, -1)])
@pytest.mark.parametrize("sigma", [0, 1.2])
def test_mass_closure_through_a_wider_reordered_view_and_camera(view, soft, sigma):
    sim, c = classified()
    before = {key: np.asarray(sim[key]).copy() for key in ("pos", "vel", "mass", "iord")}
    obs = viz.scene(c).stellar_maps(
        sim=sim[[5, 3, 0, 4, 1, 2]],
        view=view,
        width=(13, 14),
        depth=13,
        resolution=(11, 7),
        fields=("mass", "surface_density"),
        soft=soft,
        sigma=sigma,
    )
    assert obs["budget_columns"] == ("total", "inside", "outside")
    budget = obs["mass_budget"]
    np.testing.assert_allclose(budget["total"], [21, 15, 6])
    np.testing.assert_allclose(budget["unmeasured"], [11, 5, 6])
    expected = c.masses(soft=soft)
    for k, v in expected.items():
        np.testing.assert_allclose(budget[k], [float(v), float(v), 0])
    for name in obs["components"]:
        image = obs.image(name + ".mass")
        assert image.shape == (7, 11)
        assert image.units.ratio("Msol") == 1 and image.x_units.ratio("kpc") == 1
        np.testing.assert_allclose(np.sum(image.data), float(budget[name][1]))
        np.testing.assert_allclose(obs.image(name + ".surface_density").data, image.data * 77 / 182)
    np.testing.assert_allclose(
        obs.image("total.mass").data, sum(obs.image(k + ".mass").data for k in budget if k != "total"), atol=1e-14
    )
    for key, value in before.items():
        np.testing.assert_array_equal(sim[key], value)


def test_half_open_detector_and_native_mass_preview_are_consistent():
    s = tracers(np.ones(7))
    s["pos"][:] = [[-1, -2, -3], [1, 0, 0], [0, 2, 0], [0, 0, 3], [0.9, 1.9, 2.9], [0, 0, 0], [0, 0, -3.1]]
    stars = p.StellarKinematics(field(), axis=(0, 0, 1))(s)
    cam = viz.Camera([0, 0, 0], [0, 0, 1], (2, 4), 6, (2, 4), north=(0, 1, 0))
    obs = viz.stellar_maps(stars, view=cam)
    ref = viz.particles(s).linear(cam)[..., 0]
    expected = np.zeros((4, 2))
    expected[0, 0] = expected[-1, -1] = expected[2, 1] = 2
    np.testing.assert_array_equal(ref, expected)
    np.testing.assert_array_equal(obs.image("total.surface_density").data, ref)
    np.testing.assert_array_equal(obs["mass_budget"]["total"], [14, 6, 8])


def test_inclined_camera_preserves_orientation_and_signed_velocity():
    # Right, up and positive line of sight in the measured frame.
    axes = np.array([[1, 0, 0], [0, 0.8, 0.6], [0, -0.6, 0.8]])
    center = np.array([0.5, -1.0, 0.75])
    camera = viz.Camera(center, axes[2], (4, 6), 2, (2, 2), north=axes[1])
    sim = tracers(np.ones(5))
    sim["mass"][:] = [1, 2, 3, 4, 5]
    local = np.array([[-1, -1, 0], [1, -1, 0], [1, -1, 0.25], [-1, 1, 0], [1, 1, 1.25]])
    sim["pos"][:] = center + local @ axes
    sim["vel"][:] = np.array([[2, 7, 50], [3, 20, -10], [8, 9, 10], [6, 0, -40], [0, 0, 120]]) @ axes
    stars = p.StellarKinematics(field(), axis=(0, 0, 1))(sim)
    obs = viz.stellar_maps(stars, view=camera, fields=("mass", "velocity", "dispersion"))
    np.testing.assert_array_equal(obs["mass_budget"]["total"], [15, 10, 5])
    np.testing.assert_array_equal(obs.image("total.mass").data, [[1, 5], [4, 0]])
    np.testing.assert_allclose(obs.image("total.velocity").data, [[50, 2], [-40, np.nan]])
    np.testing.assert_allclose(obs.image("total.dispersion").data, [[0, np.sqrt(96)], [0, np.nan]], atol=1e-13)


def test_cold_velocity_moments_and_gaussian_mix_of_distributions():
    from scipy.ndimage import gaussian_filter

    sim = tracers(np.ones(4))
    sim["pos"][:] = [[-0.5, 0, 0], [-0.5, 0, 0], [0.5, 0, 0], [0.5, 0, 0]]
    sim["vel"][:, 2] = 1e10 + np.array([-2.0, 2.0, 4.0, 8.0])
    sim["tform"] = SimArray([1, 2, 3, 4], "Gyr")
    stars = p.StellarKinematics(field(), axis=(0, 0, 1), formation_field="tform")(sim)
    pop = {"luminosity": SimArray([1, 1, 3, 3], "erg s^-1"), "metallicity": [0.1, 0.3, 0.4, 0.8]}
    for sigma in (0, 1):
        obs = viz.stellar_maps(
            stars,
            fields=("velocity", "dispersion", "age", "metallicity", "luminosity"),
            columns=pop,
            time="6000 Myr",
            resolution=(2, 1),
            width=2,
            weight="luminosity",
            sigma=sigma,
        )

        def blur(x, width=sigma):
            return gaussian_filter(np.array([x], float), width)

        flux = blur([2, 6])
        v = blur([0, 36]) / flux
        var = blur([8, 240]) / flux - v**2
        np.testing.assert_allclose(obs.image("total.velocity").data - 1e10, v, atol=1e-5)
        np.testing.assert_allclose(obs.image("total.dispersion").data, np.sqrt(var), atol=2e-6)
        np.testing.assert_allclose(obs.image("total.age").data, blur([9, 15]) / flux)
        np.testing.assert_allclose(obs.image("total.metallicity").data, blur([0.4, 3.6]) / flux)
        np.testing.assert_allclose(obs.image("total.luminosity").data, flux)
        assert obs.image("total.age").units.ratio("Gyr") == 1
        assert obs.image("total.luminosity").units.ratio("erg s^-1") == 1


@pytest.mark.parametrize("clock", [12345.7, 12345.3])
def test_age_map_distinguishes_the_birth_tick_from_later_births(clock):
    sim = tracers([1])
    tick = np.float32(clock)
    sim["tform"] = SimArray(np.array([tick]), "Myr")
    stars = p.StellarKinematics(field(), axis=(0, 0, 1), formation_field="tform")(sim)
    obs = viz.stellar_maps(stars, fields="age", time=f"{clock} Myr", resolution=1)
    assert obs.image("total.age").data.item() == 0
    previous = np.nextafter(tick, np.float32(0))
    with pytest.raises(ValueError, match="age"):
        viz.stellar_maps(stars, fields="age", time=float(previous) * 0.001, resolution=1)


@pytest.mark.parametrize("offset", [(0, 0), (57, 23), (107, 109)])
def test_large_detector_conserves_cold_velocity_moments_across_strips_and_empty_borders(offset):
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(462)
    n = 8500
    nx, ny = 218, 200
    x = rng.integers(0, 111, n) + offset[0]
    y = rng.integers(0, 91, n) + offset[1]
    w = rng.lognormal(0, 0.5, n)
    delta = rng.integers(-80, 80, n) / 4
    sim = tracers(np.ones(n))
    sim["pos"][:] = np.column_stack((x + 0.5 - nx / 2, y + 0.5 - ny / 2, np.zeros(n)))
    sim["mass"][:] = w
    sim["vel"][:, 2] = 1.0e8 + delta
    sample = p.StellarKinematics(field(), axis=(0, 0, 1))(sim)
    obs = viz.stellar_maps(sample, fields=("velocity", "dispersion"), sigma=1.35, width=(nx, ny), resolution=(nx, ny))

    def smooth(values):
        image = np.zeros((ny, nx))
        np.add.at(image, (y, x), w * values)
        return gaussian_filter(image, 1.35)

    weight = smooth(1)
    with np.errstate(invalid="ignore"):
        mean = smooth(delta) / weight
        sigma = np.sqrt(np.maximum(0, smooth(delta**2) / weight - mean**2))
    np.testing.assert_allclose(obs.image("total.velocity").data - 1.0e8, mean, atol=1e-7)
    np.testing.assert_allclose(obs.image("total.dispersion").data, sigma, atol=1e-6)


@pytest.mark.parametrize("sigma", [0, 0.05, 0.8, 3.0])
def test_effective_particle_count_includes_boundary_reflections_once(sigma):
    from scipy.ndimage import gaussian_filter

    sim = tracers(np.ones(5))
    sim["pos"][:] = [[-1, -1, 0], [-1, -1, 0], [-1, -1, 0], [1, 0.5, 0], [1, 0.5, 0]]
    sample = p.StellarKinematics(field(), axis=(0, 0, 1))(sim)
    light = np.array([1.0, 1.0, 0, 3.0, 5.0])
    camera = viz.Camera((0, 0, 0), (0, 0, 1), (3, 2), 1, (3, 2), north=(0, 1, 0))
    obs = viz.stellar_maps(
        sample,
        view=camera,
        fields=("velocity", "dispersion", "age", "metallicity", "mass", "luminosity", "effective_count"),
        columns={"luminosity": light, "age": np.ones(5), "metallicity": np.zeros(5)},
        sigma=sigma,
        weight="luminosity",
        min_effective=2,
    )
    impulses = np.zeros((5, 2, 3))
    impulses[:3, 0, 0] = light[:3]
    impulses[3:, 1, 2] = light[3:]
    photons = np.array([gaussian_filter(x, sigma) for x in impulses])
    total = photons.sum(axis=0)
    expected = np.divide(total**2, (photons**2).sum(axis=0), out=np.zeros_like(total), where=total > 0)
    np.testing.assert_allclose(obs.image("total.effective_count").data, expected)
    np.testing.assert_allclose(obs.image("total.luminosity").data, total)
    np.testing.assert_allclose(obs.image("total.mass").data.sum(), 10)
    for key in ("velocity", "dispersion", "age", "metallicity"):
        np.testing.assert_array_equal(np.isfinite(obs.image("total." + key).data), expected >= 2)
    with pytest.raises(ValueError, match="min_effective"):
        viz.stellar_maps(sample, min_effective=-0.5)


def test_live_populations_follow_widened_native_stars_and_default_depth():
    import pynbody

    sim = pynbody.new(dm=2, star=4)
    sim["mass"] = SimArray(np.ones(6), "Msol")
    sim["pos"] = SimArray(np.zeros((6, 3)), "kpc")
    sim["vel"] = SimArray(np.zeros((6, 3)), "km s^-1")
    sim.star["pos"][:, 2] = [0.0, 12.0, 0.0, 0.0]
    sim.star["iord"] = np.arange(4, dtype=np.uint64) + 2**63
    sim.star["aform"] = np.array([0.5, 0.2, -0.2, 0.8])
    sim.star["light"] = SimArray([3.0, 7, 100, 5], "erg s^-1")
    sample = p.StellarKinematics(
        field(), axis=(0, 0, 1), formation_field="aform", formation_kind="scale_factor", aperture=1
    )(sim)
    opts = {"fields": "luminosity", "columns": {"luminosity": "light"}}
    with pytest.raises(ValueError, match="live sim"):
        viz.stellar_maps(sample, **opts)
    obs = viz.stellar_maps(sample, sim=sim[[0, 1, 5, 4, 3, 2]], **opts)
    np.testing.assert_allclose(obs.image("total.luminosity").data.sum(), 15)
    np.testing.assert_allclose(obs.image("unmeasured.luminosity").data.sum(), 7)
    np.testing.assert_array_equal(obs["mass_budget"]["total"], [3, 3, 0])
    np.testing.assert_array_equal(obs["luminosity_budget"]["unmeasured"], [7, 7, 0])
    sim.star["aform"][:] *= 0.5
    with pytest.raises(ValueError, match="formation"):
        viz.stellar_maps(sample, sim=sim, **opts)


@pytest.mark.parametrize("soft", [False, True])
def test_light_closes_and_incompatible_totals_are_rejected_even_for_intensive_maps(soft):
    sim, c = classified()
    light = SimArray([10, 30, 20, 6, 5, 3], "erg s^-1")
    opts = {"width": 16, "depth": 16, "sim": sim, "soft": soft, "weight": "luminosity", "resolution": 16, "sigma": 1.25}
    obs = viz.stellar_maps(c, fields="luminosity", columns={"luminosity": light}, **opts)
    budget = obs["luminosity_budget"]
    np.testing.assert_allclose(budget["total"], [74, 71, 3])
    np.testing.assert_allclose(budget["unmeasured"], [8, 5, 3])
    np.testing.assert_allclose(budget["total"], sum(v for k, v in budget.items() if k != "total"))
    for k, value in budget.items():
        np.testing.assert_allclose(obs.image(k + ".luminosity").data.sum(), value[1])
        assert value.units.ratio("erg s^-1") == 1
    views = {
        key: viz.stellar_maps(c, fields="velocity", columns={"luminosity": light * scale}, view=key, **opts)
        for key, scale in (("face-on", 1), ("edge-on", 2))
    }
    with pytest.raises(ValueError, match="Match"):
        viz.stellar_panels(views)


def test_phase_grid_and_frequency_id_alignment():
    _, c = classified()
    f = c.features
    freq = FrequencyMap(
        omega=SimArray([[3.0, 4.0, 5.0], [1.0, 2.0, 3.0], [9.0, 5.0, 2.0]], "km s^-1 kpc^-1"),
        conservation_ok=np.array([True, True, False]),
    )
    images = viz.stellar_phase(
        c, "omega_x", "omega_y", frequencies=(f.ids[[3, 0, 2]], freq), bins=([0, 2, 4], [0, 3, 4, 5]), soft=True
    )
    np.testing.assert_allclose(images["total"].data, [[1, 0], [0, 0], [0, 4]])
    np.testing.assert_allclose(images["disk"].data, [[1, 0], [0, 0], [0, 0.4]])
    assert images["total"].x_units.ratio("km s^-1 kpc^-1") == 1
    for x, y in (("epsilon", "energy_fraction"), ("energy", "jz"), ("jx", "jp")):
        images = viz.stellar_phase(c, x, y, bins=5)
        np.testing.assert_allclose(images["total"].data.sum(), 10)
        np.testing.assert_array_equal(
            images["total"].data, sum(a.data for name, a in images.items() if name != "total")
        )
    with pytest.raises(ValueError, match="unique"):
        viz.stellar_phase(c, "omega_x", "jz", frequencies=(f.ids[[0, 0, 2]], freq))


def test_overlay_is_linear_and_plotting_cannot_refit(monkeypatch):
    import matplotlib.pyplot as plt

    _, c = classified()

    def fail(*args, **kwargs):
        raise AssertionError("Tried to fit a measured sample")

    monkeypatch.setattr(p.StellarFeatures, "decompose", fail)
    monkeypatch.setattr(p.StellarKinematics, "calculate", fail)
    obs = viz.stellar_maps(
        c,
        components=("disk", "bulge"),
        fields=("surface_density", "mass"),
        resolution=(10, 6),
        colors={"disk": (1, 0, 0.5), "bulge": (0, 1, 0)},
    )
    np.testing.assert_allclose(obs.band("B").data, obs.image("disk.surface_density").data * 0.5)
    assert viz.stellar_rgb(obs).data.shape == (6, 10, 3)
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(obs))
    assert isinstance(saved, viz.Observation)
    np.testing.assert_array_equal(saved.band("B").data, obs.band("B").data)
    grid = viz.stellar_panels(saved)
    assert grid.colorbars["disk.mass"] is grid.colorbars["bulge.mass"]
    assert grid.colorbars["disk.surface_density"] is not grid.colorbars["disk.mass"]
    plt.close("all")


def test_wide_integer_orbit_lists_and_shared_final_edges():
    _, c = classified()
    ids = c.ids[[3, 1]].tolist()
    freq = FrequencyMap(omega=SimArray([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], "km s^-1 kpc^-1"))
    images = viz.stellar_phase(c, "omega_x", "omega_y", frequencies=(ids, freq), bins=([0, 0.5, 1], [0, 1, 2]))
    np.testing.assert_array_equal(images["total"].data, [[2, 0], [0, 4]])
    np.testing.assert_array_equal(images["unclassified"].data, [[2, 0], [0, 0]])


def test_joint_axes_require_intervals_and_accept_a_single_bin():
    _, c = classified()
    for invalid in ([], [0]):
        for edges in ((invalid, [-1, 1]), ([-1, 1], invalid)):
            with pytest.raises(ValueError, match="two edges"):
                viz.stellar_phase(c, bins=edges)
    single = viz.stellar_phase(c, bins=([-2, 2], [-1, 1]))
    assert single["total"].shape == (1, 1)
    assert single["total"].data[0, 0] == pytest.approx(c.features.mass.sum())


def test_empty_slab_keeps_extensive_zeros_and_missing_moments():
    _, c = classified()
    camera = viz.Camera([50, 0, 0], [1, 0.5, 2], (3, 5), 4, (1, 3))
    fields = ("velocity", "dispersion", "mass", "effective_count")
    result = viz.stellar_maps(c, view=camera, fields=fields, sigma=3, min_effective=1)
    for name, (total, inside, outside) in result["mass_budget"].items():
        assert inside == 0 and total == outside
        for key in fields:
            pixels = result.image(f"{name}.{key}").data
            assert pixels.shape == (3, 1)
            if key in ("mass", "effective_count"):
                assert np.all(pixels == 0)
            else:
                assert np.isnan(pixels).all()


def test_graph_reuses_one_field_and_one_classifier_for_two_cameras(monkeypatch):
    sim, _ = classified()
    plan = p.StellarDecomposition("circularity", source=p.StellarKinematics(field(), axis=(0, 0, 1)))
    calls = []
    for cls, method in ((p.StellarKinematics, "calculate"), (p.StellarDecomposition, "process")):
        original = getattr(cls, method)

        def count(*args, _fn=original, **kwargs):
            calls.append(_fn.__name__)
            return _fn(*args, **kwargs)

        monkeypatch.setattr(cls, method, count)
    one = viz.stellar_maps(plan, fields="mass", width=10)
    two = viz.scene(plan).stellar_maps(view=viz.Camera((0, 0, 0), (0, 1, 0), 10, 20, 10), fields="mass")
    assert one.signature_key != two.signature_key
    graph = Pipeline({"face": one, "edge": two})
    restored = CalculatorBase.from_key(graph.signature_key)
    outputs = restored(sim)
    assert calls == ["calculate", "process"]
    assert outputs["edge"].image("total.mass").shape == (10, 10)


def test_no_implicit_pole_population_or_foreign_epoch():
    sim, c = classified()
    sim["pos"][:] = 0
    stars = p.StellarKinematics(field())(sim)
    with pytest.raises(ValueError, match="axis"):
        viz.stellar_maps(stars)
    with pytest.raises(ValueError, match="age"):
        viz.stellar_maps(stars, view=(0, 0, 1), fields="age")
    with pytest.raises(ValueError, match="epoch"):
        viz.stellar_maps(c, sim=sim)
    obs = viz.stellar_maps(c, fields=("velocity", "age"), columns={"age": np.zeros(4)}, width=0.1)
    assert np.isnan(obs.image("disk.velocity").data).all()
    assert np.isnan(obs.image("total.age").data).all()


def test_aligned_multi_view_panels_share_scales_and_keep_individual_registrations():
    import matplotlib.pyplot as plt

    _, c = classified()
    opts = {
        "components": ("total", "disk"),
        "fields": ("mass", "velocity", "age"),
        "columns": {"age": np.arange(4)},
        "width": 12,
        "resolution": 24,
        "time": 1.0,
    }
    fig = {name: viz.stellar_maps(c, view=view, **opts) for name, view in (("face", "face-on"), ("edge", "edge-on"))}
    grid = viz.stellar_panels(fig)
    assert list(grid.axes)[:4] == ["face.total.mass", "face.disk.mass", "edge.total.mass", "edge.disk.mass"]
    assert grid.colorbars["edge.disk.mass"] is grid.colorbars["face.total.mass"]
    face, edge = grid["face.disk.velocity"], grid["edge.total.velocity"]
    assert face.camera.to_dict() == fig["face"].camera
    assert edge.camera.to_dict() == fig["edge"].camera
    assert face.field == "disk.velocity"
    assert face.artist.norm is edge.artist.norm
    assert face.artist.norm.vmin == -face.artist.norm.vmax
    grid.figure.canvas.draw()
    subset = viz.stellar_panels(
        fig,
        fields={"comparison": "edge.total.velocity", "control": "face.disk.velocity"},
        styles={"control": {"cmap": "coolwarm"}},
    )
    assert subset["comparison"].artist.cmap.name == "coolwarm"
    assert subset["control"].camera.to_dict() == fig["face"].camera
    with pytest.raises(ValueError, match="Match"):
        viz.stellar_panels({"a": fig["face"], "b": viz.stellar_maps(c, **{**opts, "width": 10})})
    plt.close("all")


def test_joint_marginal_sums_and_fitted_covariance_in_requested_order():
    import matplotlib.pyplot as plt

    features, _, _ = planted(40)
    c = features.decompose(n_components=5, columns=("energy_fraction", "epsilon", "jp_over_jc"), counter_cut=-0.6)
    grid = viz.stellar_joint(
        c,
        ellipses=2.0,
        marginals=True,
        components=("total", "bulge"),
        bins=([-0.9, 0, 0.8, 1], [-1, -0.75, -0.5, -0.1]),
    )
    grid.figure.canvas.draw()
    assert grid.colorbars["total"] is grid.colorbars["bulge"]
    assert len(grid["total"].ax.patches) == 5
    assert len(grid["bulge"].ax.patches) == 1
    for i, patch in enumerate(grid["total"].ax.patches):
        np.testing.assert_allclose(patch.center, c.model["means"][i, [1, 0]])
        np.testing.assert_allclose(
            np.array([patch.width, patch.height]) ** 2 / 16, np.linalg.eigvalsh(c.model["covariance"][i, :2, :2])
        )
    bins = grid["total"].image.data
    np.testing.assert_equal(grid.figure.axes[-4].patches[0].get_data().values, bins.sum(axis=0))
    np.testing.assert_equal(grid.figure.axes[-3].patches[0].get_data().values, bins.sum(axis=1))
    reduced = features.decompose(n_components=2, columns=("epsilon", "jp_over_jc"))
    with pytest.raises(ValueError, match="fitted coordinates"):
        viz.stellar_joint(reduced, ellipses=1)
    plt.close("all")


def test_frequency_plane_disallows_switches_and_bad_masks():
    _, c = classified()
    freq = FrequencyMap(
        omega=SimArray(np.ones((3, 3)), "km s^-1 kpc^-1"),
        ratios=np.ones((3, 2)),
        possible_line_switch=np.array([[False, True, False], [False] * 3, [False] * 3]),
        cylindrical_ratios=np.array([[0.5, 0.1], [0.7, 0.2], [0.5, 0.6]]),
    )
    for x, y in (("omega_x_over_z", "omega_y_over_z"), ("omega_phi_over_R", "omega_z_over_R")):
        obs = viz.stellar_phase(c, x, y, frequencies=(c.ids[[2, 3, 1]], freq))
        assert obs["total"].data.sum() == 6
        assert obs["total"].x_units is None
    freq["conservation_ok"] = np.ones(3)
    with pytest.raises(ValueError, match="conservation_ok"):
        viz.stellar_phase(c, x, y, frequencies=(c.ids[[2, 3, 1]], freq))
