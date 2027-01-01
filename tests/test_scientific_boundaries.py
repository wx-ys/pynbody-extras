"""Boundary decisions from physical controls and exact binary coordinates."""

from fractions import Fraction

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D
from pynbodyext.kernels import grid_rays as rays
from pynbodyext.util.camera import Camera


def test_periodic_grid_keeps_interior_and_wraps_upper_face():
    sim = pynbody.new(gas=5)
    positions = np.array([-1e-17, np.nextafter(1.0, 0), 1, -1, 2.5])
    sim["pos"].units = "kpc"
    sim["x"][:] = positions
    sim["mass"] = SimArray([1, 2, 4, 8, 16], "Msol")
    axis = Bin1D("x", edges=[-1.0, 0.0, 1.0])
    plan = p.ParticleDeposit(axis, periodic=True, method="ngp")
    deposited = plan(sim)
    np.testing.assert_array_equal(deposited["values"], [13, 18])
    np.testing.assert_array_equal(axis[axis.queries.deposit(periodic=True, method="ngp").values](sim), [13, 18])
    probe = {**deposited, "values": np.array([1.0, 2.0])}
    np.testing.assert_array_equal(p.sample_grid(probe, positions[:, None], method="ngp"), [1, 2, 1, 1, 2])
    np.testing.assert_array_equal(sim["x"], positions)


def test_equivalent_coordinate_units_keep_grid_and_camera_on_the_same_face():
    grid = {
        "axes": tuple("xyz"),
        "edges": (SimArray([0, 700, 1000], "pc"), [0, 1], [0, 1]),
        "values": SimArray([[[2.0]], [[8.0]]], "Msol kpc^-3"),
    }
    for x, expected in ((np.nextafter(0.7, 0), 2), (0.7, 8), (0.7001, 8)):
        centre = SimArray([x, 0.5, 0.5], "kpc")
        for point in (centre, SimArray([x * 1000.0, 500.0, 500.0], "pc")):
            assert p.sample_grid(grid, point, method="ngp") == expected
            image = p.off_axis_projection(grid, point, [0, 0, 1], 0.1, 1, (1, 1))
            assert image["integral"][0, 0] == pytest.approx(expected)
    g = {"edges": ([0.2, 0.3, 0.4, 0.5],), "values": SimArray([np.nan, 42.0, np.nan], "K")}
    assert p.sample_grid(g, SimArray([350.0], "pc")) == 42
    assert np.isnan(p.sample_grid(g, SimArray([350.01], "pc")))


def corner(offset=0.0):
    eps = 2.0**-52
    x = [-0.5 * eps, 1.0 + eps + offset, 3.0 + 4 * eps]
    a, face, b = map(Fraction, x)
    gap = abs((face - a) / (b - a) - Fraction(1, 3))
    vals = np.array([[[1.0], [100.0]], [[100.0], [1.0]]])
    grid = {
        "edges": (x, [0, 1, 3], [0, 1]),
        "axes": tuple("xyz"),
        "values": SimArray(vals, "K"),
        "emissivity": SimArray(np.where(vals == 1, 1, np.nan), "K kpc^-1"),
        "opacity": SimArray(np.ones_like(vals), "kpc^-1"),
    }
    return grid, np.array([x[0], 0.0, 0.5]), np.array([x[-1], 3.0, 0.5]), float(gap)


@pytest.mark.parametrize("offset", [0.0, 2.0**-52, 2.0**-46, 0.001])
def test_corner_crossings_keep_every_positive_chord_in_both_directions(offset):
    grid, a, b, gap = corner(offset)
    length = np.linalg.norm(b - a)
    expected = [[0, 0, 0], [1, 1, 0]]
    if gap:
        expected.insert(1, [0, 1, 0])
    for left, right, order in ((a, b, expected), (b, a, expected[::-1])):
        path = p.grid_ray(grid, left, right)
        np.testing.assert_array_equal(path["indices"], order)
        assert path["length"].sum() == pytest.approx(length)
        assert path["maximum"] == (100 if gap else 1)
        intensity = p.ray_transfer(grid, left, right)["intensity"]
        if gap:
            assert np.isnan(intensity)
            assert path["length"][1] == pytest.approx(length * gap, rel=1e-12, abs=0)
        else:
            assert intensity == pytest.approx(-np.expm1(-length))


def test_native_projection_honours_corner_order_and_periodic_interior():
    require_native()
    from pynbodyext import _native

    for shift in (0.0, 2.0**-52, 2.0**-46):
        grid, a, b, gap = corner(shift)
        source, data, weight = rays._sources(grid, "values", None)
        result = rays._project_rays(source, data, weight, np.stack((a, b)), np.stack((b, a)))
        np.testing.assert_array_equal(result["maximum"], [100 if gap else 1] * 2)
        columns, lengths, offsets, _ = _native.grid_segments(
            source["edges"], (0, 1, 2), (True,) * 3, False, np.stack((a, b)), np.stack((b, a))
        )
        for i, (start, end) in enumerate(((a, b), (b, a))):
            expected = p.grid_ray(grid, start, end)
            rows = slice(offsets[i], offsets[i + 1])
            np.testing.assert_array_equal(np.stack(columns, axis=1)[rows], expected["indices"])
            np.testing.assert_allclose(lengths[rows], expected["length"], atol=0, rtol=1e-14)
    grid = {
        "edges": ([-1, 0, 1], [0, 1], [0, 1]),
        "axes": tuple("xyz"),
        "periodic": True,
        "values": np.array([[[2.0]], [[8.0]]]),
    }
    for x, value in ((-1e-17, 2), (np.nextafter(1.0, 0), 8), (1.0, 2)):
        cam = Camera([x, 0.5, 0.5], [0, 0, 1], 0.1, 1, (1, 1))
        start, end = cam.rays(0, 1)
        source, data, weight = rays._sources(grid, "values", None)
        assert rays._project_rays(source, data, weight, start, end)["mean"][0] == value
        assert p.grid_ray(grid, start[0], end[0])["mean"] == value


def test_band_compression_uses_physical_energy_and_dimensionless_redshift():
    def band(z):
        return p.xray_band_table([1e6, 1e8], [0.5, 1, 2], [[1.0, 10.0]] * 2, bands={"soft": (0.5, 1)}, redshift=z)

    table = band(SimArray(1.0, "0.1"))
    assert table["redshift"] == 0.1
    assert p.xray_emissivity(table, 1e7, 1.0, 1.0)["energy"] == pytest.approx(1.45)
    with pytest.raises((ValueError, units.UnitsException)):
        band(SimArray(1.0, "kpc"))
    with pytest.raises(ValueError):
        band(np.ma.array(0.0, mask=True))
    edges = SimArray([0.5, 2.0], "keV")
    for unit in ("erg", "eV", "keV"):
        limits = edges.in_units(unit)
        compressed = p.xray_band_table([1e6, 1e8], edges, [[1.0]] * 2, bands={"soft": limits})
        assert p.xray_emissivity(compressed, 1e7, 1.0, 1.0)["energy"] == 1.5
        limits[0] = np.nextafter(float(limits[0]), 0.0)
        with pytest.raises(ValueError, match="outside"):
            p.xray_band_table([1e6, 1e8], edges, [[1.0]] * 2, bands={"soft": limits})


@pytest.mark.parametrize("bounds", ["raise", "nan", "zero"])
def test_density_endpoints_do_not_silently_change_emission_support(bounds):
    table = p.xray_band_table(
        [1e6, 1e8], [0.5, 1.5], np.ones((2, 2, 1)), bands={"soft": (0.5, 1.5)}, hydrogen_density=[1e-4, 0.1]
    )
    for value, unit in ((0.1, "cm^-3"), (1e5, "m^-3")):
        data = p.xray_emissivity(table, 1e7, 1.0, SimArray(value, unit), bounds=bounds)
        assert data["valid"] and data["energy"] == pytest.approx(0.1)
        outside = SimArray([np.nextafter(value, np.inf), value * 1.0001], unit)
        if bounds == "raise":
            with pytest.raises(ValueError, match="outside"):
                p.xray_emissivity(table, 1e7, 1.0, outside, bounds=bounds)
        else:
            result = p.xray_emissivity(table, 1e7, 1.0, outside, bounds=bounds, batch_size=1)
            assert not result["valid"].any()
            if bounds == "nan":
                assert np.isnan(result["energy"]).all()
            else:
                assert (result["energy"] == 0).all()


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("offset", [0.0, 1e-7])
def test_orthographic_camera_translation_keeps_corner_and_real_offsets(direction, offset):
    from pynbodyext import viz

    values = np.array([[[1.0], [100.0]], [[100.0], [1.0]]])
    for origin in (0.0, 1.0):
        xy = np.arange(-1, 2) + origin
        grid = {"edges": (xy, xy, [0, 1]), "axes": tuple("xyz"), "values": values}
        cam = Camera([origin + offset, origin, 0.5], [direction, 2 * direction, 0], 0.1, 2, 1)
        result = p.project_grid(grid, cam)
        expected = 100 if offset else 1
        assert result["maximum"][0, 0] == expected
        np.testing.assert_array_equal(result["center"], cam.center)
        scene = viz.scene({"rho": values}, edges=grid["edges"], units={"rho": "Msol kpc^-3"})
        image = scene.observe(viz.view(cam).maximum("rho", name="peak")).image("peak")
        assert image.data[0, 0] == expected
