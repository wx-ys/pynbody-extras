"""Conservation, finite velocity windows, and offline measurements of PPV cubes."""

from math import erf, sqrt

import h5py
import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.ppv import PPVCube, position_velocity, ppv_spectrum, write_ppv


@pytest.fixture
def cloud():
    sim = pynbody.new(gas=5)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "pc", "m s^-1", "Msol"
    sim["pos"][:] = [[0.2, 0.2, 1], [0.9, 1.5, 2], [1.1, 1.8, 2], [1.2, 1.9, 1], [2.1, 2, 1]]
    sim["vel"][:, 2] = [-1000, 0, 1500, 3000, 900]
    sim["mass"][:] = [4, 2, 3, 7, 10]
    return sim


def grid():
    return Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2, 3])


def test_ppv_conserves_bins_and_replays(cloud, tmp_path):
    calc = PPVCube(grid(), ["-1000 m s^-1", 0, 1.5, "3000 m s^-1"])
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(CalculatorBase.from_key(calc.signature_key)(cloud)))
    cube = data["cube"]
    assert cube.shape == (2, 3, 3)
    expected = np.zeros_like(np.asarray(cube))
    expected[0, 0, 0], expected[0, 1, 1], expected[1, 1, 2] = 4, 2, 10
    np.testing.assert_allclose(cube.in_units("Msol"), expected)
    # Generic bin sums mark empty pixels as missing, deposited flux is zero there.
    np.testing.assert_allclose(cube.sum(axis=2), np.nan_to_num(grid()(cloud)["mass.sum"]))
    np.testing.assert_allclose(ppv_spectrum(data), [4, 2, 10])
    np.testing.assert_allclose(position_velocity(data, "x"), expected.sum(axis=1))
    np.testing.assert_allclose(position_velocity(data, "y"), expected.sum(axis=0))
    mask = np.zeros((2, 3), dtype=bool)
    mask[0, :] = True
    np.testing.assert_allclose(ppv_spectrum(data, mask).in_units("Msol"), [4, 2, 0])
    np.testing.assert_allclose(position_velocity(data, "y", mask), expected[0])
    with pytest.raises(ValueError, match="mask"):
        ppv_spectrum(data, mask.T)
    with pytest.raises(ValueError, match="axis"):
        position_velocity(data, "z")
    path = tmp_path / "cube.h5"
    write_ppv(data, path)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["cube"], cube)
        np.testing.assert_allclose(f["velocity_edges"], [-1, 0, 1.5, 3])
        assert f.attrs["los_axis"] == "z"
        assert units.Unit(f["cube"].attrs["units"]) == units.Msol
    with pytest.raises(FileExistsError):
        write_ppv(data, path)


def test_ppv_thermal_and_instrumental_widths_add_in_quadrature(cloud):
    gas = cloud[:1]
    gas["temp"] = SimArray([9 * units.m_p.in_units("g") / units.k.in_units("g km^2 s^-2 K^-1")], "K")
    gas["line"] = SimArray([12.0], "erg s^-1")
    calc = PPVCube(
        grid(),
        [-5, 0, 10],
        weight_field="line",
        atomic_mass="1 m_p",
        instrumental_sigma="4000 m s^-1",
        systemic_velocity="-1 km s^-1",
    )
    data = calc(gas)
    assert float(data["atomic_mass"].in_units("m_p")) == pytest.approx(1.0)
    assert data["temperature_field"] == "temp"
    expected = 6 * np.array([erf(1 / sqrt(2)), erf(2 / sqrt(2))])
    np.testing.assert_allclose(ppv_spectrum(data).in_units("erg s^-1"), expected)
    assert data["cube"].sum() < 12


def test_ppv_emissivity_and_nonstandard_axes(cloud):
    gas = cloud[:1]
    gas["rho"] = SimArray([2.0], "Msol cm^-3")
    gas["j"] = SimArray([5.0], "erg s^-1 cm^-3")
    gas["vel"][0, 0] = 2500
    bins = Bin1D("z", edges=[0, 2]) @ Bin1D("y", edges=[0, 2])
    data = PPVCube(bins, [-3, 0, 3], emissivity_field="j")(gas)
    assert data["los_axis"] == "x"
    np.testing.assert_allclose(ppv_spectrum(data).in_units("erg s^-1"), [0, 10])
    np.testing.assert_allclose(position_velocity(data), [[0, 10]])


def test_ppv_zero_temperature_and_broad_line_share_pixel(cloud):
    gas = cloud[:2]
    gas["pos"][:] = 0
    gas["vel"][:] = 0
    gas["temp"] = SimArray([0, units.m_p.in_units("g") / units.k.in_units("g km^2 s^-2 K^-1")], "K")
    data = PPVCube(grid(), [-10, -9, 0, 9, 10], atomic_mass="1 m_p")(gas)
    spectrum = ppv_spectrum(data)
    # A positive-velocity wing beyond nine sigma is still measurable.
    assert spectrum[0] > 0
    assert spectrum[3] == pytest.approx(spectrum[0], rel=1e-12, abs=0)
    np.testing.assert_allclose(spectrum[1:3], [1, 5])


def test_ppv_empty_input_with_fixed_bins(cloud):
    with pytest.warns(UserWarning, match="no particles"):
        data = PPVCube(grid(), [-1, 1])(cloud[:0])
    np.testing.assert_array_equal(data["cube"], np.zeros((2, 3, 1)))


@pytest.mark.parametrize(
    "edges, kwargs",
    [
        ([1], {}),
        ([0, 0], {}),
        ([0, np.nan], {}),
        ([0, 1], {"instrumental_sigma": -1}),
        ([0, 1], {"atomic_mass": 0}),
        ([0, 1], {"weight_field": "j", "emissivity_field": "j"}),
    ],
)
def test_ppv_invalid_requests(cloud, edges, kwargs):
    with pytest.raises(ValueError):
        PPVCube(grid(), edges, **kwargs)(cloud)


def test_ppv_actual_gadget_unbroadened_projection(subfind):
    gas = subfind.gas[::17]
    bins = Bin1D("x", nbins=7) @ Bin1D("y", nbins=5)
    cube = PPVCube(bins, SimArray(np.linspace(-1e5, 1e5, 67), "km s^-1"))(gas)["cube"]
    projected = bins(gas)["mass.sum"].in_units("Msol", **gas.conversion_context())
    np.testing.assert_allclose(cube.sum(axis=2), np.nan_to_num(projected), rtol=2e-6)
