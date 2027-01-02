"""Physical invariants at empty spectral intervals and masked PPV selections."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.properties import (
    PositionVelocity,
    PPVSpectrum,
    absorption_line,
    position_velocity,
    ppv_spectrum,
    sightline_absorption,
)

C = 299792.458


@pytest.mark.parametrize("unit", ["1e-8 cm", "m", "1e-4 cm"])
@pytest.mark.parametrize("rest", [1215.67, 4861.0, 6563.0])
@pytest.mark.parametrize("cut", [1, 10, 19])
def test_percentiles_take_the_first_edge_of_the_plateau_in_any_length_unit(unit, rest, cut):
    # Twenty Angstrom of equal absorption, interrupted by a nine Angstrom gap.
    expected = np.array([v if v <= cut else v + 9 for v in (1, 10, 19)]) * C / rest
    for split in (False, True):
        offsets = [0, cut, cut + 9, 29]
        if split:
            offsets.insert(3, cut + 9 + (20 - cut) / 2)
        edges = SimArray(np.array(offsets) + rest, "1e-8 cm").in_units(unit)
        transmission = [0.5, 1, 0.5] + ([0.5] if split else [])
        result = absorption_line(edges, transmission, rest_wavelength=rest)
        assert float(result["rest_ew"]) == pytest.approx(10, rel=1e-12)
        np.testing.assert_allclose(result["velocity_percentiles"], expected, rtol=3e-12)
        assert float(result["dv90"]) == pytest.approx(expected[-1] - expected[0], rel=1e-12)


@pytest.mark.parametrize("mode", ["depth", "optical_depth"])
@pytest.mark.parametrize("unit", ["km s^-1", "m s^-1", "kpc Gyr^-1"])
@pytest.mark.parametrize("cut", [1, 10, 19])
def test_velocity_plateau_uses_physical_channel_integrals_even_for_irrational_depth(mode, unit, cut):
    # At constant unit optical depth the normalized deficit is 1 - exp(-1).
    ray = {
        "velocity_edges": SimArray(np.array([0, cut, cut + 9, 29]) + 6563.0, "km s^-1").in_units(unit),
        "velocity_column": [cut, 0.0, 20 - cut],
    }
    result = sightline_absorption(ray, rest_wavelength=5000, integrated_cross_section=1, weight=mode)
    expected = [6563 + (v if v <= cut else v + 9) for v in (1, 10, 19)]
    np.testing.assert_allclose(result["velocity_percentiles"], expected, rtol=0, atol=1e-10)
    assert float(result["rest_ew"]) == pytest.approx(-np.expm1(-1) * 20 * 5000 / C)


@pytest.mark.parametrize("unit", ["1e-8 cm", "m"])
@pytest.mark.parametrize("shift", [-1e-9, 1e-9])
def test_resolved_weight_change_moves_the_percentile_across_the_gap(unit, shift):
    edges = SimArray([6563.0, 6564.0, 6573.0, 6592.0], "1e-8 cm").in_units(unit)
    result = absorption_line(edges, [0.5 + shift, 1, 0.5], rest_wavelength=6563)
    first = float(result["velocity_percentiles"][0]) * 6563 / C
    if shift < 0:
        assert first < 1
    else:
        assert first > 10


def test_native_adjacent_transmissions_are_distinct():
    for value, lo, hi in ((np.nextafter(0.5, 1), 9.9, 10.1), (0.5, 0.9, 1.1)):
        result = absorption_line([1, 2, 11, 30], [value, 1, 0.5], rest_wavelength=1)
        assert lo < float(result["velocity_percentiles"][0]) / C < hi


def ppv(hidden, missing):
    weights = SimArray([[[2.0, 4.0]], [[hidden, 3.0]]], "Msol")
    bad = np.zeros_like(np.asarray(weights), dtype=bool)
    bad[1, 0, 0] = missing
    return {"cube": np.ma.array(weights, mask=bad), "x_axis": "x", "y_axis": "y"}


@pytest.mark.parametrize("mask", [None, np.ones((2, 1), dtype=bool)])
@pytest.mark.parametrize("operation", ["spectrum", "x", "y"])
def test_ppv_preserves_wrapped_weight_units_with_and_without_a_selection(mask, operation):
    data = ppv(6, False)
    if operation == "spectrum":
        results = (ppv_spectrum(data, mask), PPVSpectrum(mask).process(data))
        expected = [8, 7]
    else:
        results = (position_velocity(data, operation, mask), PositionVelocity(axis=operation, mask=mask).process(data))
        expected = [[2, 4], [6, 3]] if operation == "x" else [[8, 7]]
    for result in results:
        np.testing.assert_array_equal(result.in_units("Msol"), expected)


@pytest.mark.parametrize("hidden", [0, 1e30])
def test_ppv_unknown_channels_in_selected_pixels_prevent_a_complete_spectrum(hidden):
    data = ppv(hidden, True)
    for mask in (None, np.ones((2, 1), dtype=bool)):
        with pytest.raises(ValueError, match="masked"):
            ppv_spectrum(data, mask)
        with pytest.raises(ValueError, match="masked"):
            position_velocity(data, "x", mask)
    subset = np.array([[True], [False]])
    np.testing.assert_array_equal(ppv_spectrum(data, subset), [2, 4])
    np.testing.assert_array_equal(position_velocity(data, "y", subset), [[2, 4]])


def test_channel_integrals_keep_their_relative_weights_through_optical_depth_conversion():
    # The first channel carries exactly 5% of the column even though its
    # width and the absorption strength are both awkward binary fractions.
    ray = {"velocity_edges": [0.0, 0.3, 20.0, 24.2], "velocity_column": [1, 0, 19]}
    for cross_section in (0.3, 1e-19, 1.0):
        q = sightline_absorption(
            ray, rest_wavelength=1200, integrated_cross_section=cross_section, weight="optical_depth"
        )
        assert float(q["velocity_percentiles"][0]) == pytest.approx(0.3)


@pytest.mark.parametrize("unit", ["m", "1e-8 cm"])
def test_selected_edge_precision_does_not_depend_on_the_number_of_equal_depth_channels(unit):
    wave = 6563.0
    for n in (1, 16, 128):
        offset = np.r_[0.0, 1.0, np.linspace(10, 29, n + 1)]
        edges = SimArray(wave + offset, "1e-8 cm").in_units(unit)
        for shift in (0.0, 1e-10):
            flux = [0.5 + shift, 1] + [0.5] * n
            v = absorption_line(edges, flux, rest_wavelength=wave)["velocity_percentiles"]
            assert float(v[0]) * wave / C == pytest.approx(10 if shift else 1, abs=1e-8)


def test_spectral_method_versions_and_replay_of_both_post_operations():
    from pynbodyext.calculate import Bin1D, CalculatorBase
    from pynbodyext.properties import PPVCube, SightlineAbsorption

    sky = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
    cube = PPVCube(sky, [-1, 0, 1])
    assert PPVSpectrum.version == PositionVelocity.version == 2
    assert SightlineAbsorption.signature_version == 3
    for node in (cube.spectrum(), cube.position_velocity(axis="x")):
        assert CalculatorBase.from_key(node.signature_key).signature_key == node.signature_key


def test_channel_kernel_rejects_ambiguous_support():
    from pynbodyext.kernels.spectra import absorption_percentiles

    axis = np.array([0.0, 1.0, 2.0])
    weights = np.array([1.0, 1.0])
    with pytest.raises(ValueError, match="weights"):
        absorption_percentiles(axis, np.ma.array(weights, mask=[True, False]))
    with pytest.raises(ValueError, match="edges"):
        absorption_percentiles(axis, weights, coordinate=axis[::-1])
    with pytest.raises(ValueError, match="precision"):
        absorption_percentiles(axis, weights, edge_precision=np.nan)
    assert np.isnan(absorption_percentiles(axis, np.zeros(2))).all()
