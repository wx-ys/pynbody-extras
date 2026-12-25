"""Discrete annular harmonics, signed pattern speeds and phase coherence."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.extensions.properties.generic import PatternSpeed
from pynbodyext.properties import BarStructure, FourierModes, bar_structure


def galaxy(angles=(89, -89, -85, -60), contrasts=(0.4, 0.8, 0.5, 0.3), omega=-12.0):
    sim = pynbody.new(star=4 * len(angles))
    phase = np.deg2rad(np.repeat(angles, 4) + np.tile([0, 90, 180, 270], len(angles)))
    radius = np.repeat(np.arange(1, len(angles) + 1), 4)
    pos = np.c_[np.cos(phase), np.sin(phase), np.zeros_like(phase)] * radius[:, None]
    sim["pos"] = SimArray(1e3 * pos, "pc")
    sim["vel"] = SimArray(1e3 * omega * np.c_[-pos[:, 1], pos[:, 0], pos[:, 2]], "m s^-1")
    sim["mass"] = SimArray(1 + np.repeat(contrasts, 4) * np.tile([1, -1, 1, -1], len(angles)), "Msol")
    return sim


def rings():
    return Bin1D("rxy", edges=[0, 1500, 2500, 3500, 4500, 5500])


def test_exact_harmonics_independent_of_angular_bins_and_signed_inertia():
    sim = galaxy()
    data = FourierModes(rings(), modes=(0, 1, 2, 4))(sim)
    assert data["amplitude"].shape == (5, 4)
    np.testing.assert_array_equal(data["count"], [4, 4, 4, 4, 0])
    np.testing.assert_allclose(data["amplitude"][:4, 0], 1)
    np.testing.assert_allclose(data["amplitude"][:4, 1], 0, atol=1e-14)
    np.testing.assert_allclose(data["amplitude"][:4, 2], [0.4, 0.8, 0.5, 0.3])
    np.testing.assert_allclose(data["angle"][:4, 2].in_units("deg"), [89, -89, -85, -60])
    np.testing.assert_allclose(data["pattern_speed"][:4, 2:].in_units("km s^-1 kpc^-1"), -12)
    np.testing.assert_allclose(
        data["coefficient"][:4, 2], np.array([0.4, 0.8, 0.5, 0.3]) * np.exp(-2j * np.deg2rad([89, -89, -85, -60]))
    )
    assert np.isnan(data["angle"][:, 0:2]).all()
    assert np.isnan(data["pattern_speed"][:, 0:2]).all()
    assert np.isnan(data["amplitude"][-1]).all()
    for i in range(4):
        reference = PatternSpeed()(sim[i * 4 : i * 4 + 4]).in_units("km s^-1 kpc^-1")
        np.testing.assert_allclose(data["inertia_pattern_speed"][i], reference)


def test_coherent_bar_tracks_wrapped_phase_and_gap_boundaries_after_replay():
    sim = galaxy()
    source = FourierModes(rings(), modes=(2,))
    calc = Pipeline({"modes": source, "bar": BarStructure(source=source)})
    codec = ValueCodec(portable_only=True)
    out = codec.decode(codec.encode(CalculatorBase.from_key(calc.signature_key)(sim)))
    result = out["bar"]
    assert result["detected"]
    assert result["strength"] == pytest.approx(0.8)
    np.testing.assert_array_equal(result["mask"], [True, True, True, False, False])
    np.testing.assert_allclose(result["length"].in_units("kpc"), 3.5)
    np.testing.assert_allclose(result["peak_radius"], 2)
    np.testing.assert_allclose(result["angle"].in_units("deg"), -89)
    np.testing.assert_allclose(result["pattern_speed"], -12)
    detached = out["modes"]
    detached["angle"] = detached["angle"].in_units("deg")
    detached["r_max"] = detached["r_max"].in_units("pc")
    again = bar_structure(detached)
    np.testing.assert_allclose(again["length"].in_units("kpc"), 3.5)
    np.testing.assert_array_equal(again["mask"], result["mask"])
    rejected = bar_structure(detached, min_bins=4)
    assert not rejected["detected"] and np.isnan(rejected["length"])
    assert not rejected["mask"].any()


def test_amplitude_threshold_includes_equality_despite_trigonometric_roundoff():
    sim = galaxy(angles=(0, 0, 0, 0), contrasts=(0.2, 0.2, 0.199, 0.19))
    result = BarStructure(source=FourierModes(rings()))(sim)
    np.testing.assert_array_equal(result["mask"], [True, True, False, False, False])


def test_gap_in_radial_coverage_ends_the_bar():
    bins = Bin1D("rxy", lows=[0, 1500, 2700], highs=[1500, 2500, 3500])
    result = BarStructure(source=FourierModes(bins))(galaxy())
    np.testing.assert_array_equal(result["mask"], [True, True, False])
    np.testing.assert_allclose(result["length"], 2.5)


def test_symmetric_or_undersampled_disk_has_no_defined_bar_or_frequency():
    sim = galaxy(contrasts=(0, 0, 0, 0))
    for threshold in (1, 5):
        data = FourierModes(rings(), modes=(2,), min_particles=threshold)(sim)
        assert np.isnan(data["pattern_speed"]).all()
        assert np.isnan(data["inertia_pattern_speed"]).all()
        assert not bar_structure(data)["detected"]


def test_undefined_directions_and_photometric_input_without_velocity():
    sim = galaxy()
    sim["pos"][0] = 0
    del sim["vel"]
    out = FourierModes(rings(), pattern_speed=False)(sim)
    assert out["count"][0] == 3
    assert "pattern_speed" not in out
    assert bar_structure(out)["detected"]


def test_pattern_estimator_agrees_with_finite_drift_and_inertia_with_non_circular_motion():
    sim = galaxy()
    rng = np.random.default_rng(71)
    sim["pos"][:] *= rng.uniform(0.95, 1.05, (len(sim), 1))
    sim["vel"][:] = rng.normal(0, 3e4, (len(sim), 3))
    modes = FourierModes(rings(), modes=(2,))
    data = modes(sim)
    start = sim["pos"].copy()
    delta = np.asarray(sim["vel"].in_units("km s^-1")) * 1.0e-7 * 1000
    shifted = FourierModes(rings(), modes=(2,), pattern_speed=False)
    sim["pos"][:] = np.asarray(start) + delta
    first = np.asarray(shifted(sim)["angle"][:4, 0])
    sim["pos"][:] = np.asarray(start) - delta
    second = np.asarray(shifted(sim)["angle"][:4, 0])
    sim["pos"][:] = start
    np.testing.assert_allclose(data["pattern_speed"][:4, 0], (first - second) / 2.0e-7, rtol=1.0e-7)
    for i in range(4):
        reference = PatternSpeed()(sim[i * 4 : i * 4 + 4]).in_units("km s^-1 kpc^-1")
        np.testing.assert_allclose(data["inertia_pattern_speed"][i], reference)


@pytest.mark.parametrize(
    "kwargs", [{"modes": (-1,)}, {"modes": ()}, {"modes": (2, 2)}, {"modes": (1.5,)}, {"min_particles": 0}]
)
def test_invalid_modes(kwargs):
    with pytest.raises(ValueError):
        FourierModes(rings(), **kwargs)(galaxy())


def test_missing_mode_or_ambiguous_geometry():
    with pytest.raises(ValueError):
        BarStructure(source=FourierModes(rings(), modes=(0, 1)))(galaxy())
    with pytest.raises(ValueError):
        FourierModes(Bin1D("r", edges=[0, 5000]))(galaxy())
    with pytest.raises(ValueError):
        BarStructure(source=FourierModes(rings()), phase_tolerance_deg=95)(galaxy())
