"""Independent orbital sections in a separable meridional oscillator."""

import numpy as np
import pytest
from pynbody.array import SimArray

from examples.action_sections import loop_action, section_actions
from pynbodyext.properties import OrbitTrack


def _oscillator(ratio, *, turns=260, dt_sign=1):
    # On the sampled annulus the potential is a sum of oscillators centred
    # at R=5 and z=0. Lz vanishes and R never crosses the axis.
    t = dt_sign * np.arange(96 * turns) * (2 * np.pi / 96)
    zero = np.zeros_like(t)
    x = np.column_stack((5 + np.sin(ratio * t), zero, 0.45 * np.sin(t + 0.3)))
    v = 45 * np.column_stack((ratio * np.cos(ratio * t), zero, 0.45 * np.cos(t + 0.3)))
    return OrbitTrack(
        time=SimArray(t / 45, "kpc s km^-1"),
        position=SimArray(1000 * x, "pc"),
        velocity=SimArray(v, "km s^-1"),
        energy=SimArray(np.full((len(t), 1), 0.5 * 45**2 * (ratio**2 + 0.45**2)), "km^2 s^-2"),
    )


@pytest.mark.parametrize("direction", [1, -1])
def test_section_areas_match_independent_oscillators(direction):
    result = section_actions(_oscillator(np.sqrt(2), dt_sign=direction))
    np.testing.assert_allclose(result.in_units("kpc km s^-1"), [45 / np.sqrt(2), 45 * 0.45**2 / 2], rtol=0.002)


def test_short_closed_and_rotating_tracks_cannot_supply_an_area():
    assert np.isnan(section_actions(_oscillator(np.sqrt(2), turns=10))).all()
    assert np.isnan(section_actions(_oscillator(1))).all()
    drifting = _oscillator(np.sqrt(2))
    drifting.energy[-1] *= 1.01
    assert np.isnan(section_actions(drifting)).all()
    rotating = _oscillator(1)
    rotating["pattern_speed"] = SimArray(21, "km s^-1 kpc^-1")
    with pytest.raises(ValueError, match="static"):
        section_actions(rotating)


def test_agreeing_island_areas_do_not_enclose_the_oscillation_centre():
    # A translated island and its reflection give the very same area.
    theta = np.arange(241) * np.sqrt(2) * np.pi
    z, vz = 0.5 * np.cos(theta), 20 * np.sin(theta)
    assert loop_action(z, vz, vertical=True) == pytest.approx(5, rel=0.002)
    for offset in [-1.0, 1.0]:
        assert np.isnan(loop_action(z + offset, vz, vertical=True))
        assert np.isnan(loop_action(z + 5, vz + 30 * offset, vertical=False))
