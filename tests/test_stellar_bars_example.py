"""Exercise the stellar bar guide on a small disc with an analytic m=2 signal."""

import numpy as np
import pytest


def test_example_recovers_the_stellar_peak_and_distinguishes_the_fixed_window():
    from examples.stellar_bars import measure, synthetic_disc

    sim = synthetic_disc()
    assert len(sim.star) == 32 < len(sim)
    results = measure(sim, pattern_speed=True)
    modes, bar = results["modes"], results["bar"]
    np.testing.assert_array_equal(modes["count"], [8, 8, 8, 8])
    np.testing.assert_allclose(modes["amplitude"][:, 0], [0.25, 0.40, 0.30, 0.05])
    np.testing.assert_allclose(modes["angle"][:, 0].in_units("deg"), 30)
    assert bar["detected"]
    np.testing.assert_array_equal(bar["mask"], [True, True, True, False])
    assert float(bar["length"].in_units("kpc")) == pytest.approx(3.5)
    assert float(bar["peak_radius"].in_units("kpc")) == pytest.approx(2)
    assert float(bar["pattern_speed"].in_units("km s^-1 kpc^-1")) == pytest.approx(30)

    window = results["fixed"]
    assert window.detected and window.selection == "fixed" and window.count == 24
    # The selected stars have circular velocities. The radial flux term vanishes.
    # At radii 1, 2 and 3 kpc the window offsets in R^2 are 3/4, 0 and 5/8.5.
    q = np.array([0.75, 0, 5 / 8.5])
    weights = (1 - q) ** 2 * (1 + 2 * q) * [0.25, 0.40, 0.30]
    expected = np.average([20, 30, 20], weights=weights)
    assert float(window.pattern_speed.in_units("km s^-1 kpc^-1")) == pytest.approx(expected)
    assert float(window.pattern_speed_error.in_units("km s^-1 kpc^-1")) > 0
    assert not results["auto"].detected and results["auto"].reason == "too_few_particles"
    # The planar inertia weights every ring by its squared radius as well as its harmonic.
    inertia_weights = np.square([1, 2, 3, 4]) * [0.25, 0.40, 0.30, 0.05]
    inertia_speed = np.average([20, 30, 20, 20], weights=inertia_weights)
    assert float(results["inertia"].in_units("km s^-1 kpc^-1")) == pytest.approx(inertia_speed)


@pytest.mark.parametrize("speed", [True, False])
def test_saved_columns_and_fourier_dictionary_support_only_the_requested_outputs(speed):
    from examples.stellar_bars import measure, synthetic_disc
    from pynbodyext.calculate import ValueCodec
    from pynbodyext.properties import bar_structure

    sim = synthetic_disc()
    if not speed:
        del sim["vel"]
    results = measure(sim, pattern_speed=speed)
    codec = ValueCodec(portable_only=True)
    saved, modes = codec.decode(codec.encode((results["columns"], results["modes"])))
    peak = saved.profile.bar(pattern_speed=speed)
    assert peak.detected and peak.method == "peak_ring"
    assert peak.strength == pytest.approx(0.4)
    assert bar_structure(modes)["detected"]
    rejected = bar_structure(modes, min_bins=4)
    assert not rejected["detected"] and np.isnan(rejected["length"])
    if speed:
        assert float(peak.peak_pattern_speed.in_units("km s^-1 kpc^-1")) == pytest.approx(30)
    else:
        assert peak.peak_pattern_speed is None
        assert "pattern_speed" not in modes and "pattern_speed" not in results["bar"]
        assert not {"fixed", "auto", "inertia"}.intersection(results)
        with pytest.raises(KeyError, match="pattern_speed2"):
            saved.profile.bar(pattern_speed=True)


def test_stellar_bars_walkthrough_reports_limits(capsys):
    from examples.stellar_bars import main

    main()
    output = capsys.readouterr().out
    assert "peak_ring" in output and "km s^-1 kpc^-1" in output
    assert "too_few_particles" in output and "pattern_speed2" in output
    assert "min_bins=4" in output and "detected=False" in output
