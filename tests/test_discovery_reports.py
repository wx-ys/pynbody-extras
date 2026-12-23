"""Check that the public measurement docs suffice to read the returned reports."""

import inspect
import re
from dataclasses import fields

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.properties import DehnenBar, ParticleSample, first_infall, particle_trajectories


def _sections(entry):
    _, *blocks = re.split(r"^([\w ]+)\n-+\n", inspect.getdoc(entry), flags=re.MULTILINE)
    return dict(zip(blocks[::2], blocks[1::2], strict=True))


def _frame(radius, particle_id=17):
    gas = pynbody.new(gas=1)
    gas["iord"] = np.array([particle_id])
    gas["pos"] = SimArray([[radius, 0.0, 0.0]], "kpc")
    gas["vel"] = SimArray(np.zeros((1, 3)), "km s^-1")
    gas["temp"] = SimArray([2000.0], "K")
    return ParticleSample([17], fields={"temp": "K"})(gas)


def test_infall_report_names_and_snapshot_keys():
    tracks = particle_trajectories({42: _frame(1), 40: _frame(10), 41: _frame(10)})
    radius = {40: 10, 41: 11, 42: 12}
    times = {40: 5.0, 41: 5.2, 42: 5.5}
    (event,) = first_infall(tracks, radius, times_gyr=times, temperature_field="temp")
    assert (event.query_index, event.particle_id) == (0, 17)
    assert event.outer.bounds_gyr == (5.0, 5.2) and event.inner.bounds_gyr == (5.2, 5.5)
    assert event.outer.reason is event.inner.reason is None
    assert event.delay_bounds_gyr == (0, 0.5)
    assert event.outer.refs == event.inner.refs == (None, None)
    assert (event.tmax_k, event.tmax_snapshot, event.tmax_time_gyr, event.tmax_ref) == (2000, 40, 5.0, None)
    with pytest.raises(ValueError, match="times_gyr missing for snapshot 40"):
        first_infall(tracks, radius, times_gyr=dict(enumerate(times.values())))

    sections = _sections(first_infall)
    names = {field.name for record in (event, event.outer) for field in fields(record)}
    assert names <= set(re.findall(r"\w+", sections["Returns"]))
    assert {"tracks.snapshots", "times_gyr", "radius_kpc", "particle_trajectories"} <= set(
        re.findall(r"[\w.]+", sections["Notes"])
    )


def test_infall_flags_distinguish_missing_frames_particles_and_snapshot_jumps():
    left, right = _frame(12), _frame(1)
    for frames, reason, expected in (
        ({40: left, 41: None, 42: right}, "missing", (None, 42)),
        ({40: left, 41: _frame(5, 99), 42: right}, "particle_missing", (None, 42)),
        ({40: left, 42: right}, "snapshot_gap", (None, 42)),
        ({42: right}, "left_censored", (None, 42)),
        ({40: left}, "right_censored", (40, None)),
    ):
        times = {snap: snap / 10 for snap, frame in frames.items() if frame is not None}
        (event,) = first_infall(particle_trajectories(frames), 10, times_gyr=times)
        assert event.outer.snapshots == expected
        assert event.outer.reason == reason and event.delay_bounds_gyr is None
        assert reason in _sections(first_infall)["Notes"]


def test_dehnen_fixed_window_report_includes_effective_radii_errors_and_provenance():
    stars = pynbody.new(star=8)
    x = np.array([-3, -2, -1, -0.5, 0.5, 1, 2, 3])
    zeros = np.zeros_like(x)
    stars["pos"] = SimArray(np.c_[x, zeros, zeros], "kpc")
    stars["vel"] = SimArray(np.c_[zeros, -12 * x, zeros], "km s^-1")
    stars["mass"] = SimArray(np.ones_like(x), "Msol")
    report = DehnenBar(region=(1, 3, 1.5), diagnostics=True).run(stars).value
    assert report.detected and report.reason is None
    assert (report.method, report.version, report.selection) == ("dehnen", "0.6.3", "fixed")
    assert (report.mode, report.count) == (2, 4)
    radii = [float(report[key].in_units("kpc")) for key in ("R0", "Rm", "R1")]
    np.testing.assert_allclose(radii, [np.sqrt(0.625), 1.5, np.sqrt(6.5)])
    assert report.pattern_speed.in_units("km s^-1 kpc^-1") == pytest.approx(-12)
    assert report.pattern_speed_error.in_units("km s^-1 kpc^-1") == 0
    assert report.angle_error.in_units("rad") == 0 and np.isnan(report.angle_speed_correlation)
    assert report.moments["sample_id"] and "disc" not in report
    failed = DehnenBar(region=(1, 3, 2.75))(stars)
    assert not failed.detected and failed.reason == "degenerate_window" and np.isnan(failed.pattern_speed)

    sections = _sections(DehnenBar)
    assert set(report) | {"disc"} <= set(re.findall(r"\w+", sections["Returns"]))
    for term in ("fixed", "km s^-1 kpc^-1", "rad", "kpc", "0.6.3"):
        assert term in sections["Returns"]
    for term in ("degenerate_window", "too_few_particles", "weak_signal", "dW/dt"):
        assert term in sections["Notes"]
