"""Geometry, tracing and reflection at public boundaries."""

import logging
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pynbody
import pytest

from pynbodyext.filters import Ellipsoid
from pynbodyext.log import DuplicateFilter
from pynbodyext.transforms.wrap import WrapTransformation
from pynbodyext.util._type import has_signature, import_object
from pynbodyext.util.camera import Camera
from pynbodyext.util.perf import PerfStats, ProfileInfo


class Host:
    class Member:
        pass


def test_nested_class_resolution():
    assert import_object(f"{__name__}.Host.Member") is Host.Member


def test_signature_must_be_callable():
    assert not has_signature(SimpleNamespace(signature="abc"))


def test_duplicate_filter_handles_arrays():
    check = DuplicateFilter()
    for n in [0, 1]:
        assert check.filter(logging.LogRecord("test", 20, "a.py", 1, "x=%s", (np.array([1, n]),), None))


def test_profile_context_lifetime():
    stats = PerfStats()
    with pytest.raises(RuntimeError), stats.step("before"):
        pass
    with stats:
        pass
    with pytest.raises(RuntimeError), stats.step("after"):
        pass


def test_peak_between_profile_steps():
    with PerfStats() as stats:
        data = bytearray(500000)
        del data
        with stats.step("empty"):
            pass
    assert max(stats._step_peaks) >= 500000


def test_ambient_peak_is_preserved():
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        bytearray(500000)
        peak = tracemalloc.get_traced_memory()[1]
        with PerfStats() as stats, stats.step("external"):
            pass
        assert tracemalloc.get_traced_memory()[1] >= peak
    finally:
        if started:
            tracemalloc.stop()


def test_profile_format():
    assert repr(ProfileInfo()) == "ProfileInfo(Time=-, Mem=-, Peak=-, RSSΔ=-)"


def test_nearly_parallel_north_preserves_orthogonality():
    cam = Camera([0] * 3, [2, 3, 5], 1, 1, 2, north=[2.00000000001, 3, 5])
    assert abs(cam.horizontal @ cam.normal) < 1e-14


@pytest.mark.parametrize("a", [-1, np.inf, 0])
def test_ellipsoid_volume_requires_positive_axes(a):
    with pytest.raises(ValueError, match="semiaxes"):
        Ellipsoid(a, 1, 2).volume()


@pytest.mark.parametrize(
    "convention,z", [("center", 1.6e308), ("center", -1.6e308), ("upper", -1.6e308), ("minirange", 1.6e308)]
)
def test_periodic_shift_overflow_precedes_all_writes(convention, z):
    sim = pynbody.new(1)
    sim["pos"].units = "kpc"
    sim["pos"][:] = [[1.1e308, 0., z]]
    original = sim["pos"].copy()
    with pytest.raises(ValueError, match="offset"):
        WrapTransformation(sim, 1e308, convention)
    np.testing.assert_array_equal(sim["pos"], original)
    assert sim.current_transformation() is None


def test_periodic_shift_must_fit_destination_precision():
    sim = pynbody.new(1)
    del sim["pos"]
    sim["pos"] = np.array([[0., 0., -1e38]], dtype=np.float32)
    original = sim["pos"].copy()
    with pytest.raises(ValueError, match="offset"):
        WrapTransformation(sim, 5e38, "upper")
    np.testing.assert_array_equal(sim["pos"], original)
