"""Integer counts and indices have the same scalar contract across scientific APIs."""

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.properties import EllipsoidProfile, FourierModes, IterativeUnbinding, SelfBinding
from pynbodyext.properties.bin_statistics import conditional_distribution
from pynbodyext.properties.environment import neighbour_density
from pynbodyext.properties.matching import stratified_sample


def _radial():
    return Bin1D("r", edges=[0, 2])


@pytest.mark.parametrize(
    "value", [np.timedelta64(3, "s"), np.timedelta64("NaT"), True, np.bool_(True), 3.0, np.array(3)]
)
@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda n: _radial().queries.fourier(m=n), "m must be an integer of at least 0"),
        (lambda n: FourierModes(_radial(), min_particles=n), "min_particles must be an integer of at least 1"),
        (lambda n: neighbour_density([[0, 0, 0]], k=n), "k must be an integer of at least 1"),
        (lambda n: stratified_sample([1], [0, 2], per_bin=n), "per_bin must be an integer >= 1"),
        (lambda n: SelfBinding(threads=n), "threads must be a nonnegative integer"),
        (lambda n: IterativeUnbinding(max_iterations=n), "max_iterations must be a positive integer"),
        (lambda n: EllipsoidProfile(_radial(), min_particles=n), "min_particles must be an integer >= 3"),
        (lambda n: _radial().queries.extrema("rho").sample("vel", component=n), "component"),
        (lambda n: conditional_distribution([1, 2], n, edges=[0, 1, 2]), "existing axis"),
    ],
)
def test_invalid_measurement_integer_fails_before_execution(call, message, value):
    with pytest.raises(ValueError, match=message):
        call(value)


@pytest.mark.parametrize("scalar", [int, np.int32, np.uint64])
def test_valid_integer_types_survive_recipe_replay_and_query_normalization(scalar):
    for calc, field in (
        (SelfBinding(threads=scalar(0)), "threads"),
        (IterativeUnbinding(max_iterations=scalar(1)), "max_iterations"),
        (EllipsoidProfile(_radial(), min_particles=scalar(3)), "min_particles"),
        (FourierModes(_radial(), min_particles=scalar(1)), "min_particles"),
    ):
        replay = CalculatorBase.from_key(calc.signature_key)
        assert replay.signature_key == calc.signature_key
        assert type(getattr(replay, field)) is scalar
    queries = _radial().queries
    assert queries.fourier(m=scalar(0)).amplitude == queries.fourier(m=0).amplitude
    sample = stratified_sample([1], [0, 2], per_bin=scalar(1), seed=scalar(0))
    assert type(sample.seed) is int and sample.seed == 0


def test_minimum_is_inclusive_and_does_not_coerce_floats():
    with pytest.raises(ValueError, match="min_particles must be an integer >= 3"):
        EllipsoidProfile(_radial(), min_particles=np.uint64(2))
    with pytest.raises(ValueError, match="seed must be an integer >= 0"):
        stratified_sample([1], [0, 2], per_bin=1, seed=np.int32(-1))
    with pytest.raises(ValueError, match="m must be an integer of at least 0"):
        _radial().queries.fourier(m=np.int64(-1))


@pytest.fixture
def grid():
    sim = pynbody.new(dm=3)
    sim["x"] = [0.5, 1.5, 2.5]
    sim["y"] = [0.5, 0.5, 0.5]
    return (Bin1D("x", edges=[0, 1, 2, 3]) @ Bin1D("y", edges=[0, 1]))(sim)


@pytest.mark.parametrize("index", [True, np.bool_(False), np.timedelta64(1, "ns"), np.timedelta64("NaT")])
def test_axis_lookup_rejects_non_integer_indices(grid, index):
    with pytest.raises(TypeError, match="axis"):
        grid.axes[index]


@pytest.mark.parametrize("axis", [False, True])
def test_particle_bin_indices_and_boolean_masks_have_distinct_meanings(grid, axis):
    def select(index):
        return grid.particles_at_bin[(index, 0) if axis else index]["x"]

    for invalid in (True, [True, 2], np.timedelta64(1, "ns"), [np.timedelta64(1, "ns"), 2]):
        with pytest.raises(TypeError, match="selector"):
            select(invalid)
    np.testing.assert_array_equal(select([True, False, True]), [0.5, 2.5])
    np.testing.assert_array_equal(select([np.int32(-1), np.uint64(0)]), [0.5, 2.5])
    np.testing.assert_array_equal(select(slice(None, None, 2)), [0.5, 2.5])
    with pytest.raises(ValueError, match="Repeated"):
        select([-1, 2])
    with pytest.raises(IndexError, match="out of range"):
        select(3)
    assert grid.axes[np.int32(-1)] is grid.axes["y"]
