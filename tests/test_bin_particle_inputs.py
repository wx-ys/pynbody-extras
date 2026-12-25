"""Particle kernels borrow the original membership without exposing a live query service."""

from dataclasses import dataclass

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins._groups import register_columns
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY


def _check_inputs(inputs, grid):
    assert inputs.sim is grid.sim
    assert not hasattr(inputs, "cache")
    assert not hasattr(inputs, "stat")
    assert not hasattr(inputs, "select")
    assert not hasattr(inputs.model, "owner")
    with pytest.raises(TypeError):
        inputs["count"]
    labels = inputs.model.particle_bin
    assert np.shares_memory(labels, grid.model.particle_bin)
    assert not labels.flags.writeable
    np.testing.assert_array_equal(labels, [0, 1, -1])


def test_shared_kernel_preserves_membership_lazy_families_and_one_evaluation(monkeypatch):
    @dataclass(frozen=True, kw_only=True)
    class Settings:
        multiplier: int = 2

    sim = pynbody.new(star=3)
    sim["x"][:] = [0.25, 1.25, 3]
    grid = Bin1D("x", edges=[0, 1, 2])(sim)
    previous = grid.model.particle_bin.flags.writeable
    calls = []

    def measure(inputs, settings):
        _check_inputs(inputs, grid)
        calls.append(settings)
        return {"one": np.ones(inputs.nbins), "two": np.full(inputs.nbins, settings.multiplier)}

    registry = DEFAULT_REGISTRY
    registry.derived_keys()
    monkeypatch.setitem(
        registry.derived._specs, registry.result_type, registry.derived._specs[registry.result_type].copy()
    )
    register_columns({"one": "probe_particle_1", "two": "probe_particle_2"}, Settings, measure, version=1)
    np.testing.assert_array_equal(grid["probe_particle_1"], [1, 1])
    np.testing.assert_array_equal(grid["probe_particle_2"], [2, 2])
    assert calls == [Settings()]
    assert grid.nsubs == 0
    assert grid.model.particle_bin.flags.writeable == previous


def test_extrema_kernel_borrows_identical_rows_without_other_grid_operations(monkeypatch):
    from pynbodyext.calculate.bins import extrema

    sim = pynbody.new(star=3)
    sim["x"][:] = [0.25, 1.25, 3]
    sim["mass"] = pynbody.array.SimArray([4.0, 9.0, 99.0], "Msol")
    grid = Bin1D("x", edges=[0, 1, 2])(sim)
    original = extrema.bin_indices

    def checked(values, groups, mode):
        _check_inputs(groups, grid)
        return original(values, groups, mode)

    monkeypatch.setattr(extrema, "bin_indices", checked)
    np.testing.assert_array_equal(grid[grid.queries.extrema("mass").index], [0, 1])


def test_particle_kernel_only_receives_declared_readonly_columns(monkeypatch):
    from pynbodyext.calculate.bins._particle_inputs import particle_kernel
    from pynbodyext.calculate.bins.extensions import derived

    registry = DEFAULT_REGISTRY
    registry.derived_keys()
    monkeypatch.setitem(
        registry.derived._specs, registry.result_type, registry.derived._specs[registry.result_type].copy()
    )

    @derived(version=1, requires=("count",), raw=True)
    @particle_kernel
    def probe_particle_fields(inputs):
        assert set(inputs.columns) == {"count"}
        with pytest.raises(KeyError):
            inputs.columns["mass.sum"]
        with pytest.raises(ValueError, match="read-only"):
            inputs.columns["count"][0] = 3
        return inputs.columns["count"]

    grid = Bin1D("x", edges=[-1, 1])(pynbody.new(star=2))
    np.testing.assert_array_equal(grid[probe_particle_fields()], [2])
