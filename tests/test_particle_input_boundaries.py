"""Check the snapshot and live membership boundaries shared by scientific hosts."""

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pynbody
import pytest


def test_numerical_functions_have_no_snapshot_or_calculator_arguments():
    from pynbodyext import kernels

    violations = []
    for path in Path(kernels.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module == "pynbody.snapshot":
                violations.append((path.name, node.lineno))
            if isinstance(node, ast.arg) and node.arg in {"sim", "params"}:
                violations.append((path.name, node.lineno))
    assert not violations


@pytest.mark.parametrize(
    ("blocked", "statement"),
    [
        (
            ("_projection", "_measurements._dynamics"),
            "from pynbodyext.extensions.properties import chemistry, lensing, photometry",
        ),
        (("statistics",), "from pynbodyext.calculate.bins._measurements import _spectroscopy, _kinematics, _dynamics"),
    ],
)
def test_independent_measurements_load_without_unrelated_bin_operations(blocked, statement):
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import sys
for name in {blocked!r}:
    sys.modules["pynbodyext.calculate.bins." + name] = None
{statement}
""",
        ],
        check=True,
    )


def test_property_and_bin_measurement_borrow_the_same_read_only_membership(monkeypatch):
    from pynbodyext.calculate import Bin1D
    from pynbodyext.calculate.bins._measurements import _spin
    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs
    from pynbodyext.extensions.properties import spin

    sim = pynbody.new(star=3)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["x"][:] = [0.25, 1, 3]
    sim["mass"][:] = 1
    grid = Bin1D("r", edges=[0, 1, 2])(sim)
    original = spin.measure
    seen = []

    def checked(source, view, *args):
        assert isinstance(view, ParticleInputs)
        assert view.sim is source is sim
        for name in ("particle_bin", "bin_data", "bin_indptr"):
            borrowed = getattr(view.model, name)
            assert np.shares_memory(borrowed, getattr(grid.model, name))
            assert not borrowed.flags.writeable
            with pytest.raises(ValueError):
                borrowed.flags.writeable = True
        seen.append(view)
        return original(source, view, *args)

    monkeypatch.setattr(spin, "measure", checked)
    monkeypatch.setattr(_spin, "measure", checked)
    config = SimpleNamespace(bins=grid, component=None, reference=(0, 0, 1))
    result = spin.SpinProfile(config.reference).calculate(sim, config)
    query = grid.queries.spin()
    np.testing.assert_array_equal(result["count"], grid[query.count])
    np.testing.assert_array_equal(result["mass"], grid[query.mass])
    assert len(seen) == 2  # One property calculation, one shared group for both columns.
    grid._invalidate_extension_caches()
    np.testing.assert_array_equal(result["count"], grid[query.count])
    assert len(seen) == 3
    assert grid.nsubs == 0


@pytest.mark.parametrize("dynamic", [False, True])
def test_science_borrows_read_only_axis_bounds_and_independent_units(dynamic):
    from pynbody.array import SimArray

    from pynbodyext.calculate import Bin1D, ConstantProperty
    from pynbodyext.calculate.bins._particle_inputs import particle_inputs

    sim = pynbody.new(gas=2, star=2)
    sim["pos"].units = "kpc"
    sim["x"][:] = [0.25, 1.25, 2.5, 3.5]
    bounds = SimArray([0.0, 2.0, 4.0], "kpc")
    x = Bin1D("x", edges=ConstantProperty(bounds) if dynamic else bounds)
    y = Bin1D("y", lows=[-1.0, 2.0], highs=[1.0, 3.0], include_rightmost=False)
    grid = (x @ y)(sim)
    area = grid["measure"].copy()
    view = particle_inputs(grid)
    for current in (view, view.gas, view.star):
        assert not hasattr(current.model, "axes_specs")
        for host, axis in zip(grid.axes, current.axes, strict=True):
            assert axis.alias == host.alias and axis.include_rightmost == host.include_rightmost
            np.testing.assert_equal(np.asarray(axis.edges), np.asarray(host.edges))
            for attr in ("mins", "maxs"):
                borrowed, source = getattr(axis, attr), getattr(host, attr)
                assert np.shares_memory(borrowed, source)
                assert not borrowed.flags.writeable and source.flags.writeable
                assert borrowed.units == source.units
                with pytest.raises(ValueError):
                    borrowed[0] = -100
                with pytest.raises(ValueError):
                    borrowed.flags.writeable = True
                borrowed.units = "Mpc"
                assert str(source.units) == "kpc"
    np.testing.assert_array_equal(grid["measure"], area)
    np.testing.assert_array_equal(grid.axes[0].widths, [2.0, 2.0])


def test_derived_columns_cannot_mutate_live_axis_geometry(monkeypatch):
    from pynbodyext.calculate import Bin1D, BinNDResult, derived
    from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY

    DEFAULT_REGISTRY.derived_keys()
    specs = DEFAULT_REGISTRY.derived._specs
    monkeypatch.setitem(specs, BinNDResult, specs[BinNDResult].copy())

    @derived("guard_axis_bounds", version=1, requires=("count", "mass.sum"))
    def guarded(columns):
        with pytest.raises(ValueError):
            columns.axes[0].mins[0] = 0.75
        mass = columns["mass.sum"]
        with pytest.raises(ValueError):
            mass.flags.writeable = True
        mass.units = "kg"
        return columns["count"]

    sim = pynbody.new(star=2)
    sim["mass"].units = "Msol"
    sim["x"][:] = [0.25, 1.5]
    grid = Bin1D("x", edges=[0.0, 1.0, 2.0])(sim)
    np.testing.assert_array_equal(grid[guarded()], [1, 1])
    np.testing.assert_array_equal(grid.axes[0].mins, [0.0, 1.0])
    assert str(grid["mass.sum"].units) == "Msol"
