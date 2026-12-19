"""Public recipes on a shared halo frame and on a detached Study."""

import math

import numpy as np
import pynbody
import pytest
from test_database import write_snapshot

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import CalculatorBase, InMemoryResultStore, Pipeline
from pynbodyext.properties import (
    DirectionalCGM,
    FreeFallProfile,
    RadialTransport,
    StellarPhotometry,
    WindProfile,
    stack_profiles,
)


def test_replay_and_stack_directional_fluxes_on_reloaded_study(tmp_path):
    calc = WindProfile([0, 6, 20], line_of_sight=(0, 1, 0))
    with Database(tmp_path / "db") as db:
        roots = [db.register(write_snapshot(tmp_path / f"snap_{i}"), simulation="s", snapshot=str(i)) for i in range(2)]
        db.study(objects=roots, calculations={"wind": calc}).run().save(tmp_path / "out.json")
    table = StudyTable.load(tmp_path / "out.json")
    stack = stack_profiles(table, "mass_flux", label="wind")
    assert stack.values.shape == (3, 2, 2)
    np.testing.assert_array_equal(stack.counts, 2)
    assert all(stack.refs)
    np.testing.assert_array_equal(stack.values[1], next(iter(table)).cell("wind").value["mass_flux"])


def test_stacking_photometric_colours_uses_the_ring_axis_and_explicit_bands():
    s = pynbody.new(star=3)
    s["mass"].units, s["pos"].units = "Msol", "kpc"
    s["x"][:] = [0.5, 1, 1.5]
    s["mass"][:] = 1
    s["blue"] = np.array([0.0, 1.0, 2.0])
    s["red"] = np.array([1.0, 1.0, 1.0])
    profile = StellarPhotometry(("blue", "red"), [0, 1, 2], magnitudes=True)(s)
    stacked = stack_profiles([profile, None], "color")
    assert stacked.values.shape == (3, 2, 1)
    np.testing.assert_allclose(stacked.values[1, :, 0], profile["color"][0])
    with pytest.raises(ValueError, match="radial"):
        stack_profiles([profile], "r50")
    other = StellarPhotometry(("red", "blue"), [0, 1, 2], magnitudes=True)(s)
    with pytest.raises(ValueError, match="definition"):
        stack_profiles([profile, other], "magnitude")


def test_stack_checks_freefall_conventions_angular_cells_and_cone_geometry():
    s = pynbody.new(gas=3)
    s["mass"].units, s["pos"].units, s["vel"].units = "Msol", "kpc", "km s^-1"
    s["mass"][:] = 1
    s["x"][:] = [0.5, 1, 1.5]
    edges = [0, 1, 2]
    for first, second, field in (
        (FreeFallProfile(edges), FreeFallProfile(edges, definition="local"), "free_fall_time"),
        (WindProfile(edges), WindProfile(edges, polar_angle_deg=30), "mass_flux"),
        (
            DirectionalCGM(edges, [[1, 0, 0]], [1], field="mass", field_units="Msol"),
            DirectionalCGM(edges, [[0, 1, 0]], [1], field="mass", field_units="Msol"),
            "mean",
        ),
    ):
        with pytest.raises(ValueError, match="definition"):
            stack_profiles([first(s), second(s)], field)


def test_gadget_halo_wind_conserves_mass_and_directional_gas_coverage(subfind):
    gas = subfind.halos()[0].gas
    # Use independent physical arrays and centre on the mass-weighted local frame.
    snap = pynbody.new(gas=len(gas))
    mass = np.array(gas["mass"].in_units("Msol"), dtype=float)
    for key, unit in (("pos", "kpc"), ("vel", "km s^-1")):
        field = np.array(gas[key].in_units(unit), dtype=float)
        snap[key].units = unit
        snap[key][:] = field - np.average(field, axis=0, weights=mass)
    snap["mass"].units = "Msol"
    snap["mass"][:] = mass
    snap["temp"] = gas["temp"].in_units("K").copy()
    x, v = np.asarray(snap["pos"]), np.asarray(snap["vel"])
    r = np.linalg.norm(x, axis=1)
    edges = np.array([0, *np.percentile(r, [25, 50, 75]), r.max() + 1])
    calc = Pipeline(
        {
            "wind": WindProfile(edges, axis=(1, 2, 3)),
            "total": RadialTransport(edges),
            "angular": DirectionalCGM(edges, np.vstack([np.eye(3), -np.eye(3)]), np.full(6, 4 * np.pi / 6)),
            "gravity": FreeFallProfile(edges),
        }
    )
    store = InMemoryResultStore()
    live = calc.run(snap, store=store)
    replay = CalculatorBase.from_key(calc.signature_key).run(snap, store=store)
    assert replay.from_store and replay.store_ref == live.store_ref
    out = replay.value
    flow = np.asarray(out["wind"]["mass_flux"].in_units("Msol km s^-1 kpc^-1")).sum(axis=1)
    direct = np.array(
        [
            math.fsum(mass[j] * np.dot(x[j], v[j]) / r[j] for j in np.flatnonzero((r >= lo) & (r < hi))) / (hi - lo)
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    np.testing.assert_allclose(flow, direct, rtol=2e-12)
    np.testing.assert_allclose(out["wind"]["mass_flux"].sum(axis=1), out["total"]["mass_flux"][:, 0], rtol=2e-12)
    assert out["angular"]["count"].sum() == len(gas)
    np.testing.assert_allclose(out["angular"]["mass"].sum(), math.fsum(mass), rtol=2e-14)
    reference = [math.fsum(mass[r < mid]) for mid in (edges[:-1] + edges[1:]) / 2]
    np.testing.assert_allclose(out["gravity"]["enclosed_mass"], reference, rtol=2e-13)
