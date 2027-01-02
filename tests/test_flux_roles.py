"""Physical output dimensions must survive dependency failures and study publication."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_database import write_snapshot

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.nodes.expr import ConstantProperty
from pynbodyext.properties import ParamSum, triangular_surface
from pynbodyext import properties as p


def inputs(**extra):
    mesh = triangular_surface(SimArray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "kpc"), [[0, 1, 2]])
    v = SimArray([0.0, 0.0, 2.0], "kpc Gyr^-1")
    return Pipeline({"surface": ConstantProperty(mesh), "velocity": ConstantProperty(v), **extra})


def test_declared_flux_roles_fail_before_evaluation():
    for wrong in (
        inputs(),
        inputs(densitty=ConstantProperty(3)),
        inputs(density=ConstantProperty(3), extra=ConstantProperty(0)),
    ):
        with pytest.raises(ValueError, match="density|extra"):
            p.SurfaceMassFlux(source=wrong)
    with pytest.raises(ValueError, match="density"):
        p.SurfaceVolumeFlux(source=inputs(density=ConstantProperty(None)))
    with pytest.raises(ValueError, match="surface|velocity"):
        p.SurfaceVolumeFlux(source=Pipeline({"speed": ParamSum("missing")}))
    with pytest.raises(TypeError, match="Pipeline"):
        p.SurfaceMassFlux(source=ConstantProperty({}))


@pytest.mark.parametrize("dependency", [ConstantProperty(None), ParamSum("no_density")])
def test_invalid_density_does_not_change_the_measurement(dependency):
    sim = pynbody.new(dm=1)
    mass = p.SurfaceMassFlux(source=inputs(density=dependency))
    volume = p.SurfaceVolumeFlux(source=inputs())
    plan = Pipeline({"mass": mass, "volume": volume})
    result = plan.run(sim, errors="collect_partial")
    assert not result.ok and result.value["mass"] is None
    np.testing.assert_allclose(result.value["volume"]["net"].in_units("kpc^3 Gyr^-1"), 2)
    assert result.store_ref is None
    with pytest.raises(RuntimeError, match="density"):
        mass(sim, errors="collect_partial")


def test_direct_flux_requires_actual_inputs():
    source = inputs()(pynbody.new(dm=1))
    with pytest.raises((ValueError, TypeError), match="density"):
        p.surface_mass_flux(**source, density=None)
    with pytest.raises(TypeError, match="density"):
        p.surface_mass_flux(**source)
    with pytest.raises(TypeError, match="density"):
        p.surface_volume_flux(**source, density=None)


def test_flux_replay_and_fixed_versions(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    mass = p.SurfaceMassFlux(source=inputs(density=ConstantProperty(SimArray([3.0], "Msol kpc^-3"))))
    zero = p.SurfaceMassFlux(source=inputs(density=ConstantProperty(SimArray([0.0], "Msol kpc^-3"))))
    volume = p.SurfaceVolumeFlux(source=inputs())
    checks = {"mass": ("Msol Gyr^-1", 6), "zero": ("Msol Gyr^-1", 0), "volume": ("kpc^3 Gyr^-1", 2)}
    path = tmp_path / "db.sqlite"
    export = tmp_path / "flows.json"
    with Database(path) as db:
        obj = db.register(sim, simulation="box", snapshot="0")
        study = db.study(objects=[obj], calculations={"mass": mass, "volume": volume, "zero": zero})
        study.save(name="flows")
        first = study.run(mode="auto")
        first.save(export)
        invalid = p.SurfaceMassFlux(source=inputs(density=ConstantProperty(None)))
        bad = db.study(objects=[obj], calculations={"mass": invalid})
        failed = bad.run(mode="auto", errors="collect").cell(obj, "mass")
        assert failed.ref is None and failed.status != "succeeded"
        assert bad.collect(missing="keep").cell(obj, "mass").ref is None
    with Database(path) as db:
        restored = db.studies["flows"]
        second = restored.run(mode="auto")
        row = restored.objects[0]
        current = restored.collect()
    offline = StudyTable.load(export)
    for name, (unit, expected) in checks.items():
        assert second.cell(row, name).from_store
        for table in (first, second, current, offline):
            cell = table.cell(row, name)
            assert cell.status == "succeeded" and cell.ref == first.cell(row, name).ref
            np.testing.assert_allclose(cell.value["net"].in_units(unit), expected, atol=0.0)
    assert CalculatorBase.from_key(mass.signature_key).signature_key == mass.signature_key
