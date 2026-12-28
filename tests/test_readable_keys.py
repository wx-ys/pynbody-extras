"""A readable recipe travels without a registry of previously saved results."""

import os
import subprocess
import sys

import numpy as np
import pytest

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline, PropertyBase
from pynbodyext.filters import Sphere
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


def test_key_is_readable_standalone_and_has_one_scientific_identity():
    recipe = ParamSum("mass").filter(Sphere("30 kpc"))
    key = recipe.signature_key
    assert "ParamSum" in key and "mass" in key and "Sphere" in key and "30 kpc" in key
    assert len(key) < len(recipe.signature_text()) / 2
    assert CalculatorBase.from_key(key).to_signature().hash == recipe.to_signature().hash
    assert Sphere(30).signature_key == Sphere(30.0).signature_key != Sphere(31).signature_key
    script = """
from pynbodyext.calculate import CalculatorBase
from pynbodyext.properties import ParamSum
from pynbodyext.filters import Sphere
import sys
print(CalculatorBase.from_key(sys.argv[1]).to_signature().hash)
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    assert (
        subprocess.check_output([sys.executable, "-c", script, key], env=env, text=True).strip()
        == recipe.to_signature().hash
    )


def test_key_keeps_composed_output_order_nested_values_and_array_transform():
    axis = Bin1D("r", edges=[0, 1, 4]).with_active(["mass.sum", "count"])
    calc = Pipeline({"z": axis, "a": ParamSum("mass").filter(Sphere(4))}).transform(
        ShiftPosTo(np.array([1.0, 0.0, 0.0]))
    )
    rebuilt = CalculatorBase.from_key(calc.signature_key)
    assert tuple(rebuilt.outputs) == ("z", "a")
    assert rebuilt.outputs["z"].active == ("mass.sum", "count")
    assert rebuilt.signature_key == calc.signature_key
    assert rebuilt.to_signature().hash == calc.to_signature().hash


def test_key_refuses_unreplayable_or_unregistered_recipes():
    @PropertyBase.dataclass
    class Local(PropertyBase):
        def calculate(self, sim, params=None):
            return 1

    for recipe in (Bin1D("r", edges=np.arange(200)), Bin1D("x", nbins=1).with_active([lambda sim: len(sim)])):
        with pytest.raises(ValueError, match="edges|active"):
            _ = recipe.signature_key
    with pytest.raises(ValueError, match="registered"):
        _ = Local().signature_key


def test_key_rejects_unknown_types_duplicate_fields_and_version_drift_before_construction(monkeypatch):
    key = ParamSum("mass").filter(Sphere(10)).signature_key
    with pytest.raises(ValueError, match="duplicate"):
        CalculatorBase.from_key(key.replace('"mass"', '"mass","parameter":"x"'))
    with pytest.raises(ValueError):
        CalculatorBase.from_key("ParamSum('mass')")
    monkeypatch.setattr(ParamSum, "__init__", lambda *args: pytest.fail("constructed before preflight"))
    with pytest.raises(ValueError, match="registered"):
        CalculatorBase.from_key(key.replace("filters.Sphere", "filters.NotRegistered"))
    monkeypatch.setattr(Sphere, "signature_version", 55)
    with pytest.raises(ValueError, match="version"):
        CalculatorBase.from_key(key)


def test_metadata_can_match_a_key_without_invoking_the_calculator(monkeypatch):
    from pynbodyext.calculate.nodes.recipes import signature_from_key

    calc = ParamSum("mass").filter(Sphere("30 kpc"))
    key, expected = calc.signature_key, calc.to_signature().hash
    monkeypatch.setattr(ParamSum, "__init__", lambda *args: pytest.fail("metadata ran a constructor"))
    assert signature_from_key(key).hash == expected
