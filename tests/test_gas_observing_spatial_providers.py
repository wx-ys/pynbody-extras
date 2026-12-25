"""Particle and upstream-value calculators share their historical types with the provider modules."""

from importlib import import_module
from typing import get_type_hints

import pytest

from pynbodyext.calculate.interfaces import registered_signature_type
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.nodes.properties import PropertyBase

DOMAINS = {
    "gas": "cgm directional equilibrium flows freefall magnetism shocks species star_formation turbulence winds",
    "observing": "absorption apertures columns lensing observables observation sightlines spectroscopy xray",
    "spatial": "clump_catalogue clumps grid_rays leaf_grid streamlines surfaces",
}


@pytest.mark.parametrize("path", [f"{domain}.{leaf}" for domain, files in DOMAINS.items() for leaf in files.split()])
def test_migrated_calculators_keep_the_original_registration(path):
    legacy = import_module(f"pynbodyext.properties.{path}")
    calculators = [getattr(legacy, name) for name in legacy.__all__]
    calculators = [cls for cls in calculators if isinstance(cls, type) and issubclass(cls, PropertyBase)]
    assert calculators
    for cls in calculators:
        family = "postprocessors" if issubclass(cls, PostprocessorBase) else "properties"
        assert cls.__module__.startswith(f"pynbodyext.extensions.{family}.")
        assert getattr(import_module(cls.__module__), cls.__name__) is cls
        assert registered_signature_type(f"pynbodyext.properties.{cls.__name__}") is cls


def test_gas_field_shortcut_preserves_its_concrete_return_type():
    from pynbodyext.properties import GasSpecies, GasSpeciesField

    assert get_type_hints(GasSpecies.field)["return"] is GasSpeciesField
    assert isinstance(GasSpecies("H").field("nH"), GasSpeciesField)
