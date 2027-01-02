"""Public annotations must work with a standard interpreter and no injected namespace."""

import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, get_type_hints

import pytest


def test_image_hint_loads_its_owner_only_when_requested():
    probe = """
import sys
from typing import get_type_hints
from pynbodyext.properties import gas_projection_image

assert "pynbodyext.imaging.image" not in sys.modules
result = get_type_hints(gas_projection_image)["return"]
from pynbodyext.imaging.image import ImageData
assert result is ImageData
assert "matplotlib.pyplot" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", probe], check=True, timeout=90)


@pytest.mark.parametrize("name", ["orbit_starts", "start_space"])
def test_start_tags_have_a_runtime_mapping_type(name):
    from pynbodyext import properties as p

    hints = get_type_hints(getattr(p, name))
    assert hints["tags"] == Mapping[str, Any] | None
    assert hints["return"] is p.OrbitStarts


def test_library_references_resolve_to_the_exported_classes():
    from pynbodyext import properties as p

    hints = get_type_hints(p.build_library)
    assert hints["starts"] == p.OrbitStarts | None
    assert hints["path"] == str | Path | None
    assert hints["return"] is p.OrbitLibrary


def test_inherited_source_preserves_the_calculator_parameter():
    from pynbodyext.calculate import CalculatorBase, Param
    from pynbodyext.properties import OrbitOccupations

    assert get_type_hints(OrbitOccupations)["source"] == Param[CalculatorBase[Any, Any]]
