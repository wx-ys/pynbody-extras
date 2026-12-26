"""Execute the examples for detached measurements, requests and smoothing inputs."""

import doctest
import inspect
import re

import pytest
from science_doc_helpers import science_sections

from pynbodyext import calculate


@pytest.mark.parametrize(
    "name", ["Observation", "View", "PreparedSPH", "prepare_sph", "VolumeData", "VoronoiData", "KinematicsPost"]
)
def test_public_data_examples(name):
    obj = getattr(calculate, name)
    doc, sections = science_sections(obj)
    if name in {"Observation", "PreparedSPH", "VolumeData", "VoronoiData"}:
        names = [key for key in obj.__annotations__ if not key.startswith("_")]
        block = sections["Attributes"]
    else:
        names = list(inspect.signature(obj).parameters)
        block = sections["Parameters"]
        assert sections["Returns"].strip()
    assert re.findall(r"^(\w+) : .+\n    \S", block, re.MULTILINE) == names
    assert ">>> assert " in sections["Examples"]
    example = doctest.DocTestParser().get_doctest(doc, {}, name, inspect.getfile(obj), 0)
    result = doctest.DocTestRunner().run(example)
    assert result.failed == 0 and result.attempted == len(example.examples)
