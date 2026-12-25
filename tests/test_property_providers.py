"""Particle measurements and single-source adapters keep their distinct hosts."""

from __future__ import annotations

import subprocess
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from import_graph import runtime_importers


@pytest.mark.parametrize(
    "group, module, names",
    [
        ("properties", "ppv", "PPVCube"),
        ("posts", "ppv", "PPVSpectrum PositionVelocity"),
        ("properties", "inertia", "InertiaTensor"),
        ("properties", "dynamics", "RotationCurve ToomreQ VelocityAnisotropy FourierModes"),
        ("properties", "spin", "SpinProfile"),
        ("properties", "kinematics", "ProjectedKinematics"),
        ("properties", "abundance", "AbundanceProfile"),
        ("properties", "jeans", "JeansAnalysis"),
        ("postprocessors", "bars", "BarStructure"),
        ("postprocessors", "inertia", "PrincipalAxes"),
        ("postprocessors", "conditional", "ConditionalDistribution"),
        ("postprocessors", "clumps", "ImageClumps"),
    ],
)
def test_curated_calculators_are_the_declared_implementations(group, module, names):
    from pynbodyext import properties
    from pynbodyext.calculate.interfaces import registered_signature_type

    provider = import_module(f"pynbodyext.extensions.{group}.{module}")
    for name in names.split():
        cls = getattr(provider, name)
        assert getattr(properties, name) is cls
        if group != "posts":
            assert registered_signature_type(f"pynbodyext.properties.{name}") is cls


def test_detached_ppv_operations_do_not_import_particle_calculators():
    code = """
import sys
import numpy as np
from pynbody.array import SimArray
from pynbodyext.calculate import Post
assert 'pynbodyext.properties' not in sys.modules
cube = {'cube': SimArray(np.arange(12).reshape(2,3,2), 'Msol'), 'x_axis':'x', 'y_axis':'y'}
ops = Post.available()
np.testing.assert_array_equal(ops['ppv_spectrum']().apply(cube), [30,36])
np.testing.assert_array_equal(ops['position_velocity']('y').apply(cube), [[6,8],[10,12],[14,16]])
assert 'pynbodyext.properties' not in sys.modules
assert 'pynbodyext.extensions.properties.ppv' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_segmentation_of_stored_arrays_does_not_activate_image_posts():
    code = """
import sys
from pynbodyext.properties import segment_image
assert segment_image([[0., 1.], [1., 0.]], 0.5)['count'].tolist() == [2]
assert not any(m.startswith('pynbodyext.extensions.image_posts.') for m in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_known_property_imports_are_independent_of_new_files(tmp_path):
    (tmp_path / "broken.py").write_text("raise RuntimeError('broken sample')", encoding="utf-8")
    code = """
import sys
import pynbodyext.extensions.properties as particles
import pynbodyext.extensions.postprocessors as reductions
particles.__path__.append(sys.argv[1])
reductions.__path__.append(sys.argv[1])
from pynbodyext.properties import InertiaTensor, PrincipalAxes
from pynbodyext.extensions.properties.inertia import InertiaTensor as original
assert InertiaTensor is original
assert PrincipalAxes(source=InertiaTensor()).source.__class__ is original
assert not any(name.endswith('.broken') for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)


def test_new_particle_and_postprocessor_files_need_no_edits_to_the_facade(tmp_path):
    # Extend package paths only in this process. No changes to the installed distribution.
    (tmp_path / "properties").mkdir()
    (tmp_path / "postprocessors").mkdir()
    (tmp_path / "properties" / "sample_count.py").write_text(
        """from pynbodyext.calculate import PropertyBase
@PropertyBase.dataclass
class FixtureSampleCount(PropertyBase[int]):
    signature_name = "pynbodyext.properties.FixtureSampleCount"
    def calculate(self, sim, params=None):
        return len(sim)
""",
        encoding="utf-8",
    )
    (tmp_path / "postprocessors" / "double.py").write_text(
        """from pynbodyext.calculate import PostprocessorBase
@PostprocessorBase.dataclass
class FixtureDouble(PostprocessorBase[int]):
    signature_name = "pynbodyext.properties.FixtureDouble"
    def process(self, value):
        return value * 2
""",
        encoding="utf-8",
    )
    code = """
import sys
from pathlib import Path
import pynbody
import pynbodyext.extensions.properties as particles
import pynbodyext.extensions.postprocessors as reductions
particles.__path__.append(str(Path(sys.argv[1]) / "properties"))
reductions.__path__.append(str(Path(sys.argv[1]) / "postprocessors"))
from pynbodyext import properties
from pynbodyext.calculate import CalculatorBase
assert not hasattr(properties, '_missing')
assert 'pynbodyext.extensions.properties.sample_count' not in sys.modules
assert 'pynbodyext.extensions.postprocessors.double' not in sys.modules
assert not hasattr(properties,'FixtureSampleCount')
assert not {'FixtureDouble','FixtureSampleCount'}.intersection(dir(properties))
assert 'pynbodyext.extensions.properties.sample_count' not in sys.modules
from pynbodyext.extensions.properties.sample_count import FixtureSampleCount
source = FixtureSampleCount()
assert 'pynbodyext.extensions.postprocessors.double' not in sys.modules
from pynbodyext.extensions.postprocessors.double import FixtureDouble
plan = FixtureDouble(source=source)
assert not hasattr(properties, 'FixtureDouble')
assert CalculatorBase.from_key(plan.signature_key)(pynbody.new(gas=4)) == 8
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)


def test_property_implementations_do_not_import_sibling_providers():
    root = Path(__file__).resolve().parents[1]
    graph = runtime_importers(root / "pynbodyext", package_root=root)
    for kind in ("properties", "postprocessors", "posts"):
        prefix = f"pynbodyext.extensions.{kind}."
        modules = [name for name in graph if name.startswith(prefix)]
        assert modules
        for name in modules:
            assert not any(
                dep.startswith(("pynbodyext.properties", "pynbodyext.extensions."))
                for dep in graph[name]
                if not dep.startswith(("pynbodyext.extensions._shared.", prefix + "_"))
            )
            assert "pynbodyext.calculate" not in graph[name]
    chunks = graph["pynbodyext.extensions.properties.particle_chunks"]
    assert "pynbodyext.extensions.properties.star_formation" not in chunks
    assert "pynbodyext.products.grid" not in chunks
    assert "pynbodyext.extensions.properties.fields" not in chunks
    assert "pynbodyext.calculate.bins._membership" in chunks
    assert "pynbodyext.calculate.bins._membership" in graph["pynbodyext.calculate.bins.executor"]


def test_shared_assignment_returns_flat_rows_without_csr_or_sort(monkeypatch):
    from pynbodyext.calculate import BinAxis
    from pynbodyext.calculate.bins._membership import assign_labels

    x = BinAxis("x", "x", np.array([0, 1]), np.array([1, 2]))
    y = BinAxis("y", "y", np.array([0, 1]), np.array([1, 2]), include_rightmost=False)

    def no_sort(*args, **kwargs):
        raise AssertionError("Streaming does not need a full membership table")

    monkeypatch.setattr(np, "argsort", no_sort)
    values = np.array([2, 0, 1, 0, -1]), np.array([1, 2, 0, 0, 1])
    labels, valid = assign_labels((x, y), values, 5)
    np.testing.assert_array_equal(labels, [3, -1, 2, 0, -1])
    np.testing.assert_array_equal(valid, [True, False, True, True, False])
