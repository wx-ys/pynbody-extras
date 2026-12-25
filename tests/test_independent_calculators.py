"""Import and replay boundaries for explicit calculators and lazy host facades."""

import json
import subprocess
import sys


def probe(code, payload=""):
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], check=False, input=payload, text=True, capture_output=True, timeout=90
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_importing_names_and_ordinary_graphs_does_not_initialize_science():
    probe("""
import sys
from pynbodyext import properties
assert "ParamSum" in dir(properties) and not hasattr(properties, "UnrelatedMeasurement")
assert not any(m.startswith("pynbodyext.properties.") for m in sys.modules)
from pynbodyext.calculate import CalculatorBase, PropertyBase, Post
assert not any(m.startswith("pynbodyext.calculate.bins.") for m in sys.modules)
from pynbodyext.calculate import Bin1D
p = Bin1D("x")["count"]
assert CalculatorBase.from_key(p.signature_key).signature_key == p.signature_key
assert not any(m.startswith("pynbodyext.extensions.") for m in sys.modules)
""")


def test_product_io_needs_no_graph_or_concrete_provider():
    probe("""
import sys
from pynbodyext.products import _field_blocks, arepo, field_products, grid, particle_chunks, ppv
assert not any(m.startswith(('pynbodyext.extensions.', 'pynbodyext.calculate.')) for m in sys.modules)
""")


def test_catalogue_counts_do_not_import_profile_containers():
    probe("""
import sys
from pynbodyext.properties import mass_function
mass_function([10, 1, 100], [0, 1, 2], volume_mpc3=1)
assert 'pynbodyext.calculate.bins.archive' not in sys.modules
assert 'pynbodyext.calculate.bins.result' not in sys.modules
""")


def test_readers_and_analysis_do_not_import_concrete_calculators():
    probe("""
import sys
from pynbodyext.properties import (
    inspect_arepo, iter_hdf5_particles, read_product, write_fields, write_ppv,
    particle_trajectories, neighbour_density, combine_kinematics, isophote_shape, spin_flips,
)
loaded = [m for m in sys.modules if m.startswith((
    'pynbodyext.extensions.properties.', 'pynbodyext.extensions.postprocessors.',
    'pynbodyext.extensions.posts.',
))]
assert not loaded, loaded
for function in (inspect_arepo, iter_hdf5_particles, read_product, write_fields, write_ppv):
    assert function.__module__.startswith('pynbodyext.products.'), function
for function in (particle_trajectories, neighbour_density, combine_kinematics, isophote_shape, spin_flips):
    assert function.__module__.startswith('pynbodyext.analysis.'), function
""")


def test_curated_names_resolve_only_the_requested_module():
    probe("""
import sys
from pynbodyext.properties import InertiaTensor
assert InertiaTensor.__module__ == "pynbodyext.extensions.properties.inertia"
assert not any(m.startswith("pynbodyext.extensions.postprocessors.") for m in sys.modules)
assert "pynbodyext.extensions.properties.ppv" not in sys.modules
assert "pynbodyext.extensions.properties.shocks" not in sys.modules
from pynbodyext.extensions.properties.inertia import InertiaTensor as implementation
assert implementation is InertiaTensor
""")


def test_known_portable_keys_bootstrap_only_the_requested_calculators():
    from pynbodyext.properties import CenPos, InertiaTensor, ParamSum, PrincipalAxes

    keys = [obj.signature_key for obj in (ParamSum("mass"), CenPos(), PrincipalAxes(source=InertiaTensor()))]
    probe(
        """
import json,sys
from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.nodes.recipes import signature_from_key
keys = json.load(sys.stdin)
for key in keys: signature_from_key(key)
assert not any(m.startswith("pynbodyext.extensions.") for m in sys.modules)
for key in keys: assert CalculatorBase.from_key(key).signature_key == key
assert "pynbodyext.extensions.properties.ppv" not in sys.modules
assert "pynbodyext.extensions.postprocessors.clumps" not in sys.modules
""",
        json.dumps(keys),
    )


def test_unrelated_failures_do_not_block_count_or_structural_operations():
    probe("""
import sys
class Broken:
    def find_spec(self, name, *args):
        if name in {"pynbodyext.extensions.properties.inertia","pynbodyext.extensions.posts.ppv",
                    "pynbodyext.extensions.postprocessors.clumps"}:
            raise ImportError("unrelated provider")
sys.meta_path.insert(0,Broken())
from pynbodyext.calculate import Bin1D,CalculatorBase
x,y,z = map(Bin1D,"xyz")
for obj in (x["count"], x["count"].profile,(x@y)["count"].image,(x@y@z)["count"].volume):
    assert CalculatorBase.from_key(obj.signature_key).signature_key == obj.signature_key
""")


def test_transforms_do_not_activate_centre_calculators_until_requested():
    probe("""
import sys
from pynbodyext.transforms import ShiftPosTo
assert not any(m.startswith("pynbodyext.extensions.properties.") for m in sys.modules)
assert not any(m.startswith("pynbodyext.properties.") for m in sys.modules)
""")


def test_function_exports_survive_both_module_import_orders():
    for module_first in (True, False):
        probe(f"""
import importlib
from pynbodyext import properties as p
for key in ('surface_transport', 'velocity_spectrum'):
    if not {module_first}: assert callable(getattr(p, key))
    module = importlib.import_module('pynbodyext.extensions.postprocessors.' + key)
    assert getattr(p, key) is getattr(module, key)
    assert callable(getattr(p, key))
""")


def test_unloaded_builtin_names_cannot_be_taken_by_an_external_class():
    probe("""
import sys
from pynbodyext.calculate import PropertyBase
from pynbodyext.calculate.interfaces import registered_signature_type
name = "pynbodyext.properties.ParamSum"
assert registered_signature_type(name) is None
try:
    class Foreign(PropertyBase):
        signature_name = name
except TypeError as exc:
    assert name in str(exc) and "already taken" in str(exc)
else:
    raise AssertionError("Unloaded built-in name was claimed")
assert registered_signature_type(name) is None
assert "pynbodyext.extensions.properties.base" not in sys.modules
from pynbodyext.properties import ParamSum
assert registered_signature_type(name) is ParamSum
""")


def test_every_trusted_name_loads_its_exact_declaring_class():
    probe("""
from pynbodyext import _assembly
from pynbodyext._routes import SIGNATURES, RECORDS
from pynbodyext.calculate.interfaces import registered_signature_type
from pynbodyext.calculate.store.measurements import Measurement
for key, (owner, symbol) in SIGNATURES.items():
    _assembly.prepare_type(key)
    cls = registered_signature_type(key)
    assert (cls.__module__, cls.__qualname__) == (owner, symbol), key
for key in RECORDS:
    assert type(Measurement.restore(key, {})).record_type() == key, key
""")


def test_detached_exports_skip_unrelated_calculators():
    probe("""
import sys
blocked = {
    "pynbodyext.extensions.properties.ppv",
    "pynbodyext.extensions.properties.fields",
    "pynbodyext.extensions.properties.clumps",
    "pynbodyext.extensions.postprocessors.conditional",
}
class Broken:
    def find_spec(self, name, *args):
        if name in blocked:
            raise ImportError("unrelated calculator " + name)
sys.meta_path.insert(0, Broken())
from pynbodyext.properties import PPVSpectrum, ppv_spectrum, sample_grid, segment_image, conditional_distribution
from pynbodyext.extensions.posts.ppv import PPVSpectrum as impl
assert PPVSpectrum is impl and not blocked.intersection(sys.modules)
assert all(callable(f) for f in (ppv_spectrum, sample_grid, segment_image, conditional_distribution))
""")


def test_an_incomplete_calculator_import_cannot_be_used_for_replay():
    from pynbodyext.properties import ParamSum

    probe(
        """
import sys
from importlib.machinery import PathFinder
from pynbodyext.calculate import CalculatorBase
key = sys.stdin.read()
module = "pynbodyext.extensions.properties.sums"
class Broken:
    def find_spec(self, name, path, *args):
        if name == module:
            spec = PathFinder.find_spec(name, path)
            execute = spec.loader.exec_module
            def fail(mod):
                execute(mod)
                raise ImportError("after registration")
            spec.loader.exec_module = fail
            return spec
hook = Broken()
sys.meta_path.insert(0, hook)
for _ in range(2):
    try:
        CalculatorBase.from_key(key)
    except ImportError as exc:
        assert "after registration" in str(exc)
    else:
        raise AssertionError("Replayed a partially loaded class")
    assert module not in sys.modules
sys.meta_path.remove(hook)
assert CalculatorBase.from_key(key).signature_key == key
""",
        ParamSum("mass").signature_key,
    )
