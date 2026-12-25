"""Guard the current implementations of numerical helpers, calculators and records."""

from importlib import import_module
from pathlib import Path

import pytest
from import_graph import runtime_importers

ROOT = Path(__file__).resolve().parents[1]
BINS = "pynbodyext.calculate.bins"
PROPERTIES = "pynbodyext.properties"
PARTICLES = "pynbodyext.extensions.properties"


@pytest.fixture(scope="module")
def graph():
    return runtime_importers(ROOT / "pynbodyext", package_root=ROOT)


def test_measurement_classes_decode_under_their_defining_modules():
    from pynbodyext.calculate.store.measurements import Measurement

    records = {
        f"{PARTICLES}._dehnen_result": "DehnenResult",
        f"{BINS}.kinematics": "KinematicsResult",
        f"{BINS}.profiles": "ProfileData AbundanceGradientResult FitResult PeakBarResult",
        f"{BINS}.observations": "Observation",
        f"{BINS}.volumes": "VolumeData",
        f"{BINS}.voronoi": "VoronoiData",
    }
    for path, names in records.items():
        module = import_module(path)
        for name in names.split():
            cls = getattr(module, name)
            key = f"{path}.{name}"
            assert cls.record_type() == key
            assert type(Measurement.restore(key, {})) is cls


@pytest.mark.parametrize(
    "module, name", [("bars", "bar_structure"), ("dynamics", "epicyclic_frequency"), ("vectors", "spin_angle_deg")]
)
def test_kernel_function_pickles_resolve(module, name):
    import pickle

    from pynbodyext import properties

    function = getattr(import_module(f"pynbodyext.kernels.{module}"), name)
    assert pickle.loads(pickle.dumps(function)) is getattr(properties, name)


def test_measurements_do_not_get_shared_kernels_through_column_density(graph):
    consumers = {mod.rsplit(".", 1)[-1] for mod, targets in graph.items() if f"{PARTICLES}.columns" in targets}
    assert not consumers
    assert "pynbodyext.util._gas_inputs" in graph[f"{PARTICLES}.sightlines"]


def test_tracking_does_not_load_a_catalogue_measurement_for_box_conversion(graph):
    (track,) = [m for m in graph if m.endswith(".histories.track_environment")]
    assert not any(t.endswith(".environment") for t in graph[track])


def test_stellar_axes_do_not_depend_on_gas_calculators(graph):
    for module in ("photometry", "chemistry"):
        dependencies = graph[f"{PARTICLES}.{module}"]
        assert "pynbodyext.extensions.properties._axes" in dependencies
        assert f"{PARTICLES}.star_formation" not in dependencies


def test_particle_fields_and_sph_geometry_are_independent_of_calculators(graph):
    radial = f"{BINS}._measurements._radial"
    consumers = {m for m, targets in graph.items() if m.startswith(PROPERTIES + ".") and radial in targets}
    assert not consumers
    assert {m for m, targets in graph.items() if m.startswith(PARTICLES + ".") and radial in targets} == {
        f"{PARTICLES}.shape",
        f"{PARTICLES}.dynamics",
    }
    assert "pynbodyext.util._particle_fields" in graph[f"{PARTICLES}.spectroscopy"]
    rays = "pynbodyext.util._sph_chords"
    assert rays in graph["pynbodyext.viz.sph_camera"]
    assert rays in graph[f"{PARTICLES}.sightlines"]
    assert f"{PARTICLES}.sightlines" not in graph["pynbodyext.viz.sph_camera"]
    for shared in (rays, "pynbodyext.util._particle_fields"):
        assert not any(dep.startswith((PROPERTIES, BINS, "pynbodyext.viz")) for dep in graph[shared])


def test_particle_field_consumers_import_the_implementation_directly():
    import ast

    shared = {"_physical", "_real_scalar", "_ratio", "_readonly_column", "gas_scalar", "scalar_weights"}
    indirect = []
    for directory in ("calculate/bins", "analysis", "products", "extensions", "kernels"):
        for path in (ROOT / "pynbodyext" / directory).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] in {"gas", "_radial"}:
                    indirect.extend((path.name, n.name) for n in node.names if n.name in shared)
    assert not indirect


def test_projection_geometry_is_independent_of_gas_physics(graph):
    gas = f"{BINS}._measurements._gas_maps"
    geometry = f"{BINS}._projection"
    assert geometry in graph[gas]
    assert gas not in graph[geometry]
    for module in (
        f"{BINS}._measurements._deposition",
        f"{BINS}._measurements._kinematics",
        f"{BINS}._measurements._formation",
        f"{BINS}.volumes",
        "pynbodyext.extensions.properties.ppv",
        f"{PARTICLES}.xray",
    ):
        assert geometry in graph[module] and gas not in graph[module], module


def test_private_bin_owners_are_present(graph):
    assert {
        f"{BINS}.{path}"
        for path in (
            "_sph.geometry",
            "_sph.scatter",
            "_sph.upstream",
            "_sph._pynbody_render",
            "_measurements._gas_maps",
            "_measurements._radial",
            "_projection",
        )
    } <= graph.keys()


def test_pickle_in_a_fresh_process_loads_interactive_records_by_current_path():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            r"""
import pickle, sys
import pynbodyext.viz
assert "pynbodyext.viz.interactive" not in sys.modules
for name in ("Bookmark", "DisplayState", "Recording"):
    cls = pickle.loads(f"cpynbodyext.viz.interactive._recording\n{name}\n.".encode("ascii"))
    from pynbodyext.viz import interactive
    assert cls is getattr(interactive, name)
""",
        ],
        check=True,
    )
