"""Guard scientific ownership and the persistent module names used before ADR-061."""

from importlib import import_module
from pathlib import Path

import pytest
from import_graph import runtime_importers

ROOT = Path(__file__).resolve().parents[1]
BINS = "pynbodyext.calculate.bins"
PROPERTIES = "pynbodyext.properties"


@pytest.fixture(scope="module")
def graph():
    return runtime_importers(ROOT / "pynbodyext", package_root=ROOT)


def test_persistent_measurement_classes_still_decode_under_their_historical_names():
    from pynbodyext.calculate.store.measurements import Measurement

    records = {
        f"{PROPERTIES}.bar_pattern_speed": "DehnenResult",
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
    "module, name", [("_bars", "bar_structure"), ("_dynamics", "epicyclic_frequency"), ("_spin", "spin_angle_deg")]
)
def test_historical_function_pickles_resolve(module, name):
    import pickle

    from pynbodyext import properties

    # Protocol 0 GLOBAL represents a reference written by the previous package.
    reference = f"c{BINS}.{module}\n{name}\n.".encode("ascii")
    assert pickle.loads(reference) is getattr(properties, name)


def test_column_density_is_not_a_source_of_unit_conversion(graph):
    consumers = {
        mod.rsplit(".", 1)[-1]
        for mod, targets in graph.items()
        if mod != PROPERTIES and f"{PROPERTIES}.columns" in targets
    }
    assert consumers == {"sightlines"}


def test_tracking_does_not_load_a_catalogue_measurement_for_box_conversion(graph):
    (track,) = [m for m in graph if m.endswith(".track_environment")]
    assert not any(t.endswith(".environment") for t in graph[track])


def test_gas_maps_are_only_required_for_gas_physics(graph):
    (kernels,) = [m for m in graph if m.endswith("._gas_maps")]
    consumers = {mod.rsplit(".", 1)[-1] for mod, targets in graph.items() if kernels in targets}
    assert consumers == {"gas_maps", "halo", "spectroscopy", "_gas", "columns", "observables"}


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
