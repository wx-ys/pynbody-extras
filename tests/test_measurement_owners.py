"""Keep relocated particle calculations and single-source reductions independently importable."""

import pickle
import subprocess
import sys
from importlib import import_module

import pytest

PARTICLES = {
    "accretion": "BlackHoleAccretion",
    "bar_pattern_speed": "DehnenBar",
    "base": "ParamContain ParamSum VolumeDensity SurfaceDensity RadiusAtSurfaceDensity",
    "bin_statistics": "ParticleExtrema",
    "binding": "SelfBinding IterativeUnbinding",
    "chemistry": "ChemicalEvolution",
    "environment": "NeighbourDensity CenterOffset SatelliteEnvironment",
    "fields": "ParticleDeposit SPHSample",
    "generic": "CenPos CenVel AngMomVec KappaRot KappaRotMean VirialRadius SpinParam",
    "particle_chunks": "ChunkedProfile",
    "photometry": "StellarPhotometry",
    "shape": "KappaCo EllipsoidProfile",
    "trajectories": "ParticleSample",
    "voronoi": "VoronoiMeasurement",
}
REDUCTIONS = {
    "fields": "GridSample",
    "products": "PowerSpectrum",
    "surface_transport": "SurfaceStatistics SurfaceIntegral SurfaceTransport",
    "velocity_spectrum": "DensityVelocitySpectrum",
}


@pytest.mark.parametrize(
    "group,module,names",
    [
        (group, module, names)
        for group, rows in (("properties", PARTICLES), ("postprocessors", REDUCTIONS))
        for module, names in rows.items()
    ],
)
def test_particle_and_reduction_imports_retain_historical_identities(group, module, names):
    from pynbodyext import properties
    from pynbodyext.calculate.interfaces import registered_signature_type

    provider = import_module(f"pynbodyext.extensions.{group}.{module}")
    for name in names.split():
        implementation = getattr(provider, name)
        legacy = "unbinding" if name == "IterativeUnbinding" else module
        assert implementation.__module__ == provider.__name__
        assert getattr(properties, name) is implementation
        assert registered_signature_type(f"pynbodyext.properties.{name}") is implementation
        assert pickle.loads(f"cpynbodyext.properties.{legacy}\n{name}\n.".encode()) is implementation


def test_direct_particle_import_and_unregistered_pattern_speed():
    code = """
import sys
from pynbodyext.extensions.properties.generic import CenVel, PatternSpeed
from pynbodyext.extensions.properties.bar_pattern_speed import DehnenResult
from pynbodyext.calculate.interfaces import registered_signature_type
from pynbodyext.calculate.store.measurements import Measurement
assert 'pynbodyext.properties' not in sys.modules
assert not any(name.startswith('pynbodyext.extensions.postprocessors.') for name in sys.modules)
assert registered_signature_type('pynbodyext.properties.CenVel') is CenVel
assert PatternSpeed.__module__ == 'pynbodyext.properties.generic'
assert registered_signature_type('pynbodyext.properties.generic.PatternSpeed') is None
key = 'pynbodyext.properties.bar_pattern_speed.DehnenResult'
assert DehnenResult.record_type() == key
assert type(Measurement.restore(key, {})) is DehnenResult
from pynbodyext.properties.generic import PatternSpeed as previous
assert previous is PatternSpeed
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)
