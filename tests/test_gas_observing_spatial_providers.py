"""Each gas, observing and spatial calculator is defined in its own framework."""

from importlib import import_module
from typing import get_type_hints

import pytest

from pynbodyext import properties
from pynbodyext.calculate.interfaces import registered_signature_type
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.nodes.properties import PropertyBase

IMPLEMENTATIONS = {
    "cgm": "CGMProfile",
    "directional": "DirectionalCGM",
    "equilibrium": "HaloEquilibrium",
    "flows": "MassLoading PlanarTransport RadialMassFlux RadialTransport",
    "freefall": "FreeFallProfile",
    "magnetism": "CosmicRayPressure DiscMagneticField MagneticDiagnostics",
    "shocks": "DirectionalShocks ShockDiagnostics",
    "species": "GasSpecies GasSpeciesField",
    "star_formation": "StarFormationHistory StarFormationLaw StarFormationRate",
    "turbulence": "FieldGradients LocalGasDynamics Turbulence VelocityStructureFunction",
    "winds": "WindProfile",
    "absorption": "SightlineAbsorption",
    "apertures": "GasAperture",
    "columns": "ColumnDensity CoveringFraction",
    "lensing": "LensingMap LensingProfile",
    "observables": "GasProjection",
    "observation": "XRayObservation",
    "sightlines": "Sightline",
    "spectroscopy": "SpectroscopicTemperature",
    "xray": "XRayBands",
    "clump_catalogue": "ClumpCatalogue GridClumpCatalogue",
    "clumps": "ImageClumps ParticleClumps",
    "grid_rays": "GridRay OffAxisProjection",
    "leaf_grid": "LeafGrid",
    "streamlines": "SPHStreamline Streamline",
    "surfaces": "GridClumps IsoSurface SurfaceMassFlux SurfaceVolumeFlux",
}


@pytest.mark.parametrize("module, names", IMPLEMENTATIONS.items())
def test_calculators_are_registered_by_the_declaring_provider(module, names):
    for name in names.split():
        cls = getattr(properties, name)
        assert issubclass(cls, PropertyBase)
        family = "postprocessors" if issubclass(cls, PostprocessorBase) else "properties"
        assert cls.__module__ == f"pynbodyext.extensions.{family}.{module}"
        assert getattr(import_module(cls.__module__), name) is cls
        assert registered_signature_type(f"pynbodyext.properties.{name}") is cls


def test_gas_field_shortcut_preserves_its_concrete_return_type():
    from pynbodyext.properties import GasSpecies, GasSpeciesField

    assert get_type_hints(GasSpecies.field)["return"] is GasSpeciesField
    assert isinstance(GasSpecies("H").field("nH"), GasSpeciesField)
