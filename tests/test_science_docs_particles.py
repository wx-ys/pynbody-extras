"""Run particle-dynamics and gas examples on unit-bearing synthetic samples."""

import doctest
import inspect
import re

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext import properties

NAMES = """
ParamSum ParamContain VolumeDensity SurfaceDensity RadiusAtSurfaceDensity
CenPos CenVel AngMomVec SpinParam VirialRadius KappaRot KappaRotMean
InertiaTensor PrincipalAxes EllipsoidProfile KappaCo SpinProfile
RotationCurve ToomreQ VelocityAnisotropy SelfBinding IterativeUnbinding
GasSpecies GasSpeciesField CGMProfile DirectionalCGM RadialMassFlux RadialTransport
PlanarTransport MassLoading WindProfile StarFormationHistory StarFormationRate
StarFormationLaw AbundanceProfile ChemicalEvolution BlackHoleAccretion black_hole_accretion
HaloEquilibrium FreeFallProfile JeansAnalysis jeans_scales MagneticDiagnostics
DiscMagneticField CosmicRayPressure Turbulence FieldGradients LocalGasDynamics
VelocityStructureFunction ShockDiagnostics DirectionalShocks shock_jumps
""".split()


def samples():
    sim = pynbody.new(star=4, gas=6)
    sim.properties["time"] = SimArray(1.0, "Gyr")
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["mass"][:] = 1e7
    stars, gas = sim.star, sim.gas
    stars["pos"][:] = [[1, 0, 0], [-1, 0, 0], [0, 3, 0], [0, -3, 0]]
    stars["vel"][:, :2] = 10 * np.asarray(stars["pos"])[:, [1, 0]] * [-1, 1]
    stars["massform"] = SimArray(np.full(4, 1e7), "Msol")
    stars["tform"] = SimArray([0.1, 0.4, 0.6, 0.95], "Gyr")
    gas["pos"][:] = np.vstack((np.eye(3), -np.eye(3)))
    gas["vel"][:] = 2 * np.asarray(gas["pos"])
    for name, value, unit in [
        ("temp", 1e4, "K"),
        ("rho", 1e7, "Msol kpc^-3"),
        ("cs", 1, "km s^-1"),
        ("u", 2, "km^2 s^-2"),
        ("p", 1e-12, "erg cm^-3"),
        ("ne", 0.1, "cm^-3"),
        ("nH", 0.2, "cm^-3"),
        ("H", 0.7, "1"),
        ("O", 0.01, "1"),
        ("Fe", 0.001, "1"),
    ]:
        gas[name] = SimArray(np.full(6, value), unit)
    gas["B"] = np.tile([0.0, 0.0, 1.0], (6, 1))
    gas["shock"] = np.array([1, 0, 0, 1, 0, 0])
    return {"sim": sim, "stars": stars, "gas": gas}


@pytest.mark.parametrize("name", NAMES)
def test_particle_science_examples(name):
    obj = getattr(properties, name)
    doc = inspect.cleandoc(obj.__doc__ or "")
    intro, *parts = re.split(r"^([\w ]+)\n-+\n", doc, flags=re.MULTILINE)
    sections = dict(zip(parts[::2], parts[1::2], strict=True))
    assert intro.splitlines()[0].endswith(".")
    assert {"Returns", "See Also", "Notes", "Examples"} <= sections.keys()
    params = re.findall(r"^(\w+(?:, \w+)*) : .+\n    \S", sections.get("Parameters", ""), re.MULTILINE)
    assert {key for group in params for key in group.split(", ")} == set(inspect.signature(obj).parameters)
    if inspect.isclass(obj):
        assert ".run(sim).value" in sections["Returns"]
    if name in {"SelfBinding", "IterativeUnbinding"}:
        require_native()
    test = doctest.DocTestParser().get_doctest(doc, samples(), name, inspect.getfile(obj), 0)
    assert test.examples and "import " in sections["Examples"]
    # The array-level jeans_scales example uses NumPy's numerical assertion helper.
    assert any(ex.source.startswith(("assert ", "np.testing.assert_allclose(")) for ex in test.examples)
    result = doctest.DocTestRunner().run(test)
    assert result.failed == 0
    assert result.attempted == len(test.examples)
