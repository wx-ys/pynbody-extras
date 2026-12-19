"""Property calculators backed by the new calculator framework."""

from .base import ParamContain, ParamSum, PropertyBase, RadiusAtSurfaceDensity, SurfaceDensity, VolumeDensity
from .binding import SelfBinding
from .evolution import SpinChange, spin_flips
from .flows import RadialMassFlux, RadialTransport
from .generic import AngMomVec, CenPos, CenVel, KappaRot, KappaRotMean, SpinParam, VirialRadius
from .inertia import InertiaTensor, PrincipalAxes
from .spin import SpinProfile, spin_angle_deg

__all__ = [
    "PropertyBase",
    "ParamSum",
    "ParamContain",
    "KappaRot",
    "KappaRotMean",
    "VolumeDensity",
    "RadialMassFlux",
    "RadialTransport",
    "SurfaceDensity",
    "RadiusAtSurfaceDensity",
    "CenPos",
    "CenVel",
    "AngMomVec",
    "SpinProfile",
    "spin_angle_deg",
    "SpinChange",
    "spin_flips",
    "SelfBinding",
    "InertiaTensor",
    "PrincipalAxes",
    "VirialRadius",
    "SpinParam",
]
