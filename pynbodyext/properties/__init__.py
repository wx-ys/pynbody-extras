"""Property calculators backed by the new calculator framework."""

from .base import ParamContain, ParamSum, PropertyBase, RadiusAtSurfaceDensity, SurfaceDensity, VolumeDensity
from .binding import SelfBinding
from .cgm import CGMProfile
from .events import EvolutionEvent, merger_changes, threshold_crossings
from .evolution import SpinChange, spin_flips
from .flows import RadialMassFlux, RadialTransport
from .generic import AngMomVec, CenPos, CenVel, KappaRot, KappaRotMean, SpinParam, VirialRadius
from .inertia import InertiaTensor, PrincipalAxes
from .observables import GasProjection, gas_projection_image
from .spin import SpinProfile, spin_angle_deg
from .trajectories import ParticleSample, ParticleTrajectories, RecyclingEvent, particle_trajectories

__all__ = [
    "PropertyBase",
    "ParamSum",
    "ParamContain",
    "KappaRot",
    "KappaRotMean",
    "VolumeDensity",
    "RadialMassFlux",
    "RadialTransport",
    "CGMProfile",
    "GasProjection",
    "gas_projection_image",
    "ParticleSample",
    "ParticleTrajectories",
    "RecyclingEvent",
    "particle_trajectories",
    "EvolutionEvent",
    "merger_changes",
    "threshold_crossings",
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
