"""Property calculators backed by the new calculator framework."""

from .abundance import AbundanceProfile
from .assembly import AssemblyHistory, FirstCrossing, InfallHistory, assembly_history, first_infall
from .base import ParamContain, ParamSum, PropertyBase, RadiusAtSurfaceDensity, SurfaceDensity, VolumeDensity
from .binding import SelfBinding
from .cgm import CGMProfile
from .columns import ColumnDensity, CoveringFraction, covering_fraction
from .events import EvolutionEvent, merger_changes, threshold_crossings
from .evolution import SpinChange, spin_flips
from .flows import MassLoading, PlanarTransport, RadialMassFlux, RadialTransport
from .generic import AngMomVec, CenPos, CenVel, KappaRot, KappaRotMean, SpinParam, VirialRadius
from .inertia import InertiaTensor, PrincipalAxes
from .kinematics import ProjectedKinematics, combine_kinematics
from .matching import ControlMatch, StratifiedSample, match_controls, stratified_sample
from .neighbours import NeighbourEnvironment, neighbour_environment
from .observables import GasProjection, gas_projection_image
from .population import (
    ConditionalPercentiles,
    MassFunction,
    ProfileStack,
    StarFormingSequence,
    conditional_percentiles,
    mass_function,
    stack_profiles,
    star_forming_sequence,
)
from .shape import EllipsoidProfile, KappaCo
from .spectroscopy import SpectroscopicTemperature
from .spin import SpinProfile, spin_angle_deg
from .star_formation import StarFormationHistory, StarFormationLaw, StarFormationRate
from .trajectories import ParticleSample, ParticleTrajectories, RecyclingEvent, particle_trajectories
from .windows import EventStack, EventWindow, event_windows, quenching_events, stack_events

__all__ = [
    "AssemblyHistory",
    "FirstCrossing",
    "InfallHistory",
    "assembly_history",
    "first_infall",
    "AbundanceProfile",
    "NeighbourEnvironment",
    "neighbour_environment",
    "ControlMatch",
    "StratifiedSample",
    "match_controls",
    "stratified_sample",
    "ConditionalPercentiles",
    "MassFunction",
    "ProfileStack",
    "StarFormingSequence",
    "conditional_percentiles",
    "mass_function",
    "stack_profiles",
    "star_forming_sequence",
    "EllipsoidProfile",
    "KappaCo",
    "PropertyBase",
    "ParamSum",
    "ParamContain",
    "KappaRot",
    "KappaRotMean",
    "VolumeDensity",
    "RadialMassFlux",
    "RadialTransport",
    "PlanarTransport",
    "MassLoading",
    "StarFormationHistory",
    "StarFormationLaw",
    "StarFormationRate",
    "ProjectedKinematics",
    "combine_kinematics",
    "ColumnDensity",
    "CoveringFraction",
    "covering_fraction",
    "SpectroscopicTemperature",
    "EventStack",
    "EventWindow",
    "event_windows",
    "quenching_events",
    "stack_events",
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
