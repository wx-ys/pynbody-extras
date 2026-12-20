"""Property calculators backed by the new calculator framework."""

from .absorption import SightlineAbsorption, absorption_line, column_density_distribution, sightline_absorption
from .abundance import AbundanceProfile
from .accretion import BlackHoleAccretion, black_hole_accretion
from .alignment import AlignedResults, ResultStack, align_results, stack_results
from .apertures import GasAperture, gas_aperture
from .assembly import AssemblyHistory, FirstCrossing, InfallHistory, assembly_history, first_infall
from .bar_pattern_speed import DehnenBar, DehnenResult
from .bars import BarStructure, FourierModes, bar_structure
from .base import ParamContain, ParamSum, PropertyBase, RadiusAtSurfaceDensity, SurfaceDensity, VolumeDensity
from .bin_statistics import ConditionalDistribution, ParticleExtrema, conditional_distribution, sample_at_extrema
from .binding import SelfBinding
from .cgm import CGMProfile
from .chemistry import ChemicalEvolution
from .clump_catalogue import ClumpCatalogue, GridClumpCatalogue, grid_clump_catalogue
from .clumps import ImageClumps, ParticleClumps, segment_image
from .clustering import NeighbourRedFraction, PeriodicCorrelation, neighbour_red_fraction, periodic_correlation
from .columns import ColumnDensity, CoveringFraction, covering_fraction
from .crossmatch import CatalogueMatches, CataloguePair, crossmatch_catalogues, external_matches
from .directional import DirectionalCGM
from .dynamics import RotationCurve, ToomreQ, VelocityAnisotropy, epicyclic_frequency
from .environment import (
    CenterOffset,
    NeighbourDensity,
    SatelliteEnvironment,
    neighbour_density,
    orbit_environment,
    stripping_pressure,
)
from .equilibrium import HaloEquilibrium
from .events import EvolutionEvent, merger_changes, threshold_crossings
from .evolution import SpinChange, spin_flips
from .field_products import read_fields, sky_coordinates, write_fields
from .fields import GridSample, ParticleDeposit, SPHSample, sample_grid
from .flows import MassLoading, PlanarTransport, RadialMassFlux, RadialTransport
from .freefall import FreeFallProfile
from .generic import AngMomVec, CenPos, CenVel, KappaRot, KappaRotMean, SpinParam, VirialRadius
from .grid_rays import GridRay, OffAxisProjection, grid_ray, off_axis_projection, ray_transfer
from .inertia import InertiaTensor, PrincipalAxes
from .jeans import JeansAnalysis, jeans_scales
from .kinematics import ProjectedKinematics, combine_kinematics
from .leaf_grid import LeafGrid, leaf_deposit, leaf_gradient, leaf_ray, leaf_sample
from .lensing import LensingMap, LensingProfile, lensing_geometry, lensing_map, lensing_profile
from .lightcone import lightcone_projection, lightcone_shells
from .line_profiles import voigt_spectrum
from .magnetism import CosmicRayPressure, DiscMagneticField, MagneticDiagnostics
from .matching import ControlMatch, StratifiedSample, match_controls, stratified_sample
from .membership import (
    ParticleMembership,
    TracerParent,
    ZoomContamination,
    map_tracer_parents,
    particle_membership,
    zoom_contamination,
)
from .neighbours import NeighbourEnvironment, neighbour_environment
from .observables import GasProjection, gas_projection_image
from .observation import XRayObservation, absorption_path, observation_geometry, survey_volume, xray_observation
from .particle_chunks import ChunkedProfile, chunked_profile, iter_hdf5_particles, iter_particle_chunks
from .photometry import StellarPhotometry, isophote_shape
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
from .ppv import PositionVelocity, PPVCube, PPVSpectrum, position_velocity, ppv_spectrum, write_ppv
from .products import (
    PowerSpectrum,
    iter_product_chunks,
    power_spectrum,
    read_product,
    reduce_product,
    write_fits,
    write_product,
)
from .shape import EllipsoidProfile, KappaCo
from .shocks import DirectionalShocks, ShockDiagnostics, shock_jumps
from .sightlines import Sightline
from .species import GasSpecies, GasSpeciesField
from .spectroscopy import SpectroscopicTemperature
from .spin import SpinProfile, spin_angle_deg
from .star_formation import StarFormationHistory, StarFormationLaw, StarFormationRate
from .streamlines import SPHStreamline, Streamline, streamline
from .surface_transport import (
    SurfaceIntegral,
    SurfaceStatistics,
    SurfaceTransport,
    surface_integral,
    surface_statistics,
    surface_transport,
)
from .surfaces import (
    ClumpTree,
    GridClumps,
    IsoSurface,
    SurfaceFlux,
    clump_tree,
    grid_clumps,
    iso_surface,
    surface_flux,
    triangular_surface,
)
from .track_environment import TrajectoryEnvironment, phase_residence, trajectory_environment
from .trajectories import ParticleSample, ParticleTrajectories, RecyclingEvent, particle_trajectories
from .turbulence import FieldGradients, LocalGasDynamics, Turbulence, VelocityStructureFunction
from .unbinding import IterativeUnbinding
from .velocity_spectrum import DensityVelocitySpectrum, density_velocity_spectrum, velocity_spectrum
from .windows import EventStack, EventWindow, event_windows, quenching_events, stack_events
from .winds import WindProfile
from .xray import XRayBands, xray_band_table

__all__ = [
    "ChunkedProfile",
    "chunked_profile",
    "iter_particle_chunks",
    "iter_hdf5_particles",
    "write_fields",
    "read_fields",
    "sky_coordinates",
    "LeafGrid",
    "leaf_deposit",
    "leaf_sample",
    "leaf_ray",
    "leaf_gradient",
    "lightcone_shells",
    "lightcone_projection",
    "observation_geometry",
    "XRayObservation",
    "xray_observation",
    "absorption_path",
    "survey_volume",
    "lensing_geometry",
    "LensingMap",
    "lensing_map",
    "LensingProfile",
    "lensing_profile",
    "DiscMagneticField",
    "CosmicRayPressure",
    "Streamline",
    "streamline",
    "SPHStreamline",
    "GridRay",
    "OffAxisProjection",
    "grid_ray",
    "off_axis_projection",
    "ray_transfer",
    "ShockDiagnostics",
    "DirectionalShocks",
    "shock_jumps",
    "DensityVelocitySpectrum",
    "density_velocity_spectrum",
    "ParticleExtrema",
    "sample_at_extrema",
    "ConditionalDistribution",
    "conditional_distribution",
    "GasSpecies",
    "GasSpeciesField",
    "TrajectoryEnvironment",
    "trajectory_environment",
    "phase_residence",
    "JeansAnalysis",
    "jeans_scales",
    "ClumpCatalogue",
    "GridClumpCatalogue",
    "grid_clump_catalogue",
    "FieldGradients",
    "LocalGasDynamics",
    "SurfaceStatistics",
    "SurfaceIntegral",
    "SurfaceTransport",
    "surface_statistics",
    "surface_integral",
    "surface_transport",
    "SightlineAbsorption",
    "absorption_line",
    "column_density_distribution",
    "sightline_absorption",
    "BlackHoleAccretion",
    "black_hole_accretion",
    "GasAperture",
    "gas_aperture",
    "NeighbourRedFraction",
    "PeriodicCorrelation",
    "neighbour_red_fraction",
    "periodic_correlation",
    "CatalogueMatches",
    "CataloguePair",
    "crossmatch_catalogues",
    "external_matches",
    "DirectionalCGM",
    "FreeFallProfile",
    "voigt_spectrum",
    "ParticleMembership",
    "TracerParent",
    "ZoomContamination",
    "map_tracer_parents",
    "particle_membership",
    "zoom_contamination",
    "StellarPhotometry",
    "isophote_shape",
    "IterativeUnbinding",
    "velocity_spectrum",
    "WindProfile",
    "AlignedResults",
    "ResultStack",
    "align_results",
    "stack_results",
    "RotationCurve",
    "ToomreQ",
    "VelocityAnisotropy",
    "epicyclic_frequency",
    "FourierModes",
    "DehnenBar",
    "DehnenResult",
    "BarStructure",
    "bar_structure",
    "ParticleDeposit",
    "GridSample",
    "SPHSample",
    "sample_grid",
    "ClumpTree",
    "clump_tree",
    "GridClumps",
    "grid_clumps",
    "IsoSurface",
    "iso_surface",
    "triangular_surface",
    "SurfaceFlux",
    "surface_flux",
    "PowerSpectrum",
    "iter_product_chunks",
    "power_spectrum",
    "read_product",
    "reduce_product",
    "write_fits",
    "write_product",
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
    "ChemicalEvolution",
    "HaloEquilibrium",
    "ImageClumps",
    "ParticleClumps",
    "segment_image",
    "MagneticDiagnostics",
    "PPVCube",
    "PPVSpectrum",
    "PositionVelocity",
    "position_velocity",
    "ppv_spectrum",
    "write_ppv",
    "Sightline",
    "Turbulence",
    "VelocityStructureFunction",
    "CenterOffset",
    "NeighbourDensity",
    "SatelliteEnvironment",
    "neighbour_density",
    "orbit_environment",
    "stripping_pressure",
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
    "XRayBands",
    "xray_band_table",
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
