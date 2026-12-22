"""Particle measurements, catalogue statistics and derived observables.

Import calculators and standalone analysis functions here. The export groups
follow the topics in the package README. Each implementation stays in its
original module so stored class paths resolve to the same objects.
"""

from .absorption import SightlineAbsorption, absorption_line, column_density_distribution, sightline_absorption
from .abundance import AbundanceProfile
from .accretion import BlackHoleAccretion, black_hole_accretion
from .alignment import AlignedResults, ResultStack, align_results, stack_results
from .apertures import GasAperture, gas_aperture
from .arepo import ArepoSnapshot, inspect_arepo, iter_arepo_particles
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
from .grid_rays import Camera, GridRay, OffAxisProjection, grid_ray, off_axis_projection, project_grid, ray_transfer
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
from .voronoi import VoronoiMeasurement
from .windows import EventStack, EventWindow, event_windows, quenching_events, stack_events
from .winds import WindProfile
from .xray import XRayBands, apec_band_table, xray_band_table, xray_emissivity

__all__ = [
    # Particle measurements and dynamics
    "ParamContain",
    "ParamSum",
    "PropertyBase",
    "RadiusAtSurfaceDensity",
    "SurfaceDensity",
    "VolumeDensity",
    "AngMomVec",
    "CenPos",
    "CenVel",
    "KappaRot",
    "KappaRotMean",
    "SpinParam",
    "VirialRadius",
    "InertiaTensor",
    "PrincipalAxes",
    "EllipsoidProfile",
    "KappaCo",
    "SpinProfile",
    "spin_angle_deg",
    "RotationCurve",
    "ToomreQ",
    "VelocityAnisotropy",
    "epicyclic_frequency",
    "BarStructure",
    "FourierModes",
    "bar_structure",
    "DehnenBar",
    "DehnenResult",
    "SelfBinding",
    "IterativeUnbinding",
    # Gas, stars and feedback
    "GasSpecies",
    "GasSpeciesField",
    "CGMProfile",
    "DirectionalCGM",
    "MassLoading",
    "PlanarTransport",
    "RadialMassFlux",
    "RadialTransport",
    "WindProfile",
    "StarFormationHistory",
    "StarFormationLaw",
    "StarFormationRate",
    "AbundanceProfile",
    "ChemicalEvolution",
    "BlackHoleAccretion",
    "black_hole_accretion",
    "HaloEquilibrium",
    "FreeFallProfile",
    "JeansAnalysis",
    "jeans_scales",
    "CosmicRayPressure",
    "DiscMagneticField",
    "MagneticDiagnostics",
    "FieldGradients",
    "LocalGasDynamics",
    "Turbulence",
    "VelocityStructureFunction",
    "DirectionalShocks",
    "ShockDiagnostics",
    "shock_jumps",
    # Catalogues and populations
    "ParticleMembership",
    "TracerParent",
    "ZoomContamination",
    "map_tracer_parents",
    "particle_membership",
    "zoom_contamination",
    "CatalogueMatches",
    "CataloguePair",
    "crossmatch_catalogues",
    "external_matches",
    "ControlMatch",
    "StratifiedSample",
    "match_controls",
    "stratified_sample",
    "NeighbourEnvironment",
    "neighbour_environment",
    "CenterOffset",
    "NeighbourDensity",
    "SatelliteEnvironment",
    "neighbour_density",
    "orbit_environment",
    "stripping_pressure",
    "NeighbourRedFraction",
    "PeriodicCorrelation",
    "neighbour_red_fraction",
    "periodic_correlation",
    "ConditionalPercentiles",
    "MassFunction",
    "ProfileStack",
    "StarFormingSequence",
    "conditional_percentiles",
    "mass_function",
    "stack_profiles",
    "star_forming_sequence",
    "AlignedResults",
    "ResultStack",
    "align_results",
    "stack_results",
    # Histories and events
    "AssemblyHistory",
    "FirstCrossing",
    "InfallHistory",
    "assembly_history",
    "first_infall",
    "SpinChange",
    "spin_flips",
    "ParticleSample",
    "ParticleTrajectories",
    "RecyclingEvent",
    "particle_trajectories",
    "TrajectoryEnvironment",
    "phase_residence",
    "trajectory_environment",
    "EvolutionEvent",
    "merger_changes",
    "threshold_crossings",
    "EventStack",
    "EventWindow",
    "event_windows",
    "quenching_events",
    "stack_events",
    # Projected measurements and spectra
    "StellarPhotometry",
    "isophote_shape",
    "ProjectedKinematics",
    "combine_kinematics",
    "GasProjection",
    "gas_projection_image",
    "GasAperture",
    "gas_aperture",
    "XRayObservation",
    "absorption_path",
    "observation_geometry",
    "survey_volume",
    "xray_observation",
    "LensingMap",
    "LensingProfile",
    "lensing_geometry",
    "lensing_map",
    "lensing_profile",
    "XRayBands",
    "apec_band_table",
    "xray_band_table",
    "xray_emissivity",
    "SpectroscopicTemperature",
    "ColumnDensity",
    "CoveringFraction",
    "covering_fraction",
    "Sightline",
    "SightlineAbsorption",
    "absorption_line",
    "column_density_distribution",
    "sightline_absorption",
    "voigt_spectrum",
    "PositionVelocity",
    "PPVCube",
    "PPVSpectrum",
    "position_velocity",
    "ppv_spectrum",
    "write_ppv",
    # Spatial fields and structures
    "GridSample",
    "ParticleDeposit",
    "SPHSample",
    "sample_grid",
    "LeafGrid",
    "leaf_deposit",
    "leaf_gradient",
    "leaf_ray",
    "leaf_sample",
    "GridRay",
    "OffAxisProjection",
    "VoronoiMeasurement",
    "Camera",
    "project_grid",
    "grid_ray",
    "off_axis_projection",
    "ray_transfer",
    "SPHStreamline",
    "Streamline",
    "streamline",
    "ImageClumps",
    "ParticleClumps",
    "segment_image",
    "ClumpCatalogue",
    "GridClumpCatalogue",
    "grid_clump_catalogue",
    "ClumpTree",
    "GridClumps",
    "IsoSurface",
    "SurfaceFlux",
    "clump_tree",
    "grid_clumps",
    "iso_surface",
    "surface_flux",
    "triangular_surface",
    "SurfaceIntegral",
    "SurfaceStatistics",
    "SurfaceTransport",
    "surface_integral",
    "surface_statistics",
    "surface_transport",
    "DensityVelocitySpectrum",
    "density_velocity_spectrum",
    "velocity_spectrum",
    # Statistics and data products
    "ArepoSnapshot",
    "inspect_arepo",
    "iter_arepo_particles",
    "ConditionalDistribution",
    "ParticleExtrema",
    "conditional_distribution",
    "sample_at_extrema",
    "ChunkedProfile",
    "chunked_profile",
    "iter_hdf5_particles",
    "iter_particle_chunks",
    "PowerSpectrum",
    "iter_product_chunks",
    "power_spectrum",
    "read_product",
    "reduce_product",
    "write_fits",
    "write_product",
    "read_fields",
    "sky_coordinates",
    "write_fields",
    "lightcone_projection",
    "lightcone_shells",
]
