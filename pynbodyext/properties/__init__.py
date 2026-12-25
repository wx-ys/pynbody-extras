"""Particle measurements, catalogue statistics and derived observables.

Import calculators and standalone analysis functions here. The export groups
follow the topics in the package README. Use these public names when writing recipes.
Historical module imports refer to the same objects as their domain paths.
"""

from pynbodyext.util._module_aliases import preserve_imports as _preserve_imports

from .accretion import BlackHoleAccretion, black_hole_accretion
from .arepo import ArepoSnapshot, inspect_arepo, iter_arepo_particles
from .bar_pattern_speed import DehnenBar, DehnenResult
from .base import ParamContain, ParamSum, PropertyBase, RadiusAtSurfaceDensity, SurfaceDensity, VolumeDensity
from .bin_statistics import ConditionalDistribution, ParticleExtrema, conditional_distribution, sample_at_extrema
from .catalogues import (
    alignment as alignment,
    clustering as clustering,
    crossmatch as crossmatch,
    environment as environment,
    matching as matching,
    membership as membership,
    neighbours as neighbours,
    population as population,
)
from .catalogues.alignment import AlignedResults, ResultStack, align_results, stack_results
from .catalogues.clustering import (
    NeighbourRedFraction,
    PeriodicCorrelation,
    neighbour_red_fraction,
    periodic_correlation,
)
from .catalogues.crossmatch import CatalogueMatches, CataloguePair, crossmatch_catalogues, external_matches
from .catalogues.environment import (
    CenterOffset,
    NeighbourDensity,
    SatelliteEnvironment,
    neighbour_density,
    orbit_environment,
    stripping_pressure,
)
from .catalogues.matching import ControlMatch, StratifiedSample, match_controls, stratified_sample
from .catalogues.membership import (
    ParticleMembership,
    TracerParent,
    ZoomContamination,
    map_tracer_parents,
    particle_membership,
    zoom_contamination,
)
from .catalogues.neighbours import NeighbourEnvironment, neighbour_environment
from .catalogues.population import (
    ConditionalPercentiles,
    MassFunction,
    ProfileStack,
    StarFormingSequence,
    conditional_percentiles,
    mass_function,
    stack_profiles,
    star_forming_sequence,
)
from .field_products import read_fields, sky_coordinates, write_fields
from .fields import GridSample, ParticleDeposit, SPHSample, sample_grid
from .gas import (
    cgm as cgm,
    directional as directional,
    equilibrium as equilibrium,
    flows as flows,
    freefall as freefall,
    jeans as jeans,
    magnetism as magnetism,
    shocks as shocks,
    species as species,
    star_formation as star_formation,
    turbulence as turbulence,
    winds as winds,
)
from .gas.cgm import CGMProfile
from .gas.directional import DirectionalCGM
from .gas.equilibrium import HaloEquilibrium
from .gas.flows import MassLoading, PlanarTransport, RadialMassFlux, RadialTransport
from .gas.freefall import FreeFallProfile
from .gas.jeans import JeansAnalysis, jeans_scales
from .gas.magnetism import CosmicRayPressure, DiscMagneticField, MagneticDiagnostics
from .gas.shocks import DirectionalShocks, ShockDiagnostics, shock_jumps
from .gas.species import GasSpecies, GasSpeciesField
from .gas.star_formation import StarFormationHistory, StarFormationLaw, StarFormationRate
from .gas.turbulence import FieldGradients, LocalGasDynamics, Turbulence, VelocityStructureFunction
from .gas.winds import WindProfile
from .generic import AngMomVec, CenPos, CenVel, KappaRot, KappaRotMean, SpinParam, VirialRadius
from .histories import (
    assembly as assembly,
    events as events,
    evolution as evolution,
    track_environment as track_environment,
    trajectories as trajectories,
    windows as windows,
)
from .histories.assembly import AssemblyHistory, FirstCrossing, InfallHistory, assembly_history, first_infall
from .histories.events import EvolutionEvent, merger_changes, threshold_crossings
from .histories.evolution import SpinChange, spin_flips
from .histories.track_environment import TrajectoryEnvironment, phase_residence, trajectory_environment
from .histories.trajectories import ParticleSample, ParticleTrajectories, RecyclingEvent, particle_trajectories
from .histories.windows import EventStack, EventWindow, event_windows, quenching_events, stack_events
from .lightcone import lightcone_projection, lightcone_shells
from .observing import (
    absorption as absorption,
    apertures as apertures,
    columns as columns,
    kinematics as kinematics,
    lensing as lensing,
    line_profiles as line_profiles,
    observables as observables,
    observation as observation,
    ppv as ppv,
    sightlines as sightlines,
    spectroscopy as spectroscopy,
    xray as xray,
)
from .observing.absorption import (
    SightlineAbsorption,
    absorption_line,
    column_density_distribution,
    sightline_absorption,
)
from .observing.apertures import GasAperture, gas_aperture
from .observing.columns import ColumnDensity, CoveringFraction, covering_fraction
from .observing.kinematics import ProjectedKinematics, combine_kinematics
from .observing.lensing import LensingMap, LensingProfile, lensing_geometry, lensing_map, lensing_profile
from .observing.line_profiles import voigt_spectrum
from .observing.observables import GasProjection, gas_projection_image
from .observing.observation import (
    XRayObservation,
    absorption_path,
    observation_geometry,
    survey_volume,
    xray_observation,
)
from .observing.ppv import PositionVelocity, PPVCube, PPVSpectrum, position_velocity, ppv_spectrum, write_ppv
from .observing.sightlines import Sightline
from .observing.spectroscopy import SpectroscopicTemperature
from .observing.xray import XRayBands, apec_band_table, xray_band_table, xray_emissivity
from .particle_chunks import ChunkedProfile, chunked_profile, iter_hdf5_particles, iter_particle_chunks
from .products import (
    PowerSpectrum,
    iter_product_chunks,
    power_spectrum,
    read_product,
    reduce_product,
    write_fits,
    write_product,
)
from .spatial import (
    clump_catalogue as clump_catalogue,
    clumps as clumps,
    grid_rays as grid_rays,
    leaf_grid as leaf_grid,
    streamlines as streamlines,
    surfaces as surfaces,
)
from .spatial.clump_catalogue import ClumpCatalogue, GridClumpCatalogue, grid_clump_catalogue
from .spatial.clumps import ImageClumps, ParticleClumps, segment_image
from .spatial.grid_rays import (
    Camera,
    GridRay,
    OffAxisProjection,
    grid_ray,
    off_axis_projection,
    project_grid,
    ray_transfer,
)
from .spatial.leaf_grid import LeafGrid, leaf_deposit, leaf_gradient, leaf_ray, leaf_sample
from .spatial.streamlines import SPHStreamline, Streamline, streamline
from .spatial.surfaces import (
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
from .stellar import abundance as abundance, chemistry as chemistry, photometry as photometry
from .stellar.abundance import AbundanceProfile
from .stellar.chemistry import ChemicalEvolution
from .stellar.photometry import StellarPhotometry, isophote_shape
from .structure import (
    bars as bars,
    binding as binding,
    dynamics as dynamics,
    inertia as inertia,
    shape as shape,
    spin as spin,
    unbinding as unbinding,
)
from .structure.bars import BarStructure, FourierModes, bar_structure
from .structure.binding import SelfBinding
from .structure.dynamics import RotationCurve, ToomreQ, VelocityAnisotropy, epicyclic_frequency
from .structure.inertia import InertiaTensor, PrincipalAxes
from .structure.shape import EllipsoidProfile, KappaCo
from .structure.spin import SpinProfile, spin_angle_deg
from .structure.unbinding import IterativeUnbinding
from .surface_transport import (
    SurfaceIntegral,
    SurfaceStatistics,
    SurfaceTransport,
    surface_integral,
    surface_statistics,
    surface_transport,
)
from .velocity_spectrum import DensityVelocitySpectrum, density_velocity_spectrum, velocity_spectrum
from .voronoi import VoronoiMeasurement

# Preserve existing imports and pickle lookups without loading a second copy.
# Only the original flat modules get aliases. New modules use their domain path.
_preserve_imports(
    __name__,
    alignment,
    clustering,
    crossmatch,
    environment,
    matching,
    membership,
    neighbours,
    population,
    assembly,
    events,
    evolution,
    track_environment,
    trajectories,
    windows,
    bars,
    binding,
    dynamics,
    inertia,
    shape,
    spin,
    unbinding,
    cgm,
    directional,
    equilibrium,
    flows,
    freefall,
    jeans,
    magnetism,
    shocks,
    species,
    star_formation,
    turbulence,
    winds,
    abundance,
    chemistry,
    photometry,
    absorption,
    apertures,
    columns,
    kinematics,
    lensing,
    line_profiles,
    observables,
    observation,
    ppv,
    sightlines,
    spectroscopy,
    xray,
    clump_catalogue,
    clumps,
    grid_rays,
    leaf_grid,
    streamlines,
    surfaces,
)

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


def __getattr__(name: str) -> object:
    """Expose new calculator providers without maintaining a second import list."""
    if name.startswith("_"):
        raise AttributeError(name)
    from pynbodyext._assembly import exports

    for group in ("properties", "postprocessors"):
        cls = exports(group).get(name)
        if cls is not None:
            return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include discovered names in interactive completion."""
    from pynbodyext._assembly import exports

    return sorted(set(globals()) | exports("properties").keys() | exports("postprocessors").keys())
