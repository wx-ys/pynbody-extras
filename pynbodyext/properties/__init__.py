"""Curated particle measurements, catalogue analyses and data products.

Each public name loads its defining module on first use. Import additional
calculators directly from their modules in pynbodyext.extensions.
"""

from typing import TYPE_CHECKING, Any

from pynbodyext._routes import PROPERTIES as _PROPERTIES
from pynbodyext.util._module_aliases import lazy_export as _lazy_export

if TYPE_CHECKING:
    from pynbodyext.analysis.catalogues.alignment import AlignedResults, ResultStack, align_results, stack_results
    from pynbodyext.analysis.catalogues.clustering import (
        NeighbourRedFraction,
        PeriodicCorrelation,
        neighbour_red_fraction,
        periodic_correlation,
    )
    from pynbodyext.analysis.catalogues.crossmatch import (
        CatalogueMatches,
        CataloguePair,
        crossmatch_catalogues,
        external_matches,
    )
    from pynbodyext.analysis.catalogues.environment import neighbour_density, orbit_environment, stripping_pressure
    from pynbodyext.analysis.catalogues.matching import (
        ControlMatch,
        StratifiedSample,
        match_controls,
        stratified_sample,
    )
    from pynbodyext.analysis.catalogues.membership import (
        ParticleMembership,
        TracerParent,
        ZoomContamination,
        map_tracer_parents,
        particle_membership,
        zoom_contamination,
    )
    from pynbodyext.analysis.catalogues.neighbours import NeighbourEnvironment, neighbour_environment
    from pynbodyext.analysis.catalogues.population import (
        ConditionalPercentiles,
        MassFunction,
        ProfileStack,
        StarFormingSequence,
        conditional_percentiles,
        mass_function,
        stack_profiles,
        star_forming_sequence,
    )
    from pynbodyext.analysis.histories.assembly import (
        AssemblyHistory,
        FirstCrossing,
        InfallHistory,
        assembly_history,
        first_infall,
    )
    from pynbodyext.analysis.histories.events import EvolutionEvent, merger_changes, threshold_crossings
    from pynbodyext.analysis.histories.evolution import SpinChange, spin_flips
    from pynbodyext.analysis.histories.track_environment import (
        TrajectoryEnvironment,
        phase_residence,
        trajectory_environment,
    )
    from pynbodyext.analysis.histories.trajectories import ParticleTrajectories, RecyclingEvent, particle_trajectories
    from pynbodyext.analysis.histories.windows import (
        EventStack,
        EventWindow,
        event_windows,
        quenching_events,
        stack_events,
    )
    from pynbodyext.analysis.kinematics import combine_kinematics
    from pynbodyext.analysis.lightcone import lightcone_projection, lightcone_shells
    from pynbodyext.analysis.line_profiles import voigt_spectrum
    from pynbodyext.analysis.photometry import isophote_shape
    from pynbodyext.calculate.bins.conditional import conditional_distribution
    from pynbodyext.calculate.bins.gas_maps import covering_fraction
    from pynbodyext.calculate.nodes.properties import PropertyBase
    from pynbodyext.extensions.postprocessors.absorption import (
        SightlineAbsorption,
        absorption_line,
        column_density_distribution,
        sightline_absorption,
    )
    from pynbodyext.extensions.postprocessors.apertures import GasAperture, gas_aperture
    from pynbodyext.extensions.postprocessors.bars import BarStructure
    from pynbodyext.extensions.postprocessors.clump_catalogue import GridClumpCatalogue
    from pynbodyext.extensions.postprocessors.clumps import ImageClumps, segment_image
    from pynbodyext.extensions.postprocessors.columns import CoveringFraction
    from pynbodyext.extensions.postprocessors.conditional import ConditionalDistribution
    from pynbodyext.extensions.postprocessors.fields import GridSample
    from pynbodyext.extensions.postprocessors.flows import MassLoading
    from pynbodyext.extensions.postprocessors.grid_rays import GridRay, OffAxisProjection
    from pynbodyext.extensions.postprocessors.inertia import PrincipalAxes
    from pynbodyext.extensions.postprocessors.lensing import LensingMap
    from pynbodyext.extensions.postprocessors.observation import (
        XRayObservation,
        absorption_path,
        observation_geometry,
        survey_volume,
        xray_observation,
    )
    from pynbodyext.extensions.postprocessors.products import PowerSpectrum, power_spectrum
    from pynbodyext.extensions.postprocessors.species import GasSpeciesField
    from pynbodyext.extensions.postprocessors.streamlines import Streamline
    from pynbodyext.extensions.postprocessors.surface_transport import (
        SurfaceIntegral,
        SurfaceStatistics,
        SurfaceTransport,
        surface_integral,
        surface_statistics,
        surface_transport,
    )
    from pynbodyext.extensions.postprocessors.surfaces import GridClumps, IsoSurface, SurfaceFlux
    from pynbodyext.extensions.postprocessors.velocity_spectrum import (
        DensityVelocitySpectrum,
        density_velocity_spectrum,
        velocity_spectrum,
    )
    from pynbodyext.extensions.posts.ppv import PositionVelocity, PPVSpectrum
    from pynbodyext.extensions.properties._dehnen_result import DehnenResult
    from pynbodyext.extensions.properties.abundance import AbundanceProfile
    from pynbodyext.extensions.properties.accretion import BlackHoleAccretion, black_hole_accretion
    from pynbodyext.extensions.properties.bar_pattern_speed import DehnenBar
    from pynbodyext.extensions.properties.base import (
        ParamContain,
        RadiusAtSurfaceDensity,
        SurfaceDensity,
        VolumeDensity,
    )
    from pynbodyext.extensions.properties.bin_statistics import ParticleExtrema, sample_at_extrema
    from pynbodyext.extensions.properties.binding import IterativeUnbinding, SelfBinding
    from pynbodyext.extensions.properties.cgm import CGMProfile
    from pynbodyext.extensions.properties.chemistry import ChemicalEvolution
    from pynbodyext.extensions.properties.clump_catalogue import ClumpCatalogue
    from pynbodyext.extensions.properties.clumps import ParticleClumps
    from pynbodyext.extensions.properties.columns import ColumnDensity
    from pynbodyext.extensions.properties.directional import DirectionalCGM
    from pynbodyext.extensions.properties.dynamics import FourierModes, RotationCurve, ToomreQ, VelocityAnisotropy
    from pynbodyext.extensions.properties.environment import CenterOffset, NeighbourDensity, SatelliteEnvironment
    from pynbodyext.extensions.properties.equilibrium import HaloEquilibrium
    from pynbodyext.extensions.properties.fields import ParticleDeposit, SPHSample
    from pynbodyext.extensions.properties.flows import PlanarTransport, RadialMassFlux, RadialTransport
    from pynbodyext.extensions.properties.freefall import FreeFallProfile
    from pynbodyext.extensions.properties.generic import (
        AngMomVec,
        CenPos,
        CenVel,
        KappaRot,
        KappaRotMean,
        SpinParam,
        VirialRadius,
    )
    from pynbodyext.extensions.properties.inertia import InertiaTensor
    from pynbodyext.extensions.properties.jeans import JeansAnalysis
    from pynbodyext.extensions.properties.kinematics import ProjectedKinematics
    from pynbodyext.extensions.properties.leaf_grid import LeafGrid
    from pynbodyext.extensions.properties.lensing import LensingProfile
    from pynbodyext.extensions.properties.magnetism import CosmicRayPressure, DiscMagneticField, MagneticDiagnostics
    from pynbodyext.extensions.properties.observables import GasProjection, gas_projection_image
    from pynbodyext.extensions.properties.particle_chunks import ChunkedProfile, chunked_profile, iter_particle_chunks
    from pynbodyext.extensions.properties.photometry import StellarPhotometry
    from pynbodyext.extensions.properties.ppv import PPVCube
    from pynbodyext.extensions.properties.shape import EllipsoidProfile, KappaCo
    from pynbodyext.extensions.properties.shocks import DirectionalShocks, ShockDiagnostics, shock_jumps
    from pynbodyext.extensions.properties.sightlines import Sightline
    from pynbodyext.extensions.properties.species import GasSpecies
    from pynbodyext.extensions.properties.spectroscopy import SpectroscopicTemperature
    from pynbodyext.extensions.properties.spin import SpinProfile
    from pynbodyext.extensions.properties.star_formation import (
        StarFormationHistory,
        StarFormationLaw,
        StarFormationRate,
    )
    from pynbodyext.extensions.properties.streamlines import SPHStreamline
    from pynbodyext.extensions.properties.sums import ParamSum
    from pynbodyext.extensions.properties.trajectories import ParticleSample
    from pynbodyext.extensions.properties.turbulence import (
        FieldGradients,
        LocalGasDynamics,
        Turbulence,
        VelocityStructureFunction,
    )
    from pynbodyext.extensions.properties.voronoi import VoronoiMeasurement
    from pynbodyext.extensions.properties.winds import WindProfile
    from pynbodyext.extensions.properties.xray import XRayBands, apec_band_table, xray_band_table, xray_emissivity
    from pynbodyext.kernels.bars import bar_structure
    from pynbodyext.kernels.clump_catalogue import grid_clump_catalogue
    from pynbodyext.kernels.dynamics import epicyclic_frequency
    from pynbodyext.kernels.grid_rays import grid_ray, off_axis_projection, ray_transfer
    from pynbodyext.kernels.grids import sample_grid
    from pynbodyext.kernels.jeans import jeans_scales
    from pynbodyext.kernels.leaf_grid import leaf_deposit, leaf_gradient, leaf_ray, leaf_sample
    from pynbodyext.kernels.lensing import lensing_geometry, lensing_map, lensing_profile
    from pynbodyext.kernels.ppv import position_velocity, ppv_spectrum
    from pynbodyext.kernels.streamlines import streamline
    from pynbodyext.kernels.surfaces import (
        ClumpTree,
        clump_tree,
        grid_clumps,
        iso_surface,
        surface_flux,
        triangular_surface,
    )
    from pynbodyext.kernels.vectors import spin_angle_deg
    from pynbodyext.products.arepo import ArepoSnapshot, inspect_arepo, iter_arepo_particles
    from pynbodyext.products.field_products import read_fields, sky_coordinates, write_fields
    from pynbodyext.products.grid import iter_product_chunks, read_product, reduce_product, write_fits, write_product
    from pynbodyext.products.particle_chunks import iter_hdf5_particles
    from pynbodyext.products.ppv import write_ppv
    from pynbodyext.util.camera import Camera
    from pynbodyext.util.rays import project_grid


def __getattr__(name: str) -> Any:
    """Resolve a public name without importing unrelated implementations."""
    return _lazy_export(globals(), _PROPERTIES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _PROPERTIES.keys())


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
