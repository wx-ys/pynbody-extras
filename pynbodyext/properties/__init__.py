"""Curated particle measurements, catalogue analyses and data products.

Each public name loads its defining module on first use. Import additional
calculators directly from their modules in pynbodyext.extensions.
"""

from typing import TYPE_CHECKING, Any

from pynbodyext._routes import PROPERTIES as _PROPERTIES
from pynbodyext.util._module_aliases import lazy_export as _lazy_export

if TYPE_CHECKING:
    from pynbodyext.analysis.action_fit import OrbitActionFit as OrbitActionFit, fit_orbit_actions as fit_orbit_actions
    from pynbodyext.analysis.actions import ActionAngles as ActionAngles, orbital_actions as orbital_actions
    from pynbodyext.analysis.adaptive import (
        fit_adaptive_potential as fit_adaptive_potential,
        potential_targets as potential_targets,
    )
    from pynbodyext.analysis.catalogues.alignment import (
        AlignedResults as AlignedResults,
        ResultStack as ResultStack,
        align_results as align_results,
        stack_results as stack_results,
    )
    from pynbodyext.analysis.catalogues.clustering import (
        NeighbourRedFraction as NeighbourRedFraction,
        PeriodicCorrelation as PeriodicCorrelation,
        neighbour_red_fraction as neighbour_red_fraction,
        periodic_correlation as periodic_correlation,
    )
    from pynbodyext.analysis.catalogues.crossmatch import (
        CatalogueMatches as CatalogueMatches,
        CataloguePair as CataloguePair,
        crossmatch_catalogues as crossmatch_catalogues,
        external_matches as external_matches,
    )
    from pynbodyext.analysis.catalogues.environment import (
        neighbour_density as neighbour_density,
        orbit_environment as orbit_environment,
        stripping_pressure as stripping_pressure,
    )
    from pynbodyext.analysis.catalogues.matching import (
        ControlMatch as ControlMatch,
        StratifiedSample as StratifiedSample,
        match_controls as match_controls,
        stratified_sample as stratified_sample,
    )
    from pynbodyext.analysis.catalogues.membership import (
        ParticleMembership as ParticleMembership,
        TracerParent as TracerParent,
        ZoomContamination as ZoomContamination,
        map_tracer_parents as map_tracer_parents,
        particle_membership as particle_membership,
        zoom_contamination as zoom_contamination,
    )
    from pynbodyext.analysis.catalogues.neighbours import (
        NeighbourEnvironment as NeighbourEnvironment,
        neighbour_environment as neighbour_environment,
    )
    from pynbodyext.analysis.catalogues.population import (
        ConditionalPercentiles as ConditionalPercentiles,
        MassFunction as MassFunction,
        ProfileStack as ProfileStack,
        StarFormingSequence as StarFormingSequence,
        conditional_percentiles as conditional_percentiles,
        mass_function as mass_function,
        stack_profiles as stack_profiles,
        star_forming_sequence as star_forming_sequence,
    )
    from pynbodyext.analysis.focal_scan import FocalScan as FocalScan, scan_focal_lengths as scan_focal_lengths
    from pynbodyext.analysis.frequencies import FrequencyMap as FrequencyMap, frequency_map as frequency_map
    from pynbodyext.analysis.gas_virial import eulerian_virial as eulerian_virial
    from pynbodyext.analysis.guiding import GuidingOrbits as GuidingOrbits, guiding_centre as guiding_centre
    from pynbodyext.analysis.histories.angular_momentum import (
        AngularMomentumBudget as AngularMomentumBudget,
        angular_momentum_budget as angular_momentum_budget,
    )
    from pynbodyext.analysis.histories.assembly import (
        AssemblyHistory as AssemblyHistory,
        FirstCrossing as FirstCrossing,
        InfallHistory as InfallHistory,
        assembly_history as assembly_history,
        first_infall as first_infall,
    )
    from pynbodyext.analysis.histories.components import (
        ComponentHistory as ComponentHistory,
        ComponentTransition as ComponentTransition,
        compare_components as compare_components,
        component_history as component_history,
    )
    from pynbodyext.analysis.histories.events import (
        EvolutionEvent as EvolutionEvent,
        merger_changes as merger_changes,
        threshold_crossings as threshold_crossings,
    )
    from pynbodyext.analysis.histories.evolution import SpinChange as SpinChange, spin_flips as spin_flips
    from pynbodyext.analysis.histories.filaments import filament_history as filament_history
    from pynbodyext.analysis.histories.halo_boundary import (
        SplashbackRadius as SplashbackRadius,
        splashback_radius as splashback_radius,
    )
    from pynbodyext.analysis.histories.migration import (
        RadialMigration as RadialMigration,
        radial_migration as radial_migration,
    )
    from pynbodyext.analysis.histories.migration_budget import (
        MigrationInterval as MigrationInterval,
        MigrationMatrix as MigrationMatrix,
    )
    from pynbodyext.analysis.histories.phase_space import (
        MixingHistory as MixingHistory,
        PhaseSpaceMixing as PhaseSpaceMixing,
    )
    from pynbodyext.analysis.histories.splashback import (
        SplashbackEvents as SplashbackEvents,
        splashback_events as splashback_events,
    )
    from pynbodyext.analysis.histories.track_environment import (
        TrajectoryEnvironment as TrajectoryEnvironment,
        phase_residence as phase_residence,
        trajectory_environment as trajectory_environment,
    )
    from pynbodyext.analysis.histories.trajectories import (
        ParticleTrajectories as ParticleTrajectories,
        RecyclingEvent as RecyclingEvent,
        particle_trajectories as particle_trajectories,
    )
    from pynbodyext.analysis.histories.virial import (
        eulerian_history as eulerian_history,
        virial_history as virial_history,
    )
    from pynbodyext.analysis.histories.windows import (
        EventStack as EventStack,
        EventWindow as EventWindow,
        event_windows as event_windows,
        quenching_events as quenching_events,
        stack_events as stack_events,
    )
    from pynbodyext.analysis.kinematics import combine_kinematics as combine_kinematics
    from pynbodyext.analysis.lightcone import (
        lightcone_projection as lightcone_projection,
        lightcone_shells as lightcone_shells,
    )
    from pynbodyext.analysis.line_profiles import voigt_spectrum as voigt_spectrum
    from pynbodyext.analysis.orbits import OrbitTrack as OrbitTrack, integrate_orbit as integrate_orbit
    from pynbodyext.analysis.phase_space import (
        PhaseSpaceCurve as PhaseSpaceCurve,
        PhaseSpaceEstimate as PhaseSpaceEstimate,
        phase_space_density as phase_space_density,
        phase_space_distribution as phase_space_distribution,
    )
    from pynbodyext.analysis.photometry import isophote_shape as isophote_shape
    from pynbodyext.analysis.potential import (
        PotentialModel as PotentialModel,
        direct_field as direct_field,
        fit_cylindrical_potential as fit_cylindrical_potential,
        fit_potential as fit_potential,
        isochrone_potential as isochrone_potential,
        particle_field as particle_field,
    )
    from pynbodyext.analysis.potential_quality import (
        potential_quality as potential_quality,
        replay_quality as replay_quality,
    )
    from pynbodyext.analysis.schwarzschild.library import OrbitLibrary as OrbitLibrary, build_library as build_library
    from pynbodyext.analysis.schwarzschild.starts import (
        OrbitStarts as OrbitStarts,
        orbit_starts as orbit_starts,
        start_space as start_space,
    )
    from pynbodyext.analysis.stellar import StellarComponents as StellarComponents, StellarFeatures as StellarFeatures
    from pynbodyext.analysis.torque import TorqueResult as TorqueResult
    from pynbodyext.analysis.virial import VirialResult as VirialResult, tensor_virial as tensor_virial
    from pynbodyext.calculate.bins.conditional import conditional_distribution as conditional_distribution
    from pynbodyext.calculate.bins.gas_maps import covering_fraction as covering_fraction
    from pynbodyext.calculate.nodes.properties import PropertyBase as PropertyBase
    from pynbodyext.extensions.postprocessors.absorption import (
        SightlineAbsorption as SightlineAbsorption,
        absorption_line as absorption_line,
        column_density_distribution as column_density_distribution,
        sightline_absorption as sightline_absorption,
    )
    from pynbodyext.extensions.postprocessors.actions import (
        FitOrbitActions as FitOrbitActions,
        GuidingCentre as GuidingCentre,
        OrbitalActions as OrbitalActions,
    )
    from pynbodyext.extensions.postprocessors.apertures import GasAperture as GasAperture, gas_aperture as gas_aperture
    from pynbodyext.extensions.postprocessors.bars import BarStructure as BarStructure
    from pynbodyext.extensions.postprocessors.clump_catalogue import GridClumpCatalogue as GridClumpCatalogue
    from pynbodyext.extensions.postprocessors.clumps import ImageClumps as ImageClumps, segment_image as segment_image
    from pynbodyext.extensions.postprocessors.columns import CoveringFraction as CoveringFraction
    from pynbodyext.extensions.postprocessors.conditional import ConditionalDistribution as ConditionalDistribution
    from pynbodyext.extensions.postprocessors.cosmic_web import (
        TidalAnisotropy as TidalAnisotropy,
        TWeb as TWeb,
        VWeb as VWeb,
        t_web as t_web,
        tidal_anisotropy as tidal_anisotropy,
        v_web as v_web,
    )
    from pynbodyext.extensions.postprocessors.fields import GridSample as GridSample
    from pynbodyext.extensions.postprocessors.filament_profiles import (
        FilamentProfile as FilamentProfile,
        filament_profile as filament_profile,
    )
    from pynbodyext.extensions.postprocessors.filament_transport import (
        FilamentTransport as FilamentTransport,
        filament_transport as filament_transport,
    )
    from pynbodyext.extensions.postprocessors.filaments import (
        FilamentSkeleton as FilamentSkeleton,
        filament_skeleton as filament_skeleton,
    )
    from pynbodyext.extensions.postprocessors.flows import MassLoading as MassLoading
    from pynbodyext.extensions.postprocessors.grid_rays import (
        GridRay as GridRay,
        OffAxisProjection as OffAxisProjection,
    )
    from pynbodyext.extensions.postprocessors.inertia import PrincipalAxes as PrincipalAxes
    from pynbodyext.extensions.postprocessors.lensing import LensingMap as LensingMap
    from pynbodyext.extensions.postprocessors.observation import (
        XRayObservation as XRayObservation,
        absorption_path as absorption_path,
        observation_geometry as observation_geometry,
        survey_volume as survey_volume,
        xray_observation as xray_observation,
    )
    from pynbodyext.extensions.postprocessors.orbits import (
        OrbitFrequencies as OrbitFrequencies,
        OrbitIntegration as OrbitIntegration,
        PotentialQuality as PotentialQuality,
        PotentialTides as PotentialTides,
    )
    from pynbodyext.extensions.postprocessors.phase_space import PhaseSpaceDistribution as PhaseSpaceDistribution
    from pynbodyext.extensions.postprocessors.products import (
        PowerSpectrum as PowerSpectrum,
        power_spectrum as power_spectrum,
    )
    from pynbodyext.extensions.postprocessors.schwarzschild import OrbitOccupations as OrbitOccupations
    from pynbodyext.extensions.postprocessors.species import GasSpeciesField as GasSpeciesField
    from pynbodyext.extensions.postprocessors.stellar import (
        StellarDecomposition as StellarDecomposition,
        StellarMaps as StellarMaps,
    )
    from pynbodyext.extensions.postprocessors.streamlines import Streamline as Streamline
    from pynbodyext.extensions.postprocessors.surface_transport import (
        AngularMomentumFlux as AngularMomentumFlux,
        SurfaceIntegral as SurfaceIntegral,
        SurfaceStatistics as SurfaceStatistics,
        SurfaceTransport as SurfaceTransport,
        angular_momentum_flux as angular_momentum_flux,
        surface_integral as surface_integral,
        surface_statistics as surface_statistics,
        surface_transport as surface_transport,
    )
    from pynbodyext.extensions.postprocessors.surfaces import (
        GridClumps as GridClumps,
        IsoSurface as IsoSurface,
        SurfaceMassFlux as SurfaceMassFlux,
        SurfaceVolumeFlux as SurfaceVolumeFlux,
    )
    from pynbodyext.extensions.postprocessors.torque import TorqueMap as TorqueMap, TorqueProfile as TorqueProfile
    from pynbodyext.extensions.postprocessors.velocity_spectrum import (
        DensityVelocitySpectrum as DensityVelocitySpectrum,
        density_velocity_spectrum as density_velocity_spectrum,
        velocity_spectrum as velocity_spectrum,
    )
    from pynbodyext.extensions.postprocessors.virial import (
        VirialFromTorque as VirialFromTorque,
        VirialSurface as VirialSurface,
        virial_surface as virial_surface,
    )
    from pynbodyext.extensions.posts.ppv import PositionVelocity as PositionVelocity, PPVSpectrum as PPVSpectrum
    from pynbodyext.extensions.properties._dehnen_result import DehnenResult as DehnenResult
    from pynbodyext.extensions.properties.abundance import AbundanceProfile as AbundanceProfile
    from pynbodyext.extensions.properties.accretion import BlackHoleAccretion as BlackHoleAccretion
    from pynbodyext.extensions.properties.bar_pattern_speed import DehnenBar as DehnenBar
    from pynbodyext.extensions.properties.base import (
        ParamContain as ParamContain,
        RadiusAtSurfaceDensity as RadiusAtSurfaceDensity,
        SurfaceDensity as SurfaceDensity,
        VolumeDensity as VolumeDensity,
    )
    from pynbodyext.extensions.properties.bin_statistics import (
        ParticleExtrema as ParticleExtrema,
        sample_at_extrema as sample_at_extrema,
    )
    from pynbodyext.extensions.properties.binding import (
        IterativeUnbinding as IterativeUnbinding,
        SelfBinding as SelfBinding,
    )
    from pynbodyext.extensions.properties.cgm import CGMProfile as CGMProfile
    from pynbodyext.extensions.properties.chemistry import ChemicalEvolution as ChemicalEvolution
    from pynbodyext.extensions.properties.clump_catalogue import ClumpCatalogue as ClumpCatalogue
    from pynbodyext.extensions.properties.clumps import ParticleClumps as ParticleClumps
    from pynbodyext.extensions.properties.columns import ColumnDensity as ColumnDensity
    from pynbodyext.extensions.properties.directional import DirectionalCGM as DirectionalCGM
    from pynbodyext.extensions.properties.dynamics import (
        FourierModes as FourierModes,
        RotationCurve as RotationCurve,
        ToomreQ as ToomreQ,
        VelocityAnisotropy as VelocityAnisotropy,
    )
    from pynbodyext.extensions.properties.environment import (
        CenterOffset as CenterOffset,
        NeighbourDensity as NeighbourDensity,
        SatelliteEnvironment as SatelliteEnvironment,
    )
    from pynbodyext.extensions.properties.equilibrium import HaloEquilibrium as HaloEquilibrium
    from pynbodyext.extensions.properties.fields import ParticleDeposit as ParticleDeposit, SPHSample as SPHSample
    from pynbodyext.extensions.properties.flows import (
        PlanarTransport as PlanarTransport,
        RadialMassFlux as RadialMassFlux,
        RadialTransport as RadialTransport,
    )
    from pynbodyext.extensions.properties.freefall import FreeFallProfile as FreeFallProfile
    from pynbodyext.extensions.properties.generic import (
        AngMomVec as AngMomVec,
        CenPos as CenPos,
        CenVel as CenVel,
        KappaRot as KappaRot,
        KappaRotMean as KappaRotMean,
        SpinParam as SpinParam,
        VirialRadius as VirialRadius,
    )
    from pynbodyext.extensions.properties.inertia import InertiaTensor as InertiaTensor
    from pynbodyext.extensions.properties.jeans import JeansAnalysis as JeansAnalysis
    from pynbodyext.extensions.properties.kinematics import ProjectedKinematics as ProjectedKinematics
    from pynbodyext.extensions.properties.leaf_grid import LeafGrid as LeafGrid
    from pynbodyext.extensions.properties.lensing import LensingProfile as LensingProfile
    from pynbodyext.extensions.properties.magnetism import (
        CosmicRayPressure as CosmicRayPressure,
        DiscMagneticField as DiscMagneticField,
        MagneticDiagnostics as MagneticDiagnostics,
    )
    from pynbodyext.extensions.properties.observables import (
        GasProjection as GasProjection,
        gas_projection_image as gas_projection_image,
    )
    from pynbodyext.extensions.properties.particle_chunks import (
        ChunkedProfile as ChunkedProfile,
        chunked_profile as chunked_profile,
        iter_particle_chunks as iter_particle_chunks,
    )
    from pynbodyext.extensions.properties.phase_space import PhaseSpaceDensity as PhaseSpaceDensity
    from pynbodyext.extensions.properties.photometry import StellarPhotometry as StellarPhotometry
    from pynbodyext.extensions.properties.potential import (
        AdaptiveExpansion as AdaptiveExpansion,
        CylindricalExpansion as CylindricalExpansion,
        PotentialExpansion as PotentialExpansion,
    )
    from pynbodyext.extensions.properties.ppv import PPVCube as PPVCube
    from pynbodyext.extensions.properties.shape import EllipsoidProfile as EllipsoidProfile, KappaCo as KappaCo
    from pynbodyext.extensions.properties.shocks import (
        DirectionalShocks as DirectionalShocks,
        ShockDiagnostics as ShockDiagnostics,
        shock_jumps as shock_jumps,
    )
    from pynbodyext.extensions.properties.sightlines import Sightline as Sightline
    from pynbodyext.extensions.properties.species import GasSpecies as GasSpecies
    from pynbodyext.extensions.properties.spectroscopy import SpectroscopicTemperature as SpectroscopicTemperature
    from pynbodyext.extensions.properties.spin import SpinProfile as SpinProfile
    from pynbodyext.extensions.properties.star_formation import (
        StarFormationHistory as StarFormationHistory,
        StarFormationLaw as StarFormationLaw,
        StarFormationRate as StarFormationRate,
    )
    from pynbodyext.extensions.properties.stellar import StellarKinematics as StellarKinematics
    from pynbodyext.extensions.properties.streamlines import SPHStreamline as SPHStreamline
    from pynbodyext.extensions.properties.sums import ParamSum as ParamSum
    from pynbodyext.extensions.properties.thermochemistry import (
        HydrogenPartition as HydrogenPartition,
        IonizationEquilibrium as IonizationEquilibrium,
        SpeciesBudget as SpeciesBudget,
    )
    from pynbodyext.extensions.properties.torque import (
        GravitationalTorque as GravitationalTorque,
        TorqueMatrix as TorqueMatrix,
    )
    from pynbodyext.extensions.properties.trajectories import ParticleSample as ParticleSample
    from pynbodyext.extensions.properties.turbulence import (
        FieldGradients as FieldGradients,
        LocalGasDynamics as LocalGasDynamics,
        Turbulence as Turbulence,
        VelocityStructureFunction as VelocityStructureFunction,
    )
    from pynbodyext.extensions.properties.virial import GasVirial as GasVirial, TensorVirial as TensorVirial
    from pynbodyext.extensions.properties.voronoi import VoronoiMeasurement as VoronoiMeasurement
    from pynbodyext.extensions.properties.winds import WindProfile as WindProfile
    from pynbodyext.extensions.properties.xray import (
        XRayBands as XRayBands,
        apec_band_table as apec_band_table,
        xray_band_table as xray_band_table,
        xray_emissivity as xray_emissivity,
    )
    from pynbodyext.kernels.accretion import black_hole_accretion as black_hole_accretion
    from pynbodyext.kernels.bars import bar_structure as bar_structure
    from pynbodyext.kernels.clump_catalogue import grid_clump_catalogue as grid_clump_catalogue
    from pynbodyext.kernels.dynamics import epicyclic_frequency as epicyclic_frequency
    from pynbodyext.kernels.filament_matching import match_filaments as match_filaments
    from pynbodyext.kernels.filaments import (
        filament_distance as filament_distance,
        filament_frame as filament_frame,
        filament_graph as filament_graph,
    )
    from pynbodyext.kernels.frequencies import naff as naff
    from pynbodyext.kernels.grid_rays import (
        grid_ray as grid_ray,
        off_axis_projection as off_axis_projection,
        ray_transfer as ray_transfer,
    )
    from pynbodyext.kernels.grids import sample_grid as sample_grid
    from pynbodyext.kernels.jeans import jeans_scales as jeans_scales
    from pynbodyext.kernels.leaf_grid import (
        leaf_deposit as leaf_deposit,
        leaf_gradient as leaf_gradient,
        leaf_ray as leaf_ray,
        leaf_sample as leaf_sample,
    )
    from pynbodyext.kernels.lensing import (
        lensing_geometry as lensing_geometry,
        lensing_map as lensing_map,
        lensing_profile as lensing_profile,
    )
    from pynbodyext.kernels.ppv import position_velocity as position_velocity, ppv_spectrum as ppv_spectrum
    from pynbodyext.kernels.streamlines import streamline as streamline
    from pynbodyext.kernels.surfaces import (
        ClumpTree as ClumpTree,
        clump_tree as clump_tree,
        grid_clumps as grid_clumps,
        iso_surface as iso_surface,
        surface_mass_flux as surface_mass_flux,
        surface_volume_flux as surface_volume_flux,
        triangular_surface as triangular_surface,
    )
    from pynbodyext.kernels.vectors import spin_angle_deg as spin_angle_deg
    from pynbodyext.products.arepo import (
        ArepoSnapshot as ArepoSnapshot,
        inspect_arepo as inspect_arepo,
        iter_arepo_particles as iter_arepo_particles,
    )
    from pynbodyext.products.field_products import (
        read_fields as read_fields,
        sky_coordinates as sky_coordinates,
        write_fields as write_fields,
    )
    from pynbodyext.products.grid import (
        iter_product_chunks as iter_product_chunks,
        read_product as read_product,
        reduce_product as reduce_product,
        write_fits as write_fits,
        write_product as write_product,
    )
    from pynbodyext.products.ionization import (
        interpolate_ionization as interpolate_ionization,
        ionization_table as ionization_table,
        load_ionization_table as load_ionization_table,
    )
    from pynbodyext.products.particle_chunks import iter_hdf5_particles as iter_hdf5_particles
    from pynbodyext.products.ppv import write_ppv as write_ppv
    from pynbodyext.util.camera import Camera as Camera
    from pynbodyext.util.rays import project_grid as project_grid


def __getattr__(name: str) -> Any:
    """Resolve a public name without importing unrelated implementations."""
    return _lazy_export(globals(), _PROPERTIES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _PROPERTIES.keys())


# The trusted lazy routes come from the type imports above.
__all__ = list(_PROPERTIES)
