# Scientific measurements

[中文](README.zh-CN.md) · [Package map](../README.md) · [Maintenance](AGENTS.md) · [Bin migration guide](../calculate/bins/MIGRATION.md)

Import public names from [`pynbodyext.properties`](__init__.py). A property
reads particles in the selected frame. A postprocessor takes a measured value
through `source=`. For example, to return both the inertia tensor and its
principal axes, start with a centred snapshot `sim` with position and mass units.

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import InertiaTensor, PrincipalAxes

tensor = InertiaTensor()
shape = Pipeline({"tensor": tensor, "frame": PrincipalAxes(source=tensor)})
result = shape.run(sim.star)
moments, axes = result.value["frame"]
```

`moments` is in ascending order. Column `axes[:, i]` belongs to `moments[i]`.
Repeated moments leave the directions in their shared subspace ambiguous.

The public names above load their implementations on demand. You can also
import the same classes directly from their source modules.

```python
from pynbodyext.extensions.properties.inertia import InertiaTensor
from pynbodyext.extensions.postprocessors.inertia import PrincipalAxes
```

Browse [particle measurements](../extensions/properties/) and
[single-source postprocessors](../extensions/postprocessors/) by the data
they receive. Import new standalone calculators from their defining modules.
The [extension guide](../extensions/README.md) explains when a host discovers
a named operation automatically.

For per-cell values or operations on a measured profile, see
[bin queries and postprocessing](../calculate/bins/README.md). The tables
below group the historical import paths by analysis task. Follow the
re-exports in each linked module to find the implementation.

[Particle measurements and dynamics](#particle-measurements-and-dynamics) ·
[Gas, stars and feedback](#gas-stars-and-feedback) ·
[Catalogues and populations](#catalogues-and-populations) ·
[Histories and events](#histories-and-events) ·
[Projected measurements and spectra](#projected-measurements-and-spectra) ·
[Spatial fields and structures](#spatial-fields-and-structures) ·
[Statistics and data products](#statistics-and-data-products)

## Particle measurements and dynamics

[Frames, units and binding](../../docs/galaxy_diagnostics.md) · [Disc dynamics and field analysis](../../docs/fields_and_dynamics.md)

`KappaRot` divides the rotational energy sum by total kinetic energy.
`KappaRotMean` gives each particle equal weight. Both compare `vcxy²` and `ke`
in the same units. `SurfaceDensity` uses position units for bare limits and
converts them to the units of `rxy` for the strict annular cut. These three
recipes now use signature version 1. Remeasure older results if the fields
used different unit scales.

Single `Sightline` measurements and finite SPH cameras clip both ends of each
ray using the same spline integral. `Sightline` uses signature version 1 so a
small kernel near the far end of a long ray is remeasured on the next run.

`DehnenBar` measures particles inside a window. Saved annular Fourier profiles alone cannot recover this estimate and its uncertainties.

| Import module | Measurement | Public names |
| --- | --- | --- |
| [base.py](base.py) | Totals, enclosed fractions and densities | `ParamSum`, `ParamContain`, `VolumeDensity`, `SurfaceDensity`, `RadiusAtSurfaceDensity`, `PropertyBase` |
| [generic.py](generic.py) | Centres, angular momentum, rotational support and virial radius | `CenPos`, `CenVel`, `AngMomVec`, `SpinParam`, `VirialRadius`, `KappaRot`, `KappaRotMean` |
| [inertia.py](structure/inertia.py) | Rotational inertia about the current origin and its principal frame | `InertiaTensor`, `PrincipalAxes` |
| [shape.py](structure/shape.py) | Ellipsoidal shell shapes and co-rotating kinetic energy fraction | `EllipsoidProfile`, `KappaCo` |
| [spin.py](structure/spin.py) | Component misalignment, counter-rotating mass fractions and radial profiles | `SpinProfile`, `spin_angle_deg` |
| [dynamics.py](structure/dynamics.py) | Rotation curves, epicyclic frequencies, disc stability and velocity anisotropy | `RotationCurve`, `epicyclic_frequency`, `ToomreQ`, `VelocityAnisotropy` |
| [bars.py](structure/bars.py) | Annular Fourier modes and coherent bar structure | `FourierModes`, `BarStructure`, `bar_structure` |
| [bar_pattern_speed.py](bar_pattern_speed.py) | Windowed bar angle and pattern speed from particles, with errors and correlation | `DehnenBar`, `DehnenResult` |
| [binding.py](structure/binding.py) | Potential, kinetic, gas internal and total energy of an isolated selection | `SelfBinding` |
| [unbinding.py](structure/unbinding.py) | Iterative removal of unbound particles | `IterativeUnbinding` |

## Gas, stars and feedback

[Star formation and winds](../../docs/formation_and_feedback.md) · [Gas dynamics and resolution](../../docs/gas_dynamics.md)

`RadialMassFlux` uses the current frame with negative inflow and positive outflow. `RadialTransport` returns mass, metal mass and kinetic energy flux by shell and temperature interval.

To reuse a radial grid, pass a list or a one-dimensional numeric array to
`RadialTransport` or `CGMProfile`. The recipe retains the boundaries and
temperature cuts, including units, even if you edit the input array later.
`PlanarTransport` does the same for heights. Gas intervals exclude the upper
edge. `StarFormationHistory` retains time bins, recent windows and radial bins,
and includes the final edge in each histogram. A calculator supplied as a
boundary still runs on the current input.

| Import module | Measurement | Public names |
| --- | --- | --- |
| [species.py](gas/species.py) | Gas composition, electrons and cooling terms | `GasSpecies`, `GasSpeciesField` |
| [cgm.py](gas/cgm.py) | Phase mass and volume fractions, entropy proxy, cooling time and emission | `CGMProfile` |
| [directional.py](gas/directional.py) | Direction-dependent circumgalactic gas profiles | `DirectionalCGM` |
| [flows.py](gas/flows.py) | Signed shell flux, transport by phase, disc winds and mass loading | `RadialMassFlux`, `RadialTransport`, `PlanarTransport`, `MassLoading` |
| [winds.py](gas/winds.py) | Wind speed percentiles and momentum flux | `WindProfile` |
| [star_formation.py](gas/star_formation.py) | Formation history, recent rates and gas and star formation surface densities | `StarFormationHistory`, `StarFormationRate`, `StarFormationLaw` |
| [abundance.py](stellar/abundance.py) | Element masses, number ratios, relative abundances and gradients | `AbundanceProfile` |
| [chemistry.py](stellar/chemistry.py) | Metal budgets, abundance gradients and stellar ages | `ChemicalEvolution` |
| [accretion.py](accretion.py) | Black hole accretion, Eddington ratios and feedback power | `BlackHoleAccretion`, `black_hole_accretion` |
| [equilibrium.py](gas/equilibrium.py) | Baryon retention, hydrostatic mass and cooling | `HaloEquilibrium` |
| [freefall.py](gas/freefall.py) | Free-fall and cooling times | `FreeFallProfile` |
| [jeans.py](gas/jeans.py) | Jeans scales and resolution | `JeansAnalysis`, `jeans_scales` |
| [magnetism.py](gas/magnetism.py) | Magnetic pressure, plasma β, Alfvén Mach number, disc fields and cosmic rays | `MagneticDiagnostics`, `DiscMagneticField`, `CosmicRayPressure` |
| [turbulence.py](gas/turbulence.py) | Mach numbers, gradients, pressure balance, vorticity and structure functions | `Turbulence`, `FieldGradients`, `LocalGasDynamics`, `VelocityStructureFunction` |
| [shocks.py](gas/shocks.py) | Shock flags, dissipation and directional jump candidates | `ShockDiagnostics`, `DirectionalShocks`, `shock_jumps` |

## Catalogues and populations

[Population comparisons](../../docs/galaxy_populations.md)

Use the same bin edges to draw a sample and summarize the full catalogue.
Keep the columns in the same row order. Both functions include the last
upper edge and exclude masked or nonfinite bin coordinates.

```python
from pynbodyext.properties import conditional_percentiles, stratified_sample

log_mass = [9.2, 9.8, 10.1, 11.0]
sfr = [0.3, 0.7, 1.2, float("nan")]
edges = [9, 10, 11]
sample = stratified_sample(log_mass, edges, per_bin=1, seed=7)
summary = conditional_percentiles(log_mass, sfr, edges, percentiles=[50])
print(sample.indices)                  # Original catalogue rows
print(summary.population, summary.counts)  # [2 2] objects, [2 1] finite SFRs
```

For a new measurement, see the shared [catalogue helpers](_catalogue.py).

Conditional percentiles, stacked profiles and event windows use linear
interpolation at rank `(n - 1) * p / 100` over finite samples. With
`stack_events(..., weight_by="galaxy")`, each galaxy contributes its median
at that offset. For weighted bins and discrete inverse CDF queries, see the
[weighted measurement contract](../../docs/adr/0054-weighted-query-contract.md).

| Import module | Measurement | Public names |
| --- | --- | --- |
| [membership.py](catalogues/membership.py) | Particle membership, low-resolution contamination and tracer parents | `particle_membership`, `zoom_contamination`, `map_tracer_parents`, `ParticleMembership`, `TracerParent`, `ZoomContamination` |
| [crossmatch.py](catalogues/crossmatch.py) | Object links from shared IDs or external tables | `crossmatch_catalogues`, `external_matches`, `CatalogueMatches`, `CataloguePair` |
| [matching.py](catalogues/matching.py) | Stratified sampling and matched controls | `stratified_sample`, `match_controls`, `ControlMatch`, `StratifiedSample` |
| [neighbours.py](catalogues/neighbours.py) | Periodic neighbours, companion mass ratios and isolation | `neighbour_environment`, `NeighbourEnvironment` |
| [environment.py](catalogues/environment.py) | Neighbour density, offsets, satellite ram pressure and orbital environment | `NeighbourDensity`, `neighbour_density`, `CenterOffset`, `SatelliteEnvironment`, `orbit_environment`, `stripping_pressure` |
| [clustering.py](catalogues/clustering.py) | Periodic clustering and red neighbour fractions | `periodic_correlation`, `neighbour_red_fraction`, `NeighbourRedFraction`, `PeriodicCorrelation` |
| [population.py](catalogues/population.py) | Mass functions, quantiles, main-sequence offsets, quenched fractions and stacked profiles | `mass_function`, `conditional_percentiles`, `star_forming_sequence`, `stack_profiles`, `ConditionalPercentiles`, `MassFunction`, `ProfileStack`, `StarFormingSequence` |
| [alignment.py](catalogues/alignment.py) | Alignment across objects and epochs, grouped statistics and errors | `align_results`, `stack_results`, `AlignedResults`, `ResultStack` |

## Histories and events

[Gas and galaxy histories](../../docs/gas_and_histories.md)

| Import module | Measurement | Public names |
| --- | --- | --- |
| [assembly.py](histories/assembly.py) | Main-branch mass assembly, first infall and thermal history before infall | `assembly_history`, `first_infall`, `AssemblyHistory`, `FirstCrossing`, `InfallHistory` |
| [evolution.py](histories/evolution.py) | Spin flips along a main branch with gaps retained | `spin_flips`, `SpinChange` |
| [trajectories.py](histories/trajectories.py) | Particle tracks, ejection and return intervals | `ParticleSample`, `particle_trajectories`, `ParticleTrajectories`, `RecyclingEvent` |
| [track_environment.py](histories/track_environment.py) | Ambient fields along tracks, phase residence and integrated ram pressure | `trajectory_environment`, `phase_residence`, `TrajectoryEnvironment` |
| [events.py](histories/events.py) | Threshold crossings and changes across mergers | `threshold_crossings`, `merger_changes`, `EvolutionEvent` |
| [windows.py](histories/windows.py) | Event windows, stacking, quenching and rejuvenation | `event_windows`, `stack_events`, `quenching_events`, `EventStack`, `EventWindow` |

## Projected measurements and spectra

[Environments and spectra](../../docs/environments_and_spectra.md) · [Simulation measurements](../../docs/simulation_measurements.md)

| Import module | Measurement | Public names |
| --- | --- | --- |
| [photometry.py](stellar/photometry.py) | Multiband light radii, colours and isophotal regions | `StellarPhotometry`, `isophote_shape` |
| [kinematics.py](observing/kinematics.py) | Line-of-sight velocities, dispersion, aperture rotation support and position angles | `ProjectedKinematics`, `combine_kinematics` |
| [observables.py](observing/observables.py) | Intrinsic X-ray surface brightness and thermal and kinetic SZ signals | `GasProjection`, `gas_projection_image` |
| [apertures.py](observing/apertures.py) | X-ray and SZ aperture integrals, peaks and centroid shifts | `GasAperture`, `gas_aperture` |
| [observation.py](observing/observation.py) | Survey geometry, X-ray flux, absorption path and volume | `observation_geometry`, `XRayObservation`, `absorption_path`, `survey_volume`, `xray_observation` |
| [lensing.py](observing/lensing.py) | Weak lensing convergence and excess surface density | `lensing_geometry`, `LensingMap`, `LensingProfile`, `lensing_map`, `lensing_profile` |
| [xray.py](observing/xray.py) | Plasma tables, energy and photon emissivities, band luminosities and hardness ratios | `XRayBands`, `apec_band_table`, `xray_band_table`, `xray_emissivity` |
| [spectroscopy.py](observing/spectroscopy.py) | Spectroscopic-like temperatures and radiation-weighted velocity moments | `SpectroscopicTemperature` |
| [columns.py](observing/columns.py) | Element and ion columns and area coverage | `ColumnDensity`, `CoveringFraction`, `covering_fraction` |
| [sightlines.py](observing/sightlines.py) | Columns, velocity distributions, dispersion and rotation measures | `Sightline` |
| [absorption.py](observing/absorption.py) | Absorption lines and column density distributions | `absorption_line`, `SightlineAbsorption`, `sightline_absorption`, `column_density_distribution` |
| [line_profiles.py](observing/line_profiles.py) | Voigt profiles and instrumental broadening | `voigt_spectrum` |
| [ppv.py](observing/ppv.py) | Velocity channels, aperture spectra, position–velocity maps and export | `PPVCube`, `ppv_spectrum`, `position_velocity`, `write_ppv`, `PositionVelocity`, `PPVSpectrum` |

## Spatial fields and structures

[Projected observables, flows and statistics](../../docs/observations_and_flows.md)

For a selected binned image use [`.image.clumps()`](../calculate/bins/README.md) or `calculate.ImageClumps`. `properties.ImageClumps` retains the `source=` and `field=` arguments.

| Import module | Measurement | Public names |
| --- | --- | --- |
| [fields.py](fields.py) | Particle deposition and sampling at arbitrary coordinates | `ParticleDeposit`, `GridSample`, `sample_grid`, `SPHSample` |
| [leaf_grid.py](spatial/leaf_grid.py) | Adaptive leaf grids, deposition, sampling, rays and gradients | `LeafGrid`, `leaf_deposit`, `leaf_sample`, `leaf_ray`, `leaf_gradient` |
| [grid_rays.py](spatial/grid_rays.py) | Cell crossings, finite-depth off-axis projections and transfer | `Camera`, `GridRay`, `OffAxisProjection`, `ray_transfer`, `grid_ray`, `off_axis_projection`, `project_grid` |
| [voronoi.py](voronoi.py) | Portable physical gas sites and scalar fields with on-demand projection | `VoronoiMeasurement` |
| [streamlines.py](spatial/streamlines.py) | Streamlines on grids and SPH particles | `Streamline`, `SPHStreamline`, `streamline` |
| [clumps.py](spatial/clumps.py) | Connected image segments and particle group hierarchies | `ImageClumps`, `segment_image`, `ParticleClumps` |
| [clump_catalogue.py](spatial/clump_catalogue.py) | Physical properties and selection of clumps | `ClumpCatalogue`, `GridClumpCatalogue`, `grid_clump_catalogue` |
| [surfaces.py](spatial/surfaces.py) | Grid clump hierarchies, isosurfaces and fluxes | `GridClumps`, `clump_tree`, `IsoSurface`, `SurfaceFlux`, `ClumpTree`, `grid_clumps`, `iso_surface`, `surface_flux`, `triangular_surface` |
| [surface_transport.py](surface_transport.py) | Multi-field surface statistics, vector integrals and transport | `SurfaceStatistics`, `SurfaceIntegral`, `SurfaceTransport`, `surface_integral`, `surface_statistics`, `surface_transport` |
| [velocity_spectrum.py](velocity_spectrum.py) | Compressive, solenoidal and density-weighted spectra on periodic grids | `velocity_spectrum`, `DensityVelocitySpectrum`, `density_velocity_spectrum` |

## Statistics and data products

[Particle blocks to light cones](../../docs/grids_and_lightcones.md)

| Import module | Measurement | Public names |
| --- | --- | --- |
| [bin_statistics.py](bin_statistics.py) | Co-located extrema and conditional cumulative distributions | `ParticleExtrema`, `ConditionalDistribution`, `conditional_distribution`, `sample_at_extrema` |
| [particle_chunks.py](particle_chunks.py) | Particle chunks and fixed-bin profile reductions | `ChunkedProfile`, `chunked_profile`, `iter_particle_chunks`, `iter_hdf5_particles` |
| [arepo.py](arepo.py) | [Cosmological AREPO snapshot checks and region reads](../../docs/arepo.md) | `ArepoSnapshot`, `inspect_arepo`, `iter_arepo_particles` |
| [products.py](products.py) | Multidimensional chunks, FITS export and power spectra | `write_product`, `read_product`, `iter_product_chunks`, `reduce_product`, `write_fits`, `PowerSpectrum`, `power_spectrum` |
| [field_products.py](field_products.py) | Multi-field HDF5, FITS and sky coordinates | `write_fields`, `read_fields`, `sky_coordinates` |
| [lightcone.py](lightcone.py) | Light cone shells, projections and path coverage | `lightcone_shells`, `lightcone_projection` |
