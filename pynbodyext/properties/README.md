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
below link each public name to its implementation. For work with measured
values, see [catalogues and histories](../analysis/README.md) and
[data products](../products/README.md).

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

| Topic | Implementation | Measurement | Public names |
| --- | --- | --- | --- |
| `base` | [properties/sums.py](../extensions/properties/sums.py) | Total over the current particle selection | `ParamSum` |
| `base` | [properties/base.py](../extensions/properties/base.py) | Enclosed fractions and densities | `ParamContain`, `RadiusAtSurfaceDensity`, `SurfaceDensity`, `VolumeDensity` |
| `base` | [calculate/nodes/properties.py](../calculate/nodes/properties.py) | Particle calculator interface | `PropertyBase` |
| `generic` | [properties/generic.py](../extensions/properties/generic.py) | Centres, angular momentum, rotational support and virial radius | `AngMomVec`, `CenPos`, `CenVel`, `KappaRot`, `KappaRotMean`, `SpinParam`, `VirialRadius` |
| `inertia` | [properties/inertia.py](../extensions/properties/inertia.py) | Rotational inertia about the current origin | `InertiaTensor` |
| `inertia` | [postprocessors/inertia.py](../extensions/postprocessors/inertia.py) | Principal moments and axes from a tensor | `PrincipalAxes` |
| `shape` | [properties/shape.py](../extensions/properties/shape.py) | Ellipsoidal shell shapes and co-rotating kinetic energy fraction | `EllipsoidProfile`, `KappaCo` |
| `spin` | [properties/spin.py](../extensions/properties/spin.py) | Component misalignment and counter-rotating fractions by radius | `SpinProfile` |
| `spin` | [kernels/vectors.py](../kernels/vectors.py) | Angle between angular momentum vectors | `spin_angle_deg` |
| `dynamics` | [properties/dynamics.py](../extensions/properties/dynamics.py) | Rotation curves, disc stability, velocity anisotropy and annular Fourier modes | `FourierModes`, `RotationCurve`, `ToomreQ`, `VelocityAnisotropy` |
| `dynamics` | [kernels/dynamics.py](../kernels/dynamics.py) | Epicyclic frequency from a rotation curve | `epicyclic_frequency` |
| `potential` | [analysis/potential.py](../analysis/potential.py) | Fit, compare and save [potential models](../../docs/orbits.md) | `PotentialModel`, `direct_field`, `fit_cylindrical_potential`, `fit_potential`, `isochrone_potential`, `particle_field` |
| `potential` | [analysis/adaptive.py](../analysis/adaptive.py) | Select expansions by regional force and torque errors | `fit_adaptive_potential`, `potential_targets` |
| `potential` | [analysis/potential_quality.py](../analysis/potential_quality.py) | Assess the field and replay its measured accuracy | `potential_quality`, `replay_quality` |
| `potential` | [properties/potential.py](../extensions/properties/potential.py) | Spherical and cylindrical expansion calculators | `AdaptiveExpansion`, `CylindricalExpansion`, `PotentialExpansion` |
| `torque` | [properties/torque.py](../extensions/properties/torque.py) | [Torque measurements](../../docs/torque.md) and source–target exchange | `GravitationalTorque`, `TorqueMatrix` |
| `torque` | [analysis/torque.py](../analysis/torque.py) | Retain particle forces and reduce them in space | `TorqueResult` |
| `torque` | [postprocessors/torque.py](../extensions/postprocessors/torque.py) | Radial profiles and signed maps | `TorqueMap`, `TorqueProfile` |
| `virial` | [analysis/virial.py](../analysis/virial.py) | Physical second moments and source-resolved tensor budgets | `VirialResult`, `tensor_virial` |
| `gas_virial` | [analysis/gas_virial.py](../analysis/gas_virial.py) | Gas virial terms in a fixed volume | `eulerian_virial` |
| `virial` | [histories/virial.py](../analysis/histories/virial.py) | Time derivatives for cohorts and fixed volumes | `eulerian_history`, `virial_history` |
| `virial` | [properties/virial.py](../extensions/properties/virial.py) | Source-resolved particle tensors and gas stresses | `GasVirial`, `TensorVirial` |
| `virial` | [postprocessors/virial.py](../extensions/postprocessors/virial.py) | Reuse measured forces and integrate boundary terms | `VirialFromTorque`, `VirialSurface`, `virial_surface` |
| `orbits` | [analysis/actions.py](../analysis/actions.py) | Instantaneous [action and angle estimates](../../docs/actions.md) | `ActionAngles`, `orbital_actions` |
| `orbits` | [analysis/focal_scan.py](../analysis/focal_scan.py) | Focal length and action stability on a second time window | `FocalScan`, `scan_focal_lengths` |
| `orbits` | [analysis/action_fit.py](../analysis/action_fit.py) | Generating functions from orbit tracks | `OrbitActionFit`, `fit_orbit_actions` |
| `orbits` | [analysis/guiding.py](../analysis/guiding.py) | Guiding radii and stable circular branches | `GuidingOrbits`, `guiding_centre` |
| `orbits` | [postprocessors/actions.py](../extensions/postprocessors/actions.py) | Action and guiding-centre calculators | `FitOrbitActions`, `GuidingCentre`, `OrbitalActions` |
| `stellar` | [analysis/histories/migration.py](../analysis/histories/migration.py) | [Stellar migration](../../docs/migration.md) across observed epochs | `RadialMigration`, `radial_migration` |
| `stellar` | [analysis/histories/migration_budget.py](../analysis/histories/migration_budget.py) | Migration matrices and two-sided mass budgets | `MigrationInterval`, `MigrationMatrix` |
| `orbits` | [analysis/orbits.py](../analysis/orbits.py) | Static and rigidly rotating test-particle orbits | `OrbitTrack`, `integrate_orbit` |
| `schwarzschild` | [analysis/schwarzschild/starts.py](../analysis/schwarzschild/starts.py) | Observed or systematic orbit launches | `OrbitStarts`, `orbit_starts`, `start_space` |
| `schwarzschild` | [analysis/schwarzschild/library.py](../analysis/schwarzschild/library.py) | [Fixed-potential orbit libraries](../../docs/schwarzschild.md) | `OrbitLibrary`, `build_library` |
| `stellar` | [properties/stellar.py](../extensions/properties/stellar.py) | Stellar features in a common gravitational field | `StellarKinematics` |
| `stellar` | [postprocessors/stellar.py](../extensions/postprocessors/stellar.py) | Classify measured stars and [map stellar populations](../../docs/stellar_maps.md) | `StellarDecomposition`, `StellarMaps` |
| `stellar` | [analysis/stellar.py](../analysis/stellar.py) | Inspect labelled stars, probabilities and orbit diagnostics | `StellarComponents`, `StellarFeatures` |
| `stellar` | [analysis/histories/components.py](../analysis/histories/components.py) | Align component budgets and particle identities | `ComponentHistory`, `ComponentTransition`, `compare_components`, `component_history` |
| `orbits` | [postprocessors/orbits.py](../extensions/postprocessors/orbits.py) | Integrate and analyse an upstream field | `OrbitFrequencies`, `OrbitIntegration`, `PotentialQuality`, `PotentialTides` |
| `schwarzschild` | [postprocessors/schwarzschild.py](../extensions/postprocessors/schwarzschild.py) | Reduce an upstream orbit integration | `OrbitOccupations` |
| `frequencies` | [analysis/frequencies.py](../analysis/frequencies.py) | Frequency maps, drift, resonances and candidate families | `FrequencyMap`, `frequency_map` |
| `frequencies` | [kernels/frequencies.py](../kernels/frequencies.py) | Continuous line frequencies, amplitudes and phases | `naff` |
| `bars` | [postprocessors/bars.py](../extensions/postprocessors/bars.py) | Coherent bar structure from measured modes | `BarStructure` |
| `bars` | [kernels/bars.py](../kernels/bars.py) | Bar amplitude, phase and extent from arrays | `bar_structure` |
| `bar_pattern_speed` | [properties/_dehnen_result.py](../extensions/properties/_dehnen_result.py) | Detached pattern speed and uncertainty | `DehnenResult` |
| `bar_pattern_speed` | [properties/bar_pattern_speed.py](../extensions/properties/bar_pattern_speed.py) | Windowed bar angle and pattern speed from particles, with errors and correlation | `DehnenBar` |
| `binding` | [properties/binding.py](../extensions/properties/binding.py) | Energy of an isolated selection and iterative removal of unbound particles | `IterativeUnbinding`, `SelfBinding` |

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

| Topic | Implementation | Measurement | Public names |
| --- | --- | --- | --- |
| `species` | [properties/species.py](../extensions/properties/species.py) | Gas composition, electrons and cooling terms | `GasSpecies` |
| `thermochemistry` | [properties/thermochemistry.py](../extensions/properties/thermochemistry.py) | [Equilibrium ions, hydrogen and shell masses](../../docs/thermochemistry.md) | `HydrogenPartition`, `IonizationEquilibrium`, `SpeciesBudget` |
| `ionization` | [products/ionization.py](../products/ionization.py) | Local and inline equilibrium grids | `interpolate_ionization`, `ionization_table`, `load_ionization_table` |
| `species` | [postprocessors/species.py](../extensions/postprocessors/species.py) | Extract one component of a species measurement | `GasSpeciesField` |
| `cgm` | [properties/cgm.py](../extensions/properties/cgm.py) | Phase mass and volume fractions, entropy proxy, cooling time and emission | `CGMProfile` |
| `directional` | [properties/directional.py](../extensions/properties/directional.py) | Direction-dependent circumgalactic gas profiles | `DirectionalCGM` |
| `flows` | [properties/flows.py](../extensions/properties/flows.py) | Signed shell flux, transport by phase and disc winds | `PlanarTransport`, `RadialMassFlux`, `RadialTransport` |
| `flows` | [postprocessors/flows.py](../extensions/postprocessors/flows.py) | Mass loading from measured fluxes | `MassLoading` |
| `winds` | [properties/winds.py](../extensions/properties/winds.py) | Wind speed percentiles and momentum flux | `WindProfile` |
| `star_formation` | [properties/star_formation.py](../extensions/properties/star_formation.py) | Formation history, recent rates and gas and star formation surface densities | `StarFormationHistory`, `StarFormationLaw`, `StarFormationRate` |
| `abundance` | [properties/abundance.py](../extensions/properties/abundance.py) | Element masses, number ratios, relative abundances and gradients | `AbundanceProfile` |
| `chemistry` | [properties/chemistry.py](../extensions/properties/chemistry.py) | Metal budgets, abundance gradients and stellar ages | `ChemicalEvolution` |
| `accretion` | [properties/accretion.py](../extensions/properties/accretion.py) | Black hole accretion, Eddington ratios and feedback power | `BlackHoleAccretion` |
| `accretion` | [kernels/accretion.py](../kernels/accretion.py) | Black hole luminosities and feedback decisions from arrays | `black_hole_accretion` |
| `equilibrium` | [properties/equilibrium.py](../extensions/properties/equilibrium.py) | Baryon retention, hydrostatic mass and cooling | `HaloEquilibrium` |
| `freefall` | [properties/freefall.py](../extensions/properties/freefall.py) | Free-fall and cooling times | `FreeFallProfile` |
| `jeans` | [properties/jeans.py](../extensions/properties/jeans.py) | Resolve gravitational collapse in a particle sample | `JeansAnalysis` |
| `jeans` | [kernels/jeans.py](../kernels/jeans.py) | Jeans scales | `jeans_scales` |
| `magnetism` | [properties/magnetism.py](../extensions/properties/magnetism.py) | Magnetic pressure, plasma β, Alfvén Mach number, disc fields and cosmic rays | `CosmicRayPressure`, `DiscMagneticField`, `MagneticDiagnostics` |
| `turbulence` | [properties/turbulence.py](../extensions/properties/turbulence.py) | Mach numbers, gradients, pressure balance, vorticity and structure functions | `FieldGradients`, `LocalGasDynamics`, `Turbulence`, `VelocityStructureFunction` |
| `shocks` | [properties/shocks.py](../extensions/properties/shocks.py) | Shock flags, dissipation and directional jump candidates | `DirectionalShocks`, `ShockDiagnostics`, `shock_jumps` |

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

For a new measurement, see the shared [catalogue helpers](../kernels/catalogue_groups.py).

Conditional percentiles, stacked profiles and event windows use linear
interpolation at rank `(n - 1) * p / 100` over finite samples. With
`stack_events(..., weight_by="galaxy")`, each galaxy contributes its median
at that offset. For weighted bins and discrete inverse CDF queries, see the
[weighted measurement contract](../../docs/adr/0054-weighted-query-contract.md).

| Topic | Implementation | Measurement | Public names |
| --- | --- | --- | --- |
| `membership` | [analysis/catalogues/membership.py](../analysis/catalogues/membership.py) | Particle membership, low-resolution contamination and tracer parents | `ParticleMembership`, `TracerParent`, `ZoomContamination`, `map_tracer_parents`, `particle_membership`, `zoom_contamination` |
| `crossmatch` | [analysis/catalogues/crossmatch.py](../analysis/catalogues/crossmatch.py) | Object links from shared IDs or external tables | `CatalogueMatches`, `CataloguePair`, `crossmatch_catalogues`, `external_matches` |
| `matching` | [analysis/catalogues/matching.py](../analysis/catalogues/matching.py) | Stratified sampling and matched controls | `ControlMatch`, `StratifiedSample`, `match_controls`, `stratified_sample` |
| `neighbours` | [analysis/catalogues/neighbours.py](../analysis/catalogues/neighbours.py) | Periodic neighbours, companion mass ratios and isolation | `NeighbourEnvironment`, `neighbour_environment` |
| `environment` | [properties/environment.py](../extensions/properties/environment.py) | Neighbour density, centre offsets and satellite ram pressure | `CenterOffset`, `NeighbourDensity`, `SatelliteEnvironment` |
| `environment` | [analysis/catalogues/environment.py](../analysis/catalogues/environment.py) | Catalogue densities, stripping and orbital environment | `neighbour_density`, `orbit_environment`, `stripping_pressure` |
| `clustering` | [analysis/catalogues/clustering.py](../analysis/catalogues/clustering.py) | Periodic clustering and red neighbour fractions | `NeighbourRedFraction`, `PeriodicCorrelation`, `neighbour_red_fraction`, `periodic_correlation` |
| `population` | [analysis/catalogues/population.py](../analysis/catalogues/population.py) | Mass functions, quantiles, main-sequence offsets, quenched fractions and stacked profiles | `ConditionalPercentiles`, `MassFunction`, `ProfileStack`, `StarFormingSequence`, `conditional_percentiles`, `mass_function`, `stack_profiles`, `star_forming_sequence` |
| `alignment` | [analysis/catalogues/alignment.py](../analysis/catalogues/alignment.py) | Alignment across objects and epochs, grouped statistics and errors | `AlignedResults`, `ResultStack`, `align_results`, `stack_results` |

## Histories and events

[Gas and galaxy histories](../../docs/gas_and_histories.md)

| Topic | Implementation | Measurement | Public names |
| --- | --- | --- | --- |
| `assembly` | [analysis/histories/assembly.py](../analysis/histories/assembly.py) | Main-branch mass assembly, first infall and thermal history before infall | `AssemblyHistory`, `FirstCrossing`, `InfallHistory`, `assembly_history`, `first_infall` |
| `splashback` | [analysis/histories/splashback.py](../analysis/histories/splashback.py) | First orbital passages and particle populations | `SplashbackEvents`, `splashback_events` |
| `halo_boundary` | [analysis/histories/halo_boundary.py](../analysis/histories/halo_boundary.py) | First-apocentre percentiles, angular cells and recent growth | `SplashbackRadius`, `splashback_radius` |
| `evolution` | [analysis/histories/evolution.py](../analysis/histories/evolution.py) | Spin flips along a main branch with gaps retained | `SpinChange`, `spin_flips` |
| `trajectories` | [properties/trajectories.py](../extensions/properties/trajectories.py) | Sample tracked particle IDs in one snapshot | `ParticleSample` |
| `phase_space` | [properties/phase_space.py](../extensions/properties/phase_space.py) | Estimate [six-dimensional mass density](../../docs/phase_space.md) | `PhaseSpaceDensity` |
| `phase_space` | [postprocessors/phase_space.py](../extensions/postprocessors/phase_space.py) | Reduce a density estimate to mass and volume curves | `PhaseSpaceDistribution` |
| `phase_space` | [analysis/phase_space.py](../analysis/phase_space.py) | Measure source particles, independent probes or excess mass | `PhaseSpaceCurve`, `PhaseSpaceEstimate`, `phase_space_density`, `phase_space_distribution` |
| `phase_space` | [analysis/histories/phase_space.py](../analysis/histories/phase_space.py) | Compare tracked populations on a shared density grid | `MixingHistory`, `PhaseSpaceMixing` |
| `trajectories` | [analysis/histories/trajectories.py](../analysis/histories/trajectories.py) | Particle tracks, ejection and return intervals | `ParticleTrajectories`, `RecyclingEvent`, `particle_trajectories` |
| `angular_momentum` | [analysis/histories/angular_momentum.py](../analysis/histories/angular_momentum.py) | Fixed-ID and control-volume angular momentum budgets | `AngularMomentumBudget`, `angular_momentum_budget` |
| `filaments` | [analysis/histories/filaments.py](../analysis/histories/filaments.py) | Compare a reference branch across measured epochs | `filament_history` |
| `track_environment` | [analysis/histories/track_environment.py](../analysis/histories/track_environment.py) | Ambient fields along tracks, phase residence and integrated ram pressure | `TrajectoryEnvironment`, `phase_residence`, `trajectory_environment` |
| `events` | [analysis/histories/events.py](../analysis/histories/events.py) | Threshold crossings and changes across mergers | `EvolutionEvent`, `merger_changes`, `threshold_crossings` |
| `windows` | [analysis/histories/windows.py](../analysis/histories/windows.py) | Event windows, stacking, quenching and rejuvenation | `EventStack`, `EventWindow`, `event_windows`, `quenching_events`, `stack_events` |

## Projected measurements and spectra

[Environments and spectra](../../docs/environments_and_spectra.md) · [Simulation measurements](../../docs/simulation_measurements.md)

| Topic | Implementation | Measurement | Public names |
| --- | --- | --- | --- |
| `photometry` | [properties/photometry.py](../extensions/properties/photometry.py) | Stellar luminosities and magnitudes | `StellarPhotometry` |
| `photometry` | [analysis/photometry.py](../analysis/photometry.py) | Shape of an image isophote | `isophote_shape` |
| `kinematics` | [properties/kinematics.py](../extensions/properties/kinematics.py) | Projected velocity moments | `ProjectedKinematics` |
| `kinematics` | [analysis/kinematics.py](../analysis/kinematics.py) | Mix velocity moments over pixels or apertures | `combine_kinematics` |
| `observables` | [properties/observables.py](../extensions/properties/observables.py) | Intrinsic X-ray surface brightness and thermal and kinetic SZ signals | `GasProjection`, `gas_projection_image` |
| `apertures` | [postprocessors/apertures.py](../extensions/postprocessors/apertures.py) | X-ray and SZ aperture integrals, peaks and centroid shifts | `GasAperture`, `gas_aperture` |
| `observation` | [postprocessors/observation.py](../extensions/postprocessors/observation.py) | Survey geometry, X-ray flux, absorption path and volume | `XRayObservation`, `absorption_path`, `observation_geometry`, `survey_volume`, `xray_observation` |
| `lensing` | [kernels/lensing.py](../kernels/lensing.py) | Lensing geometry, maps and radial profiles from arrays | `lensing_geometry`, `lensing_map`, `lensing_profile` |
| `lensing` | [postprocessors/lensing.py](../extensions/postprocessors/lensing.py) | Lensing map from an upstream value | `LensingMap` |
| `lensing` | [properties/lensing.py](../extensions/properties/lensing.py) | Projected particle lensing profile | `LensingProfile` |
| `xray` | [properties/xray.py](../extensions/properties/xray.py) | Plasma tables, energy and photon emissivities, band luminosities and hardness ratios | `XRayBands`, `apec_band_table`, `xray_band_table`, `xray_emissivity` |
| `spectroscopy` | [properties/spectroscopy.py](../extensions/properties/spectroscopy.py) | Spectroscopic-like temperatures and radiation-weighted velocity moments | `SpectroscopicTemperature` |
| `columns` | [properties/columns.py](../extensions/properties/columns.py) | Particle column densities | `ColumnDensity` |
| `columns` | [postprocessors/columns.py](../extensions/postprocessors/columns.py) | Covering fractions from an upstream column map | `CoveringFraction` |
| `columns` | [calculate/bins/gas_maps.py](../calculate/bins/gas_maps.py) | Threshold area fractions in annuli or sectors | `covering_fraction` |
| `sightlines` | [properties/sightlines.py](../extensions/properties/sightlines.py) | Columns, velocity distributions, dispersion and rotation measures | `Sightline` |
| `absorption` | [postprocessors/absorption.py](../extensions/postprocessors/absorption.py) | Absorption lines and column density distributions | `SightlineAbsorption`, `absorption_line`, `column_density_distribution`, `sightline_absorption` |
| `line_profiles` | [analysis/line_profiles.py](../analysis/line_profiles.py) | Voigt profiles and instrumental broadening | `voigt_spectrum` |
| `ppv` | [properties/ppv.py](../extensions/properties/ppv.py) | Position-position-velocity cube | `PPVCube` |
| `ppv` | [kernels/ppv.py](../kernels/ppv.py) | Array reductions on measured PPV cubes | `position_velocity`, `ppv_spectrum` |
| `ppv` | [posts/ppv.py](../extensions/posts/ppv.py) | Integrated spectrum and position-velocity diagram | `PositionVelocity`, `PPVSpectrum` |
| `ppv` | [products/ppv.py](../products/ppv.py) | HDF5 cube export | `write_ppv` |

## Spatial fields and structures

[Projected observables, flows and statistics](../../docs/observations_and_flows.md) · [Cosmic web and tidal anisotropy](../../docs/cosmic_web.md)

For a selected binned image use [`.image.clumps()`](../calculate/bins/README.md) or `calculate.ImageClumps`. `properties.ImageClumps` retains the `source=` and `field=` arguments.

| Topic | Implementation | Measurement | Public names |
| --- | --- | --- | --- |
| `fields` | [properties/fields.py](../extensions/properties/fields.py) | Deposit particle fields and sample SPH fields | `ParticleDeposit`, `SPHSample` |
| `fields` | [postprocessors/fields.py](../extensions/postprocessors/fields.py) | Sample an upstream grid | `GridSample` |
| `cosmic_web` | [postprocessors/cosmic_web.py](../extensions/postprocessors/cosmic_web.py) | Gravitational and velocity environments on full periodic grids | `TidalAnisotropy`, `TWeb`, `VWeb`, `t_web`, `tidal_anisotropy`, `v_web` |
| `fields` | [kernels/grids.py](../kernels/grids.py) | Interpolate an array on a grid | `sample_grid` |
| `leaf_grid` | [properties/leaf_grid.py](../extensions/properties/leaf_grid.py) | Construct an adaptive leaf grid | `LeafGrid` |
| `leaf_grid` | [kernels/leaf_grid.py](../kernels/leaf_grid.py) | Leaf deposition, gradients, sampling and rays | `leaf_deposit`, `leaf_gradient`, `leaf_ray`, `leaf_sample` |
| `grid_rays` | [util/camera.py](../util/camera.py) | Viewing geometry | `Camera` |
| `grid_rays` | [postprocessors/grid_rays.py](../extensions/postprocessors/grid_rays.py) | Process rays or off-axis projections from upstream grids | `GridRay`, `OffAxisProjection` |
| `grid_rays` | [kernels/grid_rays.py](../kernels/grid_rays.py) | Ray transfer and projections from grid arrays | `grid_ray`, `off_axis_projection`, `ray_transfer` |
| `grid_rays` | [util/rays.py](../util/rays.py) | Project grid fields along rays | `project_grid` |
| `voronoi` | [properties/voronoi.py](../extensions/properties/voronoi.py) | Portable physical gas sites and scalar fields with on-demand projection | `VoronoiMeasurement` |
| `streamlines` | [postprocessors/streamlines.py](../extensions/postprocessors/streamlines.py) | Follow a measured vector field | `Streamline` |
| `streamlines` | [properties/streamlines.py](../extensions/properties/streamlines.py) | Follow an SPH vector field | `SPHStreamline` |
| `streamlines` | [kernels/streamlines.py](../kernels/streamlines.py) | Integrate a streamline from a grid | `streamline` |
| `clumps` | [postprocessors/clumps.py](../extensions/postprocessors/clumps.py) | Segment a measured image | `ImageClumps`, `segment_image` |
| `clumps` | [properties/clumps.py](../extensions/properties/clumps.py) | Identify particle clumps | `ParticleClumps` |
| `clump_catalogue` | [properties/clump_catalogue.py](../extensions/properties/clump_catalogue.py) | Measure particle clump properties | `ClumpCatalogue` |
| `clump_catalogue` | [postprocessors/clump_catalogue.py](../extensions/postprocessors/clump_catalogue.py) | Summarize an upstream grid clump measurement | `GridClumpCatalogue` |
| `clump_catalogue` | [kernels/clump_catalogue.py](../kernels/clump_catalogue.py) | Build a catalogue from grid clump arrays | `grid_clump_catalogue` |
| `surfaces` | [postprocessors/surfaces.py](../extensions/postprocessors/surfaces.py) | Find clumps, isosurfaces and fluxes in an upstream field | `GridClumps`, `IsoSurface`, `SurfaceMassFlux`, `SurfaceVolumeFlux` |
| `surfaces` | [kernels/surfaces.py](../kernels/surfaces.py) | Clump trees, triangulated surfaces and fluxes from arrays | `ClumpTree`, `clump_tree`, `grid_clumps`, `iso_surface`, `surface_mass_flux`, `surface_volume_flux`, `triangular_surface` |
| `surface_transport` | [postprocessors/surface_transport.py](../extensions/postprocessors/surface_transport.py) | Multi-field surface statistics, vector integrals and transport | `AngularMomentumFlux`, `SurfaceIntegral`, `SurfaceStatistics`, `SurfaceTransport`, `angular_momentum_flux`, `surface_integral`, `surface_statistics`, `surface_transport` |
| `filaments` | [postprocessors/filaments.py](../extensions/postprocessors/filaments.py) | [Filament extraction](../../docs/filaments.md) from spatial grids and maps | `FilamentSkeleton`, `filament_skeleton` |
| `filaments` | [kernels/filaments.py](../kernels/filaments.py) | Branch geometry, transported frames and distances | `filament_distance`, `filament_frame`, `filament_graph` |
| `filament_matching` | [kernels/filament_matching.py](../kernels/filament_matching.py) | Compare tracers by bidirectional arc coverage | `match_filaments` |
| `filament_profiles` | [postprocessors/filament_profiles.py](../extensions/postprocessors/filament_profiles.py) | Line mass, width and field profiles along a branch | `FilamentProfile`, `filament_profile` |
| `filament_transport` | [postprocessors/filament_transport.py](../extensions/postprocessors/filament_transport.py) | Oriented disk and lateral fluxes | `FilamentTransport`, `filament_transport` |
| `velocity_spectrum` | [postprocessors/velocity_spectrum.py](../extensions/postprocessors/velocity_spectrum.py) | Compressive, solenoidal and density-weighted spectra on periodic grids | `DensityVelocitySpectrum`, `density_velocity_spectrum`, `velocity_spectrum` |

## Statistics and data products

[Particle blocks to light cones](../../docs/grids_and_lightcones.md)

| Topic | Implementation | Measurement | Public names |
| --- | --- | --- | --- |
| `bin_statistics` | [properties/bin_statistics.py](../extensions/properties/bin_statistics.py) | Particle values at extrema | `ParticleExtrema`, `sample_at_extrema` |
| `bin_statistics` | [postprocessors/conditional.py](../extensions/postprocessors/conditional.py) | Conditional distributions from an upstream result | `ConditionalDistribution` |
| `bin_statistics` | [calculate/bins/conditional.py](../calculate/bins/conditional.py) | Conditional distributions from binned values | `conditional_distribution` |
| `particle_chunks` | [properties/particle_chunks.py](../extensions/properties/particle_chunks.py) | Stream particle chunks into a fixed profile | `ChunkedProfile`, `chunked_profile`, `iter_particle_chunks` |
| `particle_chunks` | [products/particle_chunks.py](../products/particle_chunks.py) | Read selected particle fields in HDF5 chunks | `iter_hdf5_particles` |
| `arepo` | [products/arepo.py](../products/arepo.py) | [Cosmological AREPO snapshot checks and region reads](../../docs/arepo.md) | `ArepoSnapshot`, `inspect_arepo`, `iter_arepo_particles` |
| `products` | [products/grid.py](../products/grid.py) | Grid and cube I/O, chunk iteration and reductions | `iter_product_chunks`, `read_product`, `reduce_product`, `write_fits`, `write_product` |
| `products` | [postprocessors/products.py](../extensions/postprocessors/products.py) | Isotropic spatial power spectra | `PowerSpectrum`, `power_spectrum` |
| `field_products` | [products/field_products.py](../products/field_products.py) | Multi-field HDF5, FITS and sky coordinates | `read_fields`, `sky_coordinates`, `write_fields` |
| `lightcone` | [analysis/lightcone.py](../analysis/lightcone.py) | Light cone shells, projections and path coverage | `lightcone_projection`, `lightcone_shells` |
