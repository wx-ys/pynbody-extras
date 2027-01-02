# Choosing between property calculators, bin queries and postprocessors

[Bin guide](README.md) · [Property guide](../../properties/README.md) · [Calculator contracts](../REFERENCE.md)

Choose an entry point based on the data your analysis needs. The word
`Profile` describes a scientific result. Its data dependencies determine the host.

- For one scalar per cell, use `grid[key]`. Configure queries with `plan.queries` or `grid.queries`.
  Related columns on the same grid can share a measurement. `queries.names()` filters candidates
  by geometry. Check that the required particle fields are present in your snapshot.
- To process a measured curve or image, start with `field.profile` or `field.image`.
  Start at the grid for operations that require several columns, such as `grid.profile.spin_angle()`
  and `grid.kinematics()`. Use `plan.select(*keys)(sim)` to produce a read-only copy of selected
  columns on one grid and reuse it independently of the particles.
- Keep a property calculator when the calculation reselects particles, accepts dynamic physical
  inputs, uses another coordinate system or produces a specialized data product. For example,
  `DehnenBar` recomputes particle fluxes after choosing a window, and `EllipsoidProfile` updates
  membership during iteration.

## Moving a recipe to the shared measurement contract

- Move a filter or transform on an axis to the complete product. Replace `x.filter(stars) @ y` with `(x @ y).filter(stars)`. A coordinate calculator can still have its own reversible scope.
- Use `plan.select(total="mass.sum", custom=calc)` for named columns. A scalar calculator and `per_bin(calc, unit="Msol", empty=0)` can share an evaluation. Choose `grid.queries.apply(calc, empty=0)` to preserve very large integers when NaN would force a lossy cast.
- Select only the CGM moments you need. The hot gas mass with a temperature cut reads temperature and mass. Entropy also needs electron density. A full `CGMProfile` requests the complete product.
- Fixed physical radial membership follows the supplied `r` or `rxy` coordinate. This affects some float32 particles on edges. Direction, velocity, integrated light radii and evolving ellipsoidal membership have their own numerical definitions. Remeasure changed recipes from the original particles and keep previously pinned results separate. See [ADR-081](../../../docs/adr/0081-composable-grid-measurements.md).

## Three common workflows

These examples assume a centred, disc-aligned `sim` with bulk velocity removed. Stars have
masses, positions and velocities. Gas carries dimensionless O and H mass fractions.
Fixed bin edges make the live and recipe paths directly comparable.

### Spin and retrograde mass

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", 0, "10 kpc", 40)
r = rings(sim)
angle = r.star["spin_angle_deg"]
spin = rings.queries.spin(reference=(0, 1, 0))
retro = r.star[spin.retrograde_fraction]
tilt = rings.profile.spin_angle(reference=(0, 1, 0))(sim.star)
```

Spin direction follows the total angular momentum in each bin. Save the three angular
momentum components to recompute the angle against a new reference direction.
The retrograde mass fraction depends on individual particle signs, so choose that
direction at measurement time. Plain arrays use the current frame.

### Abundance gradients

```python
oh = rings.queries.abundance("O", "H", atomic_masses=(16, 1))
curve = r.gas[oh.log_abundance]
fit = curve.profile.abundance_gradient(fit_range_kpc=(1.0, 8.0))
print(fit.gradient_dex_per_kpc, fit.fit_count)
fit_job = rings[oh.log_abundance].profile.abundance_gradient(fit_range_kpc=(1.0, 8.0))
repeat = fit_job(sim.gas)
```

The measurement sums the two weighted mass fractions separately and converts the ratio
to a number ratio using atomic masses. Here `log_abundance` is 12 + log₁₀(O/H) with
explicit integer masses. The defaults for O and H are 15.999 and 1.008.
Supply `solar_ratio` for a solar-relative abundance. With `source_fields`, select
`source_mass` or `source_fraction` by name.

The gradient uses an unweighted fit at physical bin midpoints and returns NaN for fewer
than two valid points in the closed interval. `ChemicalEvolution` weights individual
particle log abundances by mass, which generally gives a different gradient.

### Projected velocity moments

```python
x = Bin1D("x", "-8 kpc", "8 kpc", 64)
y = Bin1D("y", "-8 kpc", "8 kpc", 48)
xy = x @ y
moments = xy.queries.kinematics()
velocity_map = xy[moments.velocity]
velocity = velocity_map(sim.star)
saved = xy.select(*moments.required)(sim.star)
ap = ("1 kpc", "3 kpc")
maps = saved.kinematics(apertures=ap)
direct = xy.kinematics(apertures=ap)(sim.star)
print(maps.apertures["lambda_r"], direct.apertures["v_over_sigma"])
```

`moments.required` includes count, weight, velocity and dispersion. Match the measured
`weight_field`, `band` and `systemic_velocity` when processing saved columns.
You can change `psf`, `bin_num`, apertures, axis ratio and position angle offline.
Mixing pixels accounts for the variance within pixels and between pixel means.

Two distinct contiguous Cartesian axes define the projection plane. Positive velocity
along the remaining axis is receding. Grid data use (x, y) order. Images, the PSF and
`bin_num` use (y, x) order. A rectangular map makes transposition easy to spot.

## Working with earlier archives

Recipe signatures, grid edges, images and archives now distinguish numerical scale factors
such as `1.23455 kpc` and `1.23457 kpc`. Old unit labels that represent the exact value
are unchanged. Reloading cannot recover an already truncated scale factor.
Remeasure affected results using the original units and snapshot, then query with the new
recipe signature. A single velocity or dispersion map also lacks the moments needed to
recombine pixels.

### When to repeat a measurement

- Supply explicit `edges`, `lows` and `highs` in the current coordinate units on every axis.
  For a field in kpc, use `edges=[0, 1.5]`. To convert a range automatically,
  use `Bin1D("r", 0, "1500 pc", 1)`. Check the original units before reusing earlier
  results. If the explicit boundaries had a different scale, correct the recipe
  and repeat the measurement from particles. Archives cannot restore membership.

- Anonymous array weights now have their own archive keys. Recompute if the content or units
  change or if earlier weighted statistics were saved under an unweighted key. Each explicit
  array query scans its weights. A named particle field can simplify repeated queries.
- Recheck results sensitive to large integer edges, very thin rings, single-precision shell
  edges, cold spectral lines or endpoints of recent star formation windows. Shell membership
  and enclosed mass use `r` consistent with the positions. `vcirc` checks physical axis
  names independently of their display aliases.
- Windowed bar measurements retain inertial moments and their covariance. `moments["rotating"]`
  also records rotating-frame quantities to avoid cancellation in near-rigid rotation.
  For rigid rotation with zero pattern speed error, the angle–speed correlation is undefined.
- Statistic plugins use positive integer versions. You can read archived values offline.
  To replay a recipe, supply the original algorithm version. Increment that version when
  changing a formula to prevent reuse of incompatible measurements.

## More queries by geometry

Here `q` is `.queries` on the recipe or grid. Index with the returned query to select a column.
All conditions in a row apply together. The grid dimension determines `Field1D`, `Field2D`
or `Field3D`. Actual axis names, contiguity, particle families and units are checked during
measurement. String lookups, dynamic plugins and replay also require runtime validation.

| Geometry | Example | Requirements |
| --- | --- | --- |
| `r` or `rxy` | `q.photometry("B", "V", magnitudes=True).color["B", "V"]` | Select stars. Colours use the total light in adjacent bands. Supply zero points for linear luminosities. |
| `r` or `rxy` | `q.jeans().jeans_length` | Select gas. Compute each particle's scale before mass averaging. |
| `rxy` | `q.lensing("1e9 Msol kpc^-2").kappa` | Include mass inside the inner edge. The dynamical `"kappa"` is a separate quantity. |
| `rxy` or Cartesian 2D | `q.star_formation(window="100 Myr").sfr` | Recent formed mass uses stellar birth information. Specify `gas_sfr_field` for the instantaneous gas SFR. |
| Contiguous `r` shells | `q.free_fall(boundary="strict").free_fall_time` | Set `include_rightmost=False`. Distinguish enclosed mass at a shell midpoint from paired ratios on gas particles. |
| Contiguous `r` shells | `q.equilibrium(cosmic_baryon_fraction=0.16).pressure_support` | Set `include_rightmost=False`. Supply all gravitating components and the baryon fraction of your simulation. |
| Contiguous `r` shells | `q.cgm(temperature_cuts=(1e5,)).phases[1].mass` | Set `include_rightmost=False`. Select gas. The hotter phase includes the cut temperature. |
| Cartesian 2D | `q.column_density("nH").column_density` | Apply `.covering_fraction(threshold, radial_edges)` to this column. Masks use grid order. |
| Cartesian 2D | `q.gas_projection().compton_y` | Select gas. X-ray maps require emissivity or a coefficient. |
| Cartesian 2D | `q.spectroscopy(min_temperature="1e6 K").dispersion` | Temperature cuts include the lower limit and exclude the upper limit. |
| Contiguous Cartesian grid | `q.deposit("mass", method="cic").density` | Totals support densities. Weighted averages expose the weights. |
| General bins | `q.extrema("rho").sample("vel", component=0)` | The first tied extremum wins. Inspect `valid` and `tie_count`. IDs are read only on request. |
| Measured grid | `grid.conditional("x")` | Defaults to the conditional distribution of `mass.sum`. Save counts to distinguish an empty bin from a zero sum. |

## Property inventory

The tables group the public classes, functions and result types by source module under
`pynbodyext.properties`. The private modules `_gas` and `_neighbourhood` provide input
validation and shared helpers. The `generic` module also exposes `PatternSpeed` for
whole-sample bar speed from inertia moments and their time derivatives.
Existing `PostprocessorBase` operations can still consume specialized products in the same
calculator graph.

### Bin columns and postprocessors

| Module | Public API | Entry point and scope |
| --- | --- | --- |
| [spin](../../extensions/properties/spin.py) | `SpinProfile`, `spin_angle_deg` | `queries.spin` and `.profile.spin_angle`. Use the property for a dynamic reference or global spin. |
| [abundance](../../extensions/properties/abundance.py) | `AbundanceProfile` | `queries.abundance` and `.profile.abundance_gradient`. The property also covers whole-sample budgets. |
| [kinematics](../../extensions/properties/kinematics.py) | `ProjectedKinematics`, `combine_kinematics` | `queries.kinematics` and `.kinematics` share velocity moments, pixel mixing and aperture calculations. |
| [bars](../../extensions/properties/dynamics.py) | `BarStructure`, `FourierModes`, `bar_structure` | `queries.fourier` and `.profile.bar`. The peak-annulus speed and windowed estimate have different definitions. |
| [dynamics](../../extensions/properties/dynamics.py) | `RotationCurve`, `ToomreQ`, `VelocityAnisotropy`, `epicyclic_frequency` | See the [bin guide](README.md) for rotation, anisotropy and three Q measures. Use the property for external rotation curves. |
| [photometry](../../extensions/properties/photometry.py) | `StellarPhotometry`, `isophote_shape` | `queries.photometry` gives magnitudes and colours. `.image.isophote` measures shape. Global light radii require sorting stars. |
| [star_formation](../../extensions/properties/star_formation.py) | `StarFormationHistory`, `StarFormationLaw`, `StarFormationRate` | `queries.star_formation` covers spatial star formation laws. Use the original interface for global rates, birth times and milestones. |
| [jeans](../../extensions/properties/jeans.py) | `JeansAnalysis`, `jeans_scales` | `queries.jeans` gives gas profiles. Keep the original particle diagnostics. |
| [lensing](../../kernels/lensing.py) | `LensingMap`, `LensingProfile`, `lensing_geometry`, `lensing_map`, `lensing_profile` | `queries.lensing` provides profiles. Keep the geometry functions and `LensingMap` for full projected mass maps. |
| [equilibrium](../../extensions/properties/equilibrium.py) | `HaloEquilibrium` | `queries.equilibrium` combines enclosed component masses with gas pressure. Empty gas shells interrupt pressure differences. |
| [cgm](../../extensions/properties/cgm.py) | `CGMProfile` | `queries.cgm` selects columns by temperature phase. The property accepts dynamic gas species dependencies. |
| [freefall](../../extensions/properties/freefall.py) | `FreeFallProfile` | `queries.free_fall` gives shell measurements. The property also supports particle times and dynamic cooling sources. |
| [columns](../../extensions/properties/columns.py) | `ColumnDensity`, `CoveringFraction`, `covering_fraction` | `queries.column_density` and single-column `.covering_fraction` support phases, masks and angular sectors. |
| [observables](../../extensions/properties/observables.py) | `GasProjection`, `gas_projection_image` | `queries.gas_projection` gives scalar maps. Use `.image("compton_y")` on existing projection recipes. |
| [spectroscopy](../../extensions/properties/spectroscopy.py) | `SpectroscopicTemperature` | `queries.spectroscopy` selects temperature and line-of-sight velocity moments with the hot gas cuts. |
| [fields](../../extensions/properties/fields.py) | `GridSample`, `ParticleDeposit`, `SPHSample`, `sample_grid` | `queries.deposit` covers scalar NGP, CIC and SPH. Keep the original interfaces for vector deposition and arbitrary sample positions. |
| [bin_statistics](../../extensions/properties/bin_statistics.py) | `ConditionalDistribution`, `ParticleExtrema`, `conditional_distribution`, `sample_at_extrema` | `queries.extrema` and `.conditional`. Use the original functions for arbitrary group labels and full vector samples. |
| [clumps](../../extensions/postprocessors/clumps.py) | `ImageClumps`, `ParticleClumps`, `segment_image` | `calculate.ImageClumps` is an `ImagePost` accessible via `.image.clumps(...)`. `properties.ImageClumps(source=..., field=...)` adapts earlier recipes. Particle connectivity requires positions. |
| [ppv](../../extensions/properties/ppv.py) | `PositionVelocity`, `PPVCube`, `PPVSpectrum`, `position_velocity`, `ppv_spectrum`, `write_ppv` | Apply `.spectrum()` and `.position_velocity()` after building a velocity cube. Line widths and channel deposition require particles. |
| [xray](../../extensions/properties/xray.py) | `XRayBands`, `xray_band_table` | Calibration tables and band integration remain part of measurement. `.image("soft", field="luminosity")` routes a band to image analysis. |

### Particle measurements and specialized geometries

| Module | Public API | Entry point and scope |
| --- | --- | --- |
| [base](../../extensions/properties/base.py) | `ParamContain`, `ParamSum`, `PropertyBase`, `RadiusAtSurfaceDensity`, `SurfaceDensity`, `VolumeDensity` | Totals, enclosed fractions, density at a radius and inverse radius queries depend on the distribution or a chosen aperture. |
| [generic](../../extensions/properties/generic.py) | `AngMomVec`, `CenPos`, `CenVel`, `KappaRot`, `KappaRotMean`, `SpinParam`, `VirialRadius` | Centring, global angular momentum, virial radius and rotational kinetic energy depend on the sample frame. |
| [bar_pattern_speed](../../extensions/properties/bar_pattern_speed.py) | `DehnenBar`, `DehnenResult` | Reweighting after the bar region is chosen needs individual velocities and fluxes. |
| [shape](../../extensions/properties/shape.py) | `EllipsoidProfile`, `KappaCo` | Global co-rotation energy and iterative ellipsoidal membership. Shell boundaries change at every iteration. |
| [inertia](../../extensions/properties/inertia.py) | `InertiaTensor`, `PrincipalAxes` | Whole-sample tensors and their eigensystems. Principal axes already operate on a measured tensor. |
| [chemistry](../../extensions/properties/chemistry.py) | `ChemicalEvolution` | Joint spatial and age selections with particle log abundances and weighted regression. |
| [magnetism](../../extensions/properties/magnetism.py) | `CosmicRayPressure`, `DiscMagneticField`, `MagneticDiagnostics` | Particle vectors, disc centre and normal determine the magnetic basis. Ring reversals could later use multiple columns. |
| [directional](../../extensions/properties/directional.py) | `DirectionalCGM` | Spherical shells with angular nearest-neighbour cells need solid angle weights and exclusion of the origin. |
| [winds](../../extensions/properties/winds.py) | `WindProfile` | Directions, polar caps, velocity cuts and flux-weighted quantiles produce region and quantile axes. |
| [flows](../../extensions/properties/flows.py) | `MassLoading`, `PlanarTransport`, `RadialMassFlux`, `RadialTransport` | Shell and plane fluxes use phase, direction and velocity cuts. Mass loading already operates on transport results. |
| [species](../../extensions/properties/species.py) | `GasSpecies`, `GasSpeciesField` | Species models yield particle fields. `GasSpeciesField` selects an upstream column. |
| [accretion](../../extensions/properties/accretion.py) | `BlackHoleAccretion`, `black_hole_accretion` | Black hole accretion has specialized inputs and selections. |
| [binding](../../extensions/properties/binding.py) | `SelfBinding` | Individual particle binding energies and gravitational potentials. |
| [unbinding](../../extensions/properties/binding.py) | `IterativeUnbinding` | Each iteration removes unbound members and updates the potential. |
| [environment](../../extensions/properties/environment.py) | `CenterOffset`, `NeighbourDensity`, `SatelliteEnvironment`, `neighbour_density`, `orbit_environment`, `stripping_pressure` | Centres, neighbours, orbits and host environments require spatial searches or multiple objects. |
| [neighbours](../../analysis/catalogues/neighbours.py) | `NeighbourEnvironment`, `neighbour_environment` | Neighbourhood searches depend on individual positions. |
| [clustering](../../analysis/catalogues/clustering.py) | `NeighbourRedFraction`, `PeriodicCorrelation`, `neighbour_red_fraction`, `periodic_correlation` | Neighbour colours and pair statistics with periodic boundaries. |
| [turbulence](../../extensions/properties/turbulence.py) | `FieldGradients`, `LocalGasDynamics`, `Turbulence`, `VelocityStructureFunction` | Local neighbourhoods, gradients and particle-pair structure functions. |
| [shocks](../../extensions/properties/shocks.py) | `DirectionalShocks`, `ShockDiagnostics`, `shock_jumps` | Local jumps and directional samples depend on spatial neighbours. |
| [sightlines](../../extensions/properties/sightlines.py) | `Sightline` | Sampling along a sightline preserves individual particle information. |
| [particle_chunks](../../extensions/properties/particle_chunks.py) | `ChunkedProfile`, `chunked_profile`, `iter_hdf5_particles`, `iter_particle_chunks` | Chunked reads and bounded-memory reductions use a streaming execution path. |
| [leaf_grid](../../extensions/properties/leaf_grid.py) | `LeafGrid`, `leaf_deposit`, `leaf_gradient`, `leaf_ray`, `leaf_sample` | Adaptive leaf topology requires specialized deposition, rays and gradients. |
| [clump_catalogue](../../extensions/properties/clump_catalogue.py) | `ClumpCatalogue`, `GridClumpCatalogue`, `grid_clump_catalogue` | Particle catalogues need original members. Grid clump catalogues already have a dedicated postprocessor. |
| [trajectories](../../extensions/properties/trajectories.py) | `ParticleSample`, `ParticleTrajectories`, `RecyclingEvent`, `particle_trajectories` | ID-based samples link across snapshots to preserve events and trajectories. |
| [membership](../../analysis/catalogues/membership.py) | `ParticleMembership`, `TracerParent`, `ZoomContamination`, `map_tracer_parents`, `particle_membership`, `zoom_contamination` | Particle identities, tracer parents and contamination depend on catalogue entries or particle IDs. |

### Existing products, multiple objects and data interfaces

| Module | Public API | Entry point and scope |
| --- | --- | --- |
| [absorption](../../extensions/postprocessors/absorption.py) | `SightlineAbsorption`, `absorption_line`, `column_density_distribution`, `sightline_absorption` | Line synthesis operates on sampled sightlines using specialized postprocessing. |
| [line_profiles](../../analysis/line_profiles.py) | `voigt_spectrum` | Voigt convolution requires line parameters and a wavelength or velocity axis. |
| [apertures](../../extensions/postprocessors/apertures.py) | `GasAperture`, `gas_aperture` | Dedicated aperture integration operates on gas products. |
| [grid_rays](../../util/camera.py) | `GridRay`, `OffAxisProjection`, `grid_ray`, `off_axis_projection`, `ray_transfer` | Ray tracing and off-axis projection on volume grids need 3D geometry. |
| [streamlines](../../extensions/postprocessors/streamlines.py) | `SPHStreamline`, `Streamline`, `streamline` | Grid integration uses existing fields. SPH paths revisit neighbourhoods. |
| [surfaces](../../extensions/postprocessors/surfaces.py) | `ClumpTree`, `GridClumps`, `IsoSurface`, `SurfaceMassFlux`, `SurfaceVolumeFlux`, `clump_tree`, `grid_clumps`, `iso_surface`, `surface_mass_flux`, `surface_volume_flux`, `triangular_surface` | 3D connectivity, isosurfaces and fluxes require topology and vector fields. |
| [surface_transport](../../extensions/postprocessors/surface_transport.py) | `SurfaceIntegral`, `SurfaceStatistics`, `SurfaceTransport`, `surface_integral`, `surface_statistics`, `surface_transport` | Integrals, statistics and transport on triangular surfaces. |
| [velocity_spectrum](../../extensions/postprocessors/velocity_spectrum.py) | `DensityVelocitySpectrum`, `density_velocity_spectrum`, `velocity_spectrum` | Joint density and velocity spectra require full multicomponent fields. |
| [products](../../products/grid.py) | `PowerSpectrum`, `iter_product_chunks`, `power_spectrum`, `read_product`, `reduce_product`, `write_fits`, `write_product` | Power spectra and product I/O preserve axes and unit metadata. |
| [field_products](../../products/field_products.py) | `read_fields`, `sky_coordinates`, `write_fields` | Persistent field storage and sky-coordinate conversions. |
| [observation](../../extensions/postprocessors/observation.py) | `XRayObservation`, `absorption_path`, `observation_geometry`, `survey_volume`, `xray_observation` | Instrument response on existing products and observation geometry. |
| [lightcone](../../analysis/lightcone.py) | `lightcone_projection`, `lightcone_shells` | Redshift shells and multiplane projections. |
| [population](../../analysis/catalogues/population.py) | `ConditionalPercentiles`, `MassFunction`, `ProfileStack`, `StarFormingSequence`, `conditional_percentiles`, `mass_function`, `stack_profiles`, `star_forming_sequence` | Galaxy statistics, conditional percentiles and profiles stacked across objects. |
| [alignment](../../analysis/catalogues/alignment.py) | `AlignedResults`, `ResultStack`, `align_results`, `stack_results` | Alignment and stacking across results. |
| [assembly](../../analysis/histories/assembly.py) | `AssemblyHistory`, `FirstCrossing`, `InfallHistory`, `assembly_history`, `first_infall` | Merger trees, assembly histories and first crossings. |
| [crossmatch](../../analysis/catalogues/crossmatch.py) | `CatalogueMatches`, `CataloguePair`, `crossmatch_catalogues`, `external_matches` | Cross-matching across catalogues. |
| [matching](../../analysis/catalogues/matching.py) | `ControlMatch`, `StratifiedSample`, `match_controls`, `stratified_sample` | Controls and stratified samples. |
| [events](../../analysis/histories/events.py) | `EvolutionEvent`, `merger_changes`, `threshold_crossings` | Event detection along evolutionary sequences. |
| [evolution](../../analysis/histories/evolution.py) | `SpinChange`, `spin_flips` | Spin changes between epochs. |
| [track_environment](../../analysis/histories/track_environment.py) | `TrajectoryEnvironment`, `phase_residence`, `trajectory_environment` | Environmental exposure and phase residence along trajectories. |
| [windows](../../analysis/histories/windows.py) | `EventStack`, `EventWindow`, `event_windows`, `quenching_events`, `stack_events` | Time windows and stacking around events. |
