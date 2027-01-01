# Gas histories, cloud stability and transport

[中文](gas_dynamics.zh-CN.md) · [Spatial fields and surfaces](fields_and_dynamics.md)

Run the seven blocks in order. This synthetic sample has one gas element per cubic kpc, two stationary stars, and a planar density jump. The examples prescribe several fields independently to test the measurements. They do not model a self-consistent evolving gas.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D, Pipeline

sim = pynbody.new(gas=64, star=2)
sim["iord"] = np.arange(66)
sim["pos"] = SimArray(np.zeros((66, 3)), "kpc")
sim["vel"] = SimArray(np.zeros((66, 3)), "km s^-1")
sim["mass"] = SimArray(np.ones(66), "Msol")
gas = sim.gas
xyz = np.indices((4, 4, 4)).reshape(3, -1).T - 1.5
gas["pos"][:] = xyz
gas["vel"][:] = [10, 0, 0]
rho = np.where(xyz[:, 0] < 0, 3e6, 1e6)
gas["rho"] = SimArray(rho, "Msol kpc^-3")
gas["mass"][:] = rho
gas["temp"] = SimArray(np.full(64, 2e4), "K")
gas["cs"] = SimArray(np.full(64, 10.), "km s^-1")
gas["smooth"] = SimArray(np.ones(64), "kpc")
```

## 1. Physical gas inputs

Start with the species conventions of the simulation. The first argument to `GasSpecies` is the hydrogen mass fraction, as a constant, field name or pair of element table and zero-based column. The example supplies electrons per H nucleus and a cooling coefficient whose positive sign means heating. The specific loss is therefore −Λ nH²/ρ.

```python
gas["xe"] = np.full(64, 0.8)
gas["xHI"] = np.full(64, 0.2)
gas["loss"] = SimArray(np.full(64, -1e-23), "erg cm^3 s^-1")
gas["u"] = SimArray(np.full(64, 150.), "km^2 s^-2")
species = p.GasSpecies(0.75, electron_abundance="xe", hi_fraction="xHI",
                       cooling_field="loss", cooling_basis="nH_squared",
                       positive="heating", thermal_field="u")
state = species(gas)
np.testing.assert_allclose(state["ne"], 0.8 * state["nH"])
cgm = p.CGMProfile([0, 1, 3], electron_field=species.field("ne"),
                   hydrogen_field=species.field("nH"),
                   cooling_time_field=species.field("cooling_time"))
profile = cgm(gas)
```

Use `electron_mass_fraction` for electron rest mass per gas mass. H I, H II and H₂ inputs count fractions of hydrogen nuclei by default. Use `fraction_basis="gas"` for mass fractions of the entire gas. Two H nuclei make one molecule in `nH2`. Unspecified species are omitted. No fields are written back.

Supply `cooling_basis` as `specific`, `volume`, `nH_squared` or `ne_nH` and set `positive` to `cooling` or `heating`. Declare the actual physical units of unlabelled inputs via `density_units`, `cooling_units` or `thermal_units`. A positive output `cooling_rate` means net loss. Nonpositive losses give missing cooling times. A time selector uses the model's thermal energy. A rate selector uses the consumer's thermal field.

Pass selectors directly to the corresponding inputs on `CGMProfile`, `FreeFallProfile`, `HaloEquilibrium`, `ColumnDensity`, `Sightline`, `GasProjection`, `SpectroscopicTemperature` and `XRayBands`. For example, `number_field=species.field("nHI")` measures neutral atoms. Existing physical field names still work. Volume measurements also need physical `rho`. Apply filters or transforms to the entire consumer or pipeline to keep rows aligned.

## 2. Conditions along trajectories

The two frames here repeat a static sample. For simulation data, pass a mapping of snapshot numbers to gas selections or a loader accepting one snapshot number. Use the same positions, velocity frame and ordering of target IDs at each time. Resolve tracer parents with `map_tracer_parents` before stacking when the parent changes. Keep stable tracer IDs as the trajectory keys.

```python
frame = p.ParticleSample(np.asarray(sim.star["iord"]))(sim.star)
tracks = p.particle_trajectories({1: frame, 2: frame})
env = p.trajectory_environment(tracks, {1: gas, 2: gas})
history = p.phase_residence(env, times_gyr={1: 0., 2: 0.1},
                            pressure_threshold="1e-15 dyn cm^-2")
np.testing.assert_allclose(history["residence_time"][:, 1], 0.1)
assert not history["transitions"].any()
```

Inspect `env.present` for the target and `env.reasons` and `env.coverage` for ambient data. SPH coverage is the sum of volume-kernel weights. For Cartesian products use `method="grid"`. With `method="nearest"`, distances and generator IDs imply cell membership only for complete, genuine generator sets with the correct boundaries.

Supply increasing times in Gyr. Each observed adjacent interval gives half its duration to each endpoint phase. Threshold ties enter the hotter phase. Gaps larger than `max_snapshot_gap` (default 1) and missing endpoints contribute no transitions or time. Ram pressure ρ|v_target − v_gas|² uses its own valid intervals and trapezoidal integration. Compare `ram_pressure_integral` with `pressure_observed_time` and `above_threshold_time`.

## 3. Jeans resolution

For density ρ and effective speed c, λJ = c √(π/Gρ) and MJ = πρ λJ³/6. Use `jeans_scales` for arrays. The optional three-dimensional turbulent dispersion adds σ²/3 to c². The sound speed model label records the supplied assumption, including an effective equation of state if applicable.

```python
jeans = p.JeansAnalysis(Bin1D("r", edges=[0, 1, 3]), sound_speed_field="cs",
                        sound_speed_model="isothermal", min_length_ratio=4)
scales = jeans(gas)
assert scales["resolved"].shape == (64,)
assert "profile" in scales
```

Resolution defaults to the equal-volume cube width and the particle mass. Set `length_field="smooth"` for the smoothing length, with `length_factor=2` for a support radius of twice that length. Use `mass_field` for kernel mass, or specify fixed `resolution_length` and `resolution_mass`. Both ratios must reach their inclusive minima. A zero minimum disables that cut. The global `unresolved_mass_fraction` includes particles outside the radial bins.

## 4. Particle and grid clumps

Use one grouping calculation in a pipeline. This test compares the mass of every node for the same two thresholds and regular sampling.

```python
groups = p.ParticleClumps("1.1 kpc", density_thresholds=[5e5, 2e6],
                          min_particles=1)
clouds = p.ClumpCatalogue(groups, jeans=jeans, min_mass="1e6 Msol",
                          leaves_only=True)(gas)
assert clouds["selected_count"] == 1

x, y, z = [Bin1D(a, edges=[-2, -1, 0, 1, 2]) for a in "xyz"]
bins = x @ y @ z
mass = p.ParticleDeposit(bins)
speed = p.ParticleDeposit(bins, "vel", weight_field="mass")
parts = Pipeline({"grid": mass, "velocity": speed,
                  "sound_speed": p.ParticleDeposit(bins, "cs", weight_field="mass"),
                  "groups": p.GridClumps([5e5, 2e6], source=mass)})
cells = p.GridClumpCatalogue(source=parts, leaves_only=True)(gas)
np.testing.assert_allclose(cells["mass"], clouds["mass"])
```

Read `id`, `parent`, `level` and `is_leaf` with `selected`, `selected_count` and per-row `reasons`. Sum mass only over disjoint nodes, such as selected leaves. Peak position, mass-weighted center, equal-volume radius, 3D dispersion and Jeans summaries retain the original row order. Missing optional quantities give NaN. Periodic particle centers use minimum images relative to the first member, which assumes compact groups.

Keep `grid_axes` and `grid_edges` with the labels. The catalogue checks axis order, physical cell boundaries and one physical volume per group. Recompute labels after reordering the grid. Fields on the same cells can differ. Verify their source and epoch before combining them.

Enable `binding=True` on `ParticleClumps` before using `require_bound=True`. Grid catalogues use cell density times volume and, with sound speed, the largest cell width and cell mass for resolution. They omit the particle binding solver. Use `grid_clump_catalogue(**parts(gas))` for existing results. Match disjoint selections across outputs with `crossmatch_catalogues` and retain ambiguous matches.

## 5. Local forces and vorticity

Here an imposed acceleration balances the pressure gradient on each side. Supply total acceleration from all gravitating components on the same gas rows, or use `potential_field` to obtain −∇Φ.

```python
gas["pressure"] = SimArray(5e8 - 1e6 * xyz[:, 0], "Msol km^2 s^-2 kpc^-3")
gas["grav"] = SimArray([-1e6, 0, 0] / rho[:, None], "km^2 s^-2 kpc^-1")
local = p.LocalGasDynamics(acceleration_field="grav")(gas)
np.testing.assert_allclose(local["hse_error"], 0, atol=1e-12)
assert local["support_valid"].all()
grad = p.FieldGradients({"pressure": "erg cm^-3", "vel": "km s^-1"})(gas)
```

One neighbor fit gives all requested derivatives along the last axis, per physical kpc. Check `gradient_valid` for insufficient or coplanar neighborhoods. The residual is ∇P − ρg, and `hse_error` divides its norm by |ρg|. At or below `min_acceleration` (default zero), the relative error is missing and `support_valid` is false. Thermal imbalance alone cannot establish turbulent support.

For ω = ∇×v the reported material sources are ∇ρ×∇P/ρ², −ω∇·v and (ω·∇)v. Their sum omits viscous and magnetic forces.

## 6. Transport through oriented triangles

The plane between cell centers spans 9 kpc². Its density is 2 × 10⁶ Msol/kpc³ and the flow along its normal is 10 km/s.

```python
mesh = p.IsoSurface("2e6 Msol kpc^-3", source=mass)
flux = p.SurfaceTransport(source=Pipeline({"surface": mesh,
                                           "velocity": speed, "density": mass}))(gas)
np.testing.assert_allclose(flux["mass"]["net"].in_units("Msol km s^-1 kpc^-1"), 1.8e8)
surface = mesh(gas)
stats = p.surface_statistics(surface, {"rho": mass(gas)}, fields={"rho": "density"})
np.testing.assert_allclose(stats["rho"]["mean"], 2e6)
volume = p.surface_integral(surface, speed(gas))
np.testing.assert_allclose(volume["net"].in_units("kpc^2 km s^-1"), 90)
```

For a custom mesh use `triangular_surface` with consistent winding. Integration samples face centroids. A positive flux follows the normal. Each measurement reports its own `valid_area` and `coverage`. Missing faces are excluded without rescaling. A nonempty mesh with no valid faces has NaN net flux. `SurfaceStatistics` and `SurfaceIntegral` accept pipelines with a `surface` and named scalars or a `vector` and optional `weight`.

Use spatial xyz grids without velocity channels. Simple and full mass transport both reject unmasked negative densities anywhere on the grid before interpolation. General weights may be signed. Each scalar statistic keeps its input units. For a temperature field named T, use `stats["T"]["mean"].in_units("K", **stats["T"]["conversion_context"])` when the source supplied the necessary cosmological factors.

The mesh owns its vertices and faces. Rebuild it after an edit. Integration rechecks the available normals, centroids and areas against the oriented triangles. A masked face index is invalid geometry. A masked velocity on a valid face reduces coverage. For `surface_integral`, each vector and weight is converted at its own epoch before the product.

`surface_transport` reports mass, kinetic energy and angular momentum advection about `center` (bare kpc). It splits the latter by the normal crossing speed. Provide pressure and specific internal energy together for enthalpy. A moving `surface_velocity` modifies only the crossing speed. These rates omit stress torques and moving-boundary work. A Gaussian cgs `magnetic_field` adds signed magnetic flux. Set `ideal_mhd=True` only for ideal Poynting flux on a stationary surface.
