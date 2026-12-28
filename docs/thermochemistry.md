# Ionization, self-shielding, molecules and cooling

[简体中文](thermochemistry.zh-CN.md) · [Measurements](../pynbodyext/properties/README.md) · [Validation](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0088/en.md) · [Decision](adr/0078-thermochemistry.md)

Use the [native gas fields](../pynbodyext/snapshots/README.md) for fixed per-particle conventions such as `gas["mNeutral"]` or `gas["temp_ideal"]`. The calculators below own the model choices, joint validation and recorded recipes.

Choose the least demanding model that answers the question.

| Available information | Measurement | Main limitation |
| --- | --- | --- |
| Stored species or signed energy rate | `GasSpecies` | Requires explicit normalization and rate sign |
| Stored neutral hydrogen | `HydrogenPartition` | A total neutral fraction alone cannot determine the molecular share |
| Density and kinetic temperature | `IonizationEquilibrium` without a table | Pure atomic H, electrons from H II only |
| Equilibrium grid and its physical coordinates | `IonizationEquilibrium` with a table | The incident spectrum, abundance pattern and shielding come from the grid |
| Positions and particle species masses | `SpeciesBudget` | Spheres use the current origin, no automatic halo selection |

## Start from density and internal energy

This example needs gas fields `rho`, `mass`, `u`, `xe`, `sfr`, `Z` and an
element mass-fraction array `elements` with hydrogen in column zero. Use
`temperature_field="temp"` and omit `electron_abundance` when a kinetic
temperature in K is available. The default field names are inputs. The
calculators do not populate missing fields or write to the snapshot.

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.properties import HydrogenPartition, IonizationEquilibrium, SpeciesBudget

atomic = IonizationEquilibrium(
    ("elements", 0), temperature_field=None, thermal_field="u", electron_abundance="xe",
    background="HM12", redshift=2, shielding="rahmati13",
    star_forming_field="sfr", eos_temperature=1e4,
)
split = HydrogenPartition(atomic, molecular="gk11", metallicity="Z", radiation=1, length=100)
plan = Pipeline({"HI": split.field("nHI"), "H2": split.field("nH2"), "mass": SpeciesBudget(split)})
result = plan(gas)
```

For the ideal monatomic conversion, `T = 2 u μ m_p / (3 k_B)` and
`μ = 4 / (1 + 3 XH + 4 XH xe)`. This assigns the remaining mass to He.
The input `xe` is the simulation electron abundance per H nucleus. A gas with
molecular degrees of freedom or a different heat capacity needs its own
kinetic temperature. Use `density_units` and `thermal_units` only for
unlabelled inputs. The snapshot's unit conversion context applies to fields.

A positive star formation rate or a true flag can identify an unresolved
multiphase equation of state (EOS). When `star_forming_field` is supplied,
the model rejects flagged gas unless `eos_temperature` is given. The example
uses a warm atomic phase at 10⁴ K, a sensitivity assumption. A cold component
can be much cooler. Exclude these rows, compare several temperatures or
supply a resolved field. Without a marker, the supplied temperature or
energy is treated as physical. Check `eos_replaced`. Effective internal energy
does not enter the cooling time of replaced rows.

## Read the output

All particle arrays follow `sim.gas` including repeated indices. A bare
`hydrogen_fraction` is a gas mass fraction. A name reads a scalar field and
`("elements", 0)` reads one column. Number densities are in cm⁻³, particle
masses in Msol. Omit masses with `mass_field=None`.

| Quantity | Meaning |
| --- | --- |
| `XH`, `nH`, `mH` | Total hydrogen per gas mass, `ρ XH / m_p`, total H mass |
| `fNeutral` | Neutral H nuclei per H nucleus, `fHI + fH2` |
| `fHI`, `fHII`, `fH2` | `nHI/nH`, `nHII/nH`, `2 nH2/nH` |
| `nNeutral`, `nHI`, `nHII`, `nH2` | Neutral nuclei, atoms, protons and **molecules** per cm³ |
| `Xi` and `mi` | Species mass per gas mass and mass in that particle, including both nuclei of H₂ |
| `fOVI`, `nOVI` | O⁵⁺ fraction of gas-phase oxygen and `ρ XO fOVI / (A_O m_u)` |
| `electron_abundance`, `ne` | `ne/nH` and free electron density, when available |

For a closed partition use `nH = nHI + nHII + 2 nH2` and
`mH = mHI + mHII + mH2`. Adding `mNeutral` again double counts the neutral
part. In an atomic equilibrium model `HI` is the entire neutral reservoir
before partition. Use the partition's `nHI` for an atomic sightline.
The pure-H electron abundance assumes `ne = nHII` even when the input
temperature used a different `xe`. Only supplied metal abundances produce
metal densities and masses. If total metallicity is given, selected
gas-phase metals must fit inside it. Helium is counted separately.
`atomic_masses` can override element masses
in u, where `m_u = 1.66053906660e-24 g`.

## Atomic balance and thermal rates

Use the nontrivial collisional equilibrium (CIE) branch with no radiation.
For photoionization equilibrium (PIE) choose a background or an explicit
`photo_rate` in s⁻¹. The neutral fraction `x` solves
`x [Γ + C(T) nH (1−x)] = α_A(T) nH (1−x)²`. The stable quadratic form
retains trace fractions even when the dominant fraction rounds to one.

- [Rahmati et al. (2013)](https://arxiv.org/abs/1210.7808), Table 2, gives
  HM01, HM12 and FG09 at z = 0…5 with a 54.4 eV cutoff. Interpolate
  log rate and linear spectrum-averaged cross section in z. Supply
  `redshift` or use the snapshot scale factor or redshift.
- `shielding="rahmati13"` uses equations 13–14 with gas fraction 0.17,
  calibrated for z = 1…5. A custom incident rate needs `cross_section`
  in cm². At z = 0 use `"rahmati13_z0"` with HM01 for the separate
  Table A2 fit. The general fit at low z is an extrapolation. Both are
  median approximations with scatter, especially in dense environments.
- `local_rate` adds a rate already reaching the gas after background
  attenuation. It cannot capture spectral hardening or anisotropy. With
  a table, select a radiation model or use a radiation axis. Additional
  rate or shielding options are rejected.

For pure H, `heat_per_ionization` sets the effective heat deposited per
photoionization in eV, as a field or constant. This enables atomic rates.
Set it to zero for CIE. A rate alone does not determine photoheating.
The model includes excitation and free-free emission following
[Katz et al. (1996), Table 1](https://arxiv.org/abs/astro-ph/9509107),
13.6 eV per collisional ionization using the balance rate, and Case A
recombination cooling from [Hui & Gnedin (1997)](https://academic.oup.com/mnras/article/292/1/27/1182922).
The photons are assumed to escape. Treat these as low-density H terms.
Helium, metals, molecules, dust, Compton exchange and radiative trapping
require other physics.

`radiative_cooling` and `radiative_heating` are positive magnitudes in
erg g⁻¹ s⁻¹. When both are available, `cooling_rate` is their difference,
positive for net loss. `heating_rate` is the positive part of the opposite
sign. With `thermal_field`, `cooling_time` is `u / cooling_rate` in Gyr,
NaN for no net loss or replaced EOS gas. This is an instantaneous timescale.

## Supply a grid

Small numerical grids enter the recipe in full. These synthetic values
illustrate interpolation only.

```python
from pynbodyext.properties import ionization_table, interpolate_ionization

grid = ionization_table(
    {"log_T": [4, 6], "flux": [0.5, 1.5]},
    {"OVI": [[-6, -4], [-3, -1]]}, log_fields=("OVI",),
    extra_units={"flux": "1"}, source="illustrative two-axis grid",
    equilibrium="PIE", background="variable local intensity",
)
sample = interpolate_ionization(grid, T=1e5, flux=1.0)
ions = IonizationEquilibrium(0.7, table=grid, elements={"O": "XO"}, coordinates={"flux": "UV"})
```

Use physical query coordinates even when knots are base-ten logarithms.
Supply the axes in array order. `T` in K is required. Other standard axes
are `nH` in cm⁻³, redshift `z` and `Z` relative to solar. Particle
`metallicity` is an absolute metal mass fraction divided by
`solar_metallicity` (default 0.0134). Extra axes need explicit units and
particle fields or constants. Check the source's abundance and dust scale.

- Each channel has the full grid shape, with real finite values. Use ion
  labels such as `CIV` and `OVI`. A `log_fields` channel contains log₁₀
  values at the knots. Use linear values to preserve exact zeros.
- `cooling` and `heating` are nonnegative magnitudes. `rate_basis` accepts
  `specific` (erg g⁻¹ s⁻¹), `volume` (erg cm⁻³ s⁻¹), `nH_squared` or
  `ne_nH` (erg cm³ s⁻¹). For the last option supply `electron_abundance`.
  `interpolate_ionization` returns the input basis in linear units.
- For a large custom HDF5 grid use `ionization_table(axes, {"OVI": "ions/O5"},
  path=path, source=source, equilibrium="CIE")`. The dataset must reside in
  that file. Supply redshift planes in the axis definition if present.
  [Gnat & Sternberg (2007)](https://doi.org/10.1086/509786) provide CIE for
  optically thin, low-density, dust-free gas without incident radiation.
  The [validation script](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0088/validate.py) demonstrates the
  charge sum and `ne_nH` convention for their electronic tables.

### Published files

Acquire and decompress the desired rates or ion fractions separately.
Choose the model before loading. No function downloads data. Set
`background` and `shielded` from the actual file's publication. They
describe the file and cannot switch the radiation field within it.

```python
from pynbodyext.properties import load_ionization_table

table = load_ionization_table(
    path, format="hummels17", fields=("HI", "HII", "CIV", "OVI"),
    background="HM12", shielded=False, redshift=0,
)
ions = IonizationEquilibrium(
    ("elements", 0), table=table, elements={"C": ("elements", 2), "O": ("elements", 4)},
    redshift=0, temperature_field="temp",
)
```

| Format | Axes and conventions | Applicability and evidence |
| --- | --- | --- |
| `hummels17` | Element blocks in stage, log nH, z, log T order. Log fractions, stage zero neutral | [Hummels et al. (2017), Appendix B](https://doi.org/10.3847/1538-4357/aa7e2d). Tested on four published files, including a shielded variant. No thermal channels |
| `ps20` | `Tdep` in z, log T, log Z, log nH order. Volume H fractions, gas-phase ion fractions and total electrons in log space | [Ploeckinger & Schaye (2020), Table 6](https://arxiv.org/abs/2006.14322) and [data](https://doi.org/10.7910/DVN/GR3L5N). Format tested against a constructed fixture. The original file was unavailable for numerical validation |

For `ps20` request `("HI", "HII", "H2", "OVI", "electron_abundance",
"cooling", "heating")` and provide `metallicity`. Use the variant matching
the external background, local field, cosmic rays, dust and shielding.
The volume fractions refer to the last zone. Supply gas-phase elemental
mass fractions after depletion. The thermal terms assume the table's
relative abundances. They interpolate the primordial and metal totals
separately in log space and sum them in linear units per nH². Individual
`elements` do not reweight these rates. Only zero metallicity uses the
isolated primordial plane. Small positive metallicities below the first
enriched knot follow the bounds policy.

### Boundaries, costs and replay

The default interpolates the stored values, usually log₁₀ fractions for
published files. A numerical floor such as 10⁻³⁰ beside a populated knot
can severely suppress a trace ion between knots. Both table constructors
accept an optional `asinh_scale=s`. They interpolate `asinh(f / s)` and
invert with `s sinh(y)`. This is close to linear for `f ≪ s` and logarithmic
for `f ≫ s`. The transform preserves zero and never imposes a minimum.
It applies to all species fractions, including the H group before closure,
and leaves electron abundances and thermal rates unchanged. `log_fields`
still specifies how to read the original knots.

Choose a scale from the smallest fraction of scientific interest. For
example, test `asinh_scale=1e-7` for an analysis above 10⁻⁶. Check
[withheld knots](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0088/en.md) and repeat without the transform.
Smaller fractions can be biased high. The scale is part of the calculator
recipe and the file cache key.

Multilinear interpolation shares weights across channels in batches of
65,536 points by default. File loading reads the selected channels plus
the H group needed for closure. `redshift` at load time limits published
grids to an exact plane or the bracketing pair. Check `table["axes"]` for
the actual supported range. A loaded plane still needs its z at evaluation.

- `bounds="raise"` rejects outside coordinates. `"clip"` samples the
  boundary and `"nan"` masks those rows. Both set `valid=False` there.
  Failed nodes with positive weight require `"nan"` or raise. Physical
  temperature and density must remain positive. Filter invalid rows
  before finite-only reductions. Never silently count missing gas as zero.
- Joint H fractions must close at grid nodes within 5 × 10⁻⁷ for custom
  grids and 0.02 for rounded published grids. Nonlinear interpolation can change
  the sum. Divide by the interpolated group total before returning H.
  For incomplete custom inputs only supplied stages exist. The code never
  fills missing metal stages or normalizes selected metal ions.
- All datasets, including coordinate and failure arrays, must reside
  inside the selected file. The first bind hashes it. A process retains at most two
  grid selections and caches digests by file identity and timestamps.
  Keep files immutable. The recipe includes the resolved path, SHA-256,
  axes and conventions. Moving the file requires binding a new recipe.
  An already stored result, including units and recipe, remains readable
  without it. A new calculation checks the file.

## Partition the neutral reservoir

```python
from pynbodyext.properties import HydrogenPartition

stored = HydrogenPartition("neutral", hydrogen_fraction=0.7,
                           molecular="stored", molecular_fraction="molecular")
predicted = HydrogenPartition("neutral", hydrogen_fraction=0.7,
                              molecular="gd14", column="N_neutral", dust_ratio="D_MW",
                              resolution=100, radiation="U_MW")
```

By default `neutral` includes molecules. If the stored field is atomic
only, specify `neutral_basis="atomic"` together with `molecular="stored"`.
The stored molecular fraction always means `2 nH2 / nH`. The default
`molecular="none"` assigns all neutral nuclei to atoms. A joint molecular
table cannot be partitioned again. A model that starts from a stored
neutral fraction applies no further ionization or shielding correction.
Independently stored components can differ by rounding. An excess up to
four single-precision epsilons relative to the available hydrogen is
removed on partition. A larger excess raises, as does any positive
molecular fraction when the total neutral fraction is zero. For fitted
shares the smaller population is evaluated directly to retain trace H I
or H₂ near saturation.

| Prescription | Inputs and assumptions |
| --- | --- |
| `gk11` | Neutral nuclei column excluding He in cm⁻², incident UV near 1000 Å and dust-to-gas ratio in local Galactic units. Alternatively use `length` in pc times local neutral density |
| `gd14` | The same, plus physical averaging `resolution` in pc. The averaging scale and depth can differ |
| `polzin24` | Total nH, absolute metallicity and free-space UV. Dense gas fit, solar mass fraction 0.0199. The implementation applies the fitted share to the neutral reservoir |

The first two implement the variants in [Diemer et al. (2018), C2–C10](https://arxiv.org/abs/1806.02341).
They use `metallicity / 0.0134` for dust if `dust_ratio` is omitted.
Projected columns avoid assuming a local depth. A guessed depth, unresolved
clumps or using thermal pressure as a midplane proxy can dominate the inferred
molecular mass. [Polzin et al. (2024), equations 1–8](https://arxiv.org/abs/2310.10712)
target resolved dense gas with particular attention to low metallicity.
The diffuse unshielded limit in their equation 9 is outside this fit.
All three prescriptions set the molecular share to zero without dust.
Gas-phase formation in pristine gas requires a chemical network.

## Use the same result in several measurements

For a gas view with positions, velocities, smoothing lengths and physical
masses, reuse the O VI model above. The sightline runs along x in kpc and
has channels in km s⁻¹. Supply the transition's measured rest wavelength
and integrated cross section to `SightlineAbsorption` for a spectrum.

```python
from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.properties import ColumnDensity, RadialTransport, Sightline, SpeciesBudget

sky = Bin1D("x", edges=[-10, 0, 10]) @ Bin1D("y", edges=[-10, 0, 10])
oxygen = ions.field("nOVI")
view = Pipeline({
    "shells": SpeciesBudget(ions, [0, 5, 10]),
    "columns": ColumnDensity(sky, oxygen),
    "flow": RadialTransport([0, 5, 10], mass_field=ions.field("mOVI")),
    "line": Sightline([-10, 0, 0], [10, 0, 0], oxygen, velocity_edges=[-500, 0, 500]),
})
replay = CalculatorBase.from_key(view.signature_key)
measurements = replay(gas)
```

This example assumes positions in physical kpc. Bare shell boundaries and
explicit projection bin edges use the current position units. For comoving
coordinates convert the pixel edges to those units first. Bare sightline
endpoints always use physical kpc. Volume-based measurements use the
snapshot's physical `mass / rho`. When supplying alternate fields to the
model, check that these volumes describe the same gas.
Shells are left-closed and right-open. Weight flow by `mOVI` for species mass and kinetic fluxes,
or use `metal_fraction_field=ions.field("XOVI")` with total gas mass.
With an electron and thermal model use `model.field("ne")`, `"nH"`,
`"temperature"` and `"cooling_time"` in `CGMProfile`. A rate given to a
downstream consumer uses that consumer's own energy field. When deriving
times from a model rate, `CGMProfile`, `FreeFallProfile` and `HaloEquilibrium`
exclude replaced EOS rows and rows masked by `bounds="nan"`. Explicitly
clipped rows still contribute. The original rates are unchanged. `GasProjection`,
`SpectroscopicTemperature` and `XRayBands` accept the same electron,
hydrogen and temperature selectors. `HaloEquilibrium` uses the selected
temperature with an explicit `mean_molecular_weight` for gas pressure.
It retains non-gas mass in its gravitational profile. Use gas-only
selections for columns, hot-gas maps and species transport.
Apply filters and transforms to
the consumer or pipeline to keep rows aligned. See [columns and spectra](formation_and_feedback.md)
and [hot gas](gas_and_histories.md). Save `view.run(gas)` with the standard
result store on a snapshot with a stable identity.

## When equilibrium is inadequate

In the pure-H model, `hydrogen_relaxation_time` is the e-folding time in
Gyr of an infinitesimal perturbation of the ionized fraction. At fixed
temperature, density and effective photoionization rate Γ, write
`x = nHII/nH`, `c = nH β(T)` for collisions and `r = nH α(T)` for
recombination. With electrons supplied by hydrogen, the rate equation
is `dx/dt = (Γ + c x)(1 − x) − r x²`. The magnitude of its derivative
with respect to x at the stable root is `sqrt((Γ + c)² + 4 Γ r)`.
The reciprocal is the relaxation time. A vanishing slope gives infinity.
The calculation holds attenuation fixed. Equilibrium fractions alone
cannot supply this diagnostic for a table or a different ion.

If relaxation is slower than cooling, a parcel may retain memory of an
earlier thermal state. Even short relaxation cannot guarantee equilibrium
after an abrupt change in illumination or a shock.

Test the timescale assumption against local changes in temperature,
density and incident radiation. [Ploeckinger et al. (2025)](https://arxiv.org/abs/2506.15773)
combine time-dependent electron populations and quasi-equilibrium rates.
[Cadiou et al. (2025)](https://arxiv.org/abs/2510.05667) show that
recombination lag and directional local radiation affect circumgalactic
covering fractions. [Bromberg et al. (2026)](https://arxiv.org/abs/2605.01505)
show the sensitivity of post-shock cooling to pre-ionization.

A future non-equilibrium solver needs ordered parcel histories, physical
time steps, initial populations, evolving density, energy, abundances,
mixing, radiation and attenuation, and a reaction network. It must evolve
charge and energy consistently with an appropriate stiff integrator.
An instantaneous lookup, a cooling trajectory from a different initial state,
or an extra electron coordinate alone cannot supply this information.

For a future history input, [particle tracks](gas_and_histories.md)
provide a starting point. Use `ParticleSample` for the required scalars
and `particle_trajectories` for alignment. Supply times independently of
snapshot numbers. Split tracks at missing samples, and require new initial
populations when restarting. An unchanged cell ID does not establish gas
ancestry across mixing or refinement. Use tracer histories or a mass
transfer map in those cases.
