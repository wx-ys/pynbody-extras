# FEAT-0088 · Equilibrium gas ions, cooling and hydrogen partition

[简体中文](zh-CN.md) · [Issue #169](https://github.com/wx-ys/pynbody-extras/issues/169) · [Handoff](handoff.md)

## Context

GasSpecies converts supplied fractions and rates. A user with only density,
energy and abundances needs explicit physical assumptions to produce these
quantities without mutating particles. A neutral fraction can include molecules.

## Goal

Evaluate equilibrium models and hydrogen partitions in gas order. Reuse
the existing field selector, storage, shell geometry and observing paths.

## Acceptance criteria

- [x] Validate axis order, units, provenance, interpolation and file identity for custom and published grids. Batch ions and make acquisition optional.
- [x] Verify collisional and photoionization limits, UV and local rates, attenuation, electron and thermal conventions and explicit star-forming temperature treatment.
- [x] Check the pure-H relaxation time against a perturbation of the rate equation. Explain what a history-dependent calculation would need.
- [x] Conserve hydrogen nuclei and mass from stored or calculated neutral gas. Reject duplicate molecular and shielding corrections.
- [x] Reuse gas fields in profiles, budgets, sightlines, spectra, columns and transport. Preserve units, ordering, selections and recipe replay.
- [x] Compare independent calculations, published data and stored simulation fields. Explain residuals, licensing, performance and limitations in both languages.

## Design notes

Keep file I/O, numerical models and particle extraction separate. Identify
tables by content and preserve their coordinate and rate conventions.
[ADR-078](../../adr/0078-thermochemistry.md) records the decisions.

## Non-goals

No implicit download, redistribution of scientific data, time integration,
radiation transport or assumption of a universal unresolved gas temperature.

## Test plan

Start with missing public entry points. Exercise analytic roots, interpolation
at nodes and interiors, pathological inputs, cache replacement, real data
and end-to-end replay. Run the repository checks and full suite.

## Evidence behind the model choices

The published diagnostics below have different denominators. A population
statistic cannot set an error bar for one particle.

| Choice | Published evidence and limits |
| --- | --- |
| Background attenuation | [Rahmati et al. (2013), Sections 2–3 and Appendix A](https://arxiv.org/abs/1210.7808) report agreement within about 10% in the **H I column density distribution** at z ≳ 1 for their median fit. Collisions matter near the z = 0 threshold. They use 10⁴ K for dense, star-forming gas to represent a warm neutral phase. Keep both that substitution and the z = 0 fit explicit. |
| Table resolution | [Hummels et al. (2017), Appendix B](https://doi.org/10.3847/1538-4357/aa7e2d) find mean **charge-sum** errors near 1% and 0.2% for O and Si on two grids. Oxygen errors reach roughly 40% and 32% near z = 5.5. Report resolution sensitivity separately from interpolation arithmetic. |
| H₂ from columns | [Gnedin & Kravtsov (2011)](https://arxiv.org/abs/1004.0003) and [Gnedin & Draine (2014)](https://arxiv.org/abs/1406.4129) motivate two dust-dependent fits. Use the forms compared by [Diemer et al. (2018), Appendix C](https://arxiv.org/abs/1806.02341). In their Figure 10 experiment a hundredfold range of escape fraction shifts average molecular masses by up to about a factor of three. A local depth and a projected column sample different surroundings. |
| H₂ from density | [Polzin et al. (2024), Table 2](https://arxiv.org/abs/2310.10712) report total H₂ masses within factors of about 1.25 and 1.5 for their volumetric and projected fits in their calibration suite. Here only the dense volumetric branch is implemented. Its application to the neutral reservoir of unresolved cells changes the assumptions. |
| Time dependence | [Ploeckinger et al. (2025)](https://arxiv.org/abs/2506.15773) find that imposing thermal equilibrium can shift median neutral-phase pressures by up to 0.5 dex. Use the supplied kinetic state for chemical equilibrium. Neither a thermal equilibrium temperature nor a time-dependent ionization state follows from this calculation. |

The three incident spectra are [Haardt & Madau (2001)](https://arxiv.org/abs/astro-ph/0106018),
[Haardt & Madau (2012)](https://arxiv.org/abs/1105.2039) and
[Faucher-Giguère et al. (2009)](https://arxiv.org/abs/0901.4554).
The analytic model uses the integrated rates and cross sections in
Rahmati et al. (2013), Table 2. A grid generated with the same named
background can use different spectral limits and atomic data.

## Reproduction and model comparisons

See the [user guide](../../thermochemistry.md) for physical conventions.
[validate.py](validate.py) accepts local inputs only. Run from the repository
root after obtaining the indicated files. Inspect the explicitly mapped
columns and conversion factors in `blocks` before using other snapshots.

```sh
uv run --no-sync python docs/work/FEAT-0088/validate.py hm2012_lr.h5 fg2009_lr.h5 hm2012_hr.h5 hm2012_ss_hr.h5 --cie ion_CIE.tsv cef_CIE.tsv --snapshot path/to/snapdir_198 --snapshot path/to/snapdir_099
```

Omit `--cie` or `--snapshot` independently. Use the full tab-separated
`ion_CIE` and `cef_CIE` tables of catalogue J/ApJS/168/213, including all
columns and metadata. The script prints JSON. Percentile lists are P50,
P90 and P99. Here the first file is the unshielded HM12 reference.

### Interpolation versus model choice

We evaluated H I, H II, C IV and O VI at 200,000 independent uniformly
sampled triples in log₁₀ nH ∈ [−8, 2], z ∈ [0, 5] and log₁₀ T ∈ [3, 8],
seed 705. Direct sums over the eight corners of the original log grids,
including the same H closure, agreed to a maximum relative difference
of 3.28 × 10⁻¹⁴. This checks indexing, units, interpolation and closure.
It gives no bound on the physical error of an equilibrium model.

| File | Density × z × temperature | SHA-256 prefix | First bind (s) | Joint (s) | Separate (s) | P99 H sum error before closure |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `hm2012_lr.h5` | 27 × 25 × 161 | 48fa8f13211e | 0.273 | 0.281 | 0.698 | 0.01728 |
| `fg2009_lr.h5` | 27 × 22 × 161 | 8d63b9c4f2bb | 0.210 | 0.302 | 0.769 | 0.01718 |
| `hm2012_hr.h5` | 105 × 25 × 322 | cf36964fc7fd | 1.931 | 0.389 | 0.932 | 0.00235 |
| `hm2012_ss_hr.h5` | 89 × 25 × 321 | 46d86fc9d3c9 | 1.668 | 0.405 | 0.909 | 0.00342 |

First bind includes hashing and reading selected channels. Joint times
are medians of five warm calls. Separate times sum four warm medians.
Each single H request still closes both stages. These local timings
depend on storage, operating-system cache and concurrent load.

| Change from reference | Median absolute H I difference (dex) | C IV | O VI | O VI P90 | O VI pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| FG09, coarse | 0.0571 | 0.2111 | 0.1923 | 0.9092 | 106,920 |
| HM12, fine | 0.0019 | 0.0103 | 0.0120 | 0.0382 | 108,711 |
| HM12, fine with shielding | 0.0282 | 0.0494 | 0.0430 | 0.1612 | 108,006 |

For each ion require both fractions above 10⁻⁶. The two coarse grids
have the same knots in the sampled region, including the bracketing
redshifts. The third change affects both shielding and sampling.
The rows measure sensitivity, with different accepted pairs.
None is an absolute accuracy ranking.

Selecting all nine oxygen stages leaves O VI unchanged. Before any
normalization, the mean absolute difference between their sum and one
is 0.02352, 0.02425, 0.00615 and 0.00641 in file order. Maxima reach
0.396, 0.549, 0.276 and 0.276. Log interpolation between populations
dominated by different stages loses charge closure even if every node
closes. The public API never forces a subset of metal stages to sum to one.

### Withheld knots

Keep every other density and temperature knot starting with index zero.
Sample the omitted odd indices on both axes, excluding unbracketed edges.
Keep each redshift plane intact. Compare linear fractions, log fractions
and an inverse hyperbolic sine with `asinh_scale=1e-7`. We chose that
scale after inspecting z = 0 for ions above 10⁻⁶. On the two coarse
grids the z = 0 O VI P99 absolute log error fell from 5.748 and 8.794
to 0.272 and 0.312 dex. All errors above one dex there involved a
neighbor at the numerical floor of 10⁻³⁰.

The table below uses the other **15 planes** between z = 0.12202 and
4.6234. Keep O VI knots whose original fraction exceeds 10⁻⁶. Each pair
gives P50 and P99 absolute log errors in dex.

| Model | Withheld knots | Linear | Log | Inverse hyperbolic sine |
| --- | ---: | ---: | ---: | ---: |
| HM12, coarse | 6,492 | 0.219 / 1.358 | 0.102 / 0.871 | 0.098 / 0.273 |
| FG09, coarse | 6,645 | 0.228 / 1.187 | 0.096 / 5.748 | 0.094 / 0.278 |
| HM12, fine | 51,722 | 0.029 / 0.206 | 0.013 / 0.103 | 0.013 / 0.103 |
| HM12, fine with shielding | 47,266 | 0.028 / 0.217 | 0.008 / 0.539 | 0.008 / 0.363 |

For C IV the P99 differences between log and transformed errors are
below 0.001 dex in this sample. In the lower O VI range (10⁻¹², 10⁻⁶],
the median error for coarse HM12 **increases** from 0.0032 to 0.0448 dex.
Thus the transform is opt-in. Withholding knots measures sensitivity
to grid coarsening. These errors cannot calibrate an individual sightline.

### Independent collisional reference

[Gnat & Sternberg (2007)](https://doi.org/10.1086/509786) provide 201
temperatures and five abundance scales from 0.001 to 2 times solar.
Normalize the rounded charge stages per element, sum free electrons
with their Table 1 number abundances, and use the collisional branch
only. The printed temperature axes differ at six positions. Retain both
and independently check the log-temperature resampling of electrons.
For all 1,005 knots, specific cooling from the grid agrees with
`Λ ne nH / ρ` to 4.22 × 10⁻¹⁵ relative. The tabulated solar peak is
4.6 × 10⁻²² erg cm³ s⁻¹ at 222,000 K. O VI peaks at 293,000 K.
At 116 positive H I nodes the pure-H collisional solution differs from
the rounded fractions by a median absolute 0.089 dex. Atomic rates,
charge transfer and printed precision need not coincide.

### Two independent zoom snapshots at z ≈ 0

Read all shards in blocks of 100,000, using declared cgs, scale-factor
and Hubble exponents. The high-resolution cut is
`HighResGasMass > 0.9 Masses` in common code units. It covers the full
high-resolution region and makes no bound-halo selection. Adopt columns
0, 2 and 4 for H, C and O. Interpret the stored neutral abundance as total
neutral nuclei. Use stored electrons for the energy conversion and a
10⁴ K proxy for positive star formation rates, except where noted.

| Quantity | Halo 2429, snapshot 198 | Halo 274, snapshot 099 |
| --- | ---: | ---: |
| All gas cells | 2,961,545 | 11,933,766 |
| Selected cells | 565,500 | 6,495,849 |
| Star-forming subset | 1,685 | 68,619 |
| Stored neutral H mass (Msol) | 8.725 × 10⁸ | 1.343 × 10¹⁰ |
| Non-star-forming neutral mass ratio, thin HM01 | 0.0755 | 0.1181 |
| Same ratio, HM01 with z = 0 fit | 0.5233 | 0.7429 |
| Same ratio, coarse HM12 table | 0.1868 | 0.2703 |
| Star-forming mass ratio, z = 0 fit at 10⁴ K | 2.704 | 2.870 |
| Same fit at 10³ K | 2.760 | 2.929 |
| Same fit using the effective energy directly | 0.542 | 0.391 |
| C IV mass, coarse HM12 (Msol) | 68,372 | 2,540,982 |
| O VI mass, coarse HM12 (Msol) | 233,481 | 18,082,389 |

Ratios divide predicted by stored neutral mass on identical selections.
All selected cells lie inside the coarse HM12 grid. Median unweighted
log₁₀ predicted/stored non-star-forming neutral fractions for that table
are +0.148 and +0.137 dex. A median over cells can have the opposite
trend from the ratio of mass sums. The corresponding pure-H electron
residuals with the z = 0 fit are −0.063 and −0.064 dex. There are no
stored C IV and O VI targets. Effective energy is a stress test only.

Holding neutral mass fixed, assume a uniform Galactic UV field and
100 pc depth and averaging scale for the column models. H₂ masses
in Msol are 27,708 and 2.690 × 10⁷ for GK11, 157,487 and 3.483 × 10⁷
for GD14, and 492 and 13,299 for the dense volumetric fit. This illustrates
the risk of extrapolating a resolved dense-gas fit to coarse cells.
These assumptions do not constitute a galaxy calibration. The maximum
relative H nucleus closure error of the stored GK11 split is 2.22 × 10⁻¹⁶.

For non-star-forming gas at or above 10⁵ K, 1,944 of 8,805 and
1,283,851 of 1,480,829 cells fall on the collisional grid. Respectively
6,861 and 179,122 are below the minimum metallicity. Compare only the
1,944 and 1,271,757 on-grid cells with net losses. Interpret
`GFM_CoolingRate` as a signed coefficient per nH² with positive heating
and use `GasSpecies` for conversion. Median log₁₀ collisional loss over
stored net loss is +0.320 and +0.363 dex. The pure cooling calculation
omits external heating and adopts scaled abundances and a solar mass
fraction of 0.0134. Neither simulation fields nor this alternative model
are ground truth.

As a separate timescale check, include **all temperatures** in
non-star-forming gas with positive finite stored net cooling time.
Compare the pure-H restoring time under the z = 0 HM01 fit to
`u / specific_net_loss` from the snapshot. In 1,772 of 46,105 cells
(3.84%) and 56,513 of 2,392,273 (2.36%), relaxation takes at least
as long as cooling. Median log₁₀ relaxation over cooling times are
−4.231 and −5.533. These are unweighted counts. The two times reflect
different physics. The comparison identifies candidates for following
parcel histories and cannot measure the fraction out of equilibrium.

### Replaying a spatial measurement

[observations.py](observations.py) uses one matching group catalogue per
snapshot. Repeat with the corresponding files for the second sample.

```sh
uv run --no-sync python docs/work/FEAT-0088/observations.py hm2012_lr.h5 path/to/snapdir_198 path/to/groups_198/fof_subhalo_tab_198.0.hdf5 --fine hm2012_hr.h5 hm2012_ss_hr.h5
```

Select high-resolution gas within 100 physical kpc of the first group
centre using periodic distances. This geometric cut can include unbound
gas. Subtract the mass-weighted velocity of this gas. Reconstruct the
entire calculation from its signature before evaluation. Use the same
thin HM12 model and 10⁴ K substitution as above.

| Quantity | Halo 2429 | Halo 274 |
| --- | ---: | ---: |
| Cells | 31,954 | 330,577 |
| O VI mass (Msol) | 63,539 | 421,644 |
| Net radial O VI flux over 0–100 kpc (Msol/yr, outward positive) | +1.182 × 10⁻⁵ | +4.228 × 10⁻⁵ |
| Central x-axis O VI column (cm⁻²) | 7.052 × 10¹⁴ | 4.000 × 10¹⁴ |

Integrating a 64 × 64 column map over pixel area recovers the O VI mass
to within 3 × 10⁻¹⁶ relative. Shells with edges at 0, 10, 25, 50 and
100 kpc recover both the ion and total gas masses to 10⁻¹¹. The
width-weighted mean shell flux matches the single wide shell to 10⁻¹⁰.
The central ray assumes a smoothing length equal to the radius of an
equal-volume sphere. Take λ₀ = 1031.926 Å and oscillator strength
f = 0.1325 from [Howk et al. (2009), Table 1](https://doi.org/10.1111/j.1365-2966.2009.14805.x).
The velocity-integrated cross section π rₑ c f λ₀ is 3.629 × 10⁻¹³ cm² km/s,
where rₑ is the classical electron radius. With thermal broadening, the
optical depth integral over ±3000 km/s matches the in-window column times
this strength to 10⁻¹¹ relative.

| Velocity bin width (km/s) | Halo 2429 rest equivalent width (mÅ) | Halo 274 (mÅ) |
| ---: | ---: | ---: |
| 0.5 | 452.176 | 288.436 |
| 1 | 452.201 | 288.449 |
| 5 | 452.996 | 288.870 |
| 25 | 468.105 | 297.828 |

Combining columns before exponentiating the mean optical depth preserves
the optical depth integral but smooths saturated structure. Compared with
0.5 km/s, the coarsest bins increase the equivalent widths by 3.52% and
3.26%. The 1 km/s results differ by less than 0.006% on these rays.
This is a discretization check on two idealized profiles. It excludes
damping wings, instrumental response, uncertain cell shapes and gas
outside the aperture.

The optional `--fine` pair compares the two fine HM12 grids at identical
particle coordinates. All cells in each aperture fall inside both grids.
The following are ratios of mass sums for the **non-star-forming** gas.

| Quantity | Halo 2429 | Halo 274 |
| --- | ---: | ---: |
| Cells | 30,276 | 267,912 |
| Thin neutral H / stored neutral H | 0.1876 | 0.2740 |
| Shielded neutral H / stored neutral H | 0.2718 | 0.4164 |
| Shielded / thin C IV | 1.0007 | 0.9489 |
| Shielded / thin O VI | 1.0172 | 1.2638 |

The star-forming O VI masses are below 10⁻²² Msol in both models at
the imposed temperature. Their near-unity ratio reflects the numerical
floor. Avoid drawing conclusions about model agreement from this ratio.

For a separate comparison on the same 200,000 random coordinates as above,
run `validate.py hm2012_hr.h5 hm2012_ss_hr.h5` without snapshot arguments.
The median absolute differences are 0.0251 dex for H I, 0.0609 dex for C IV
and 0.0157 dex for O VI (108,039 accepted O VI pairs). All 89 density
knots of the shielded table coincide with thin-grid knots, as do the
25 redshifts. Only 66 temperature knots coincide, all at log₁₀ T ≤ 2.6 or
≥ 7.4. Interpolate each model independently. Even this comparison retains
some sensitivity to sampling.

### Provenance, rights and limitations

- This independent implementation follows the [repository license](../../../LICENSE).
  The companion code of [Hummels et al. (2017)](https://doi.org/10.3847/1538-4357/aa7e2d)
  uses modified BSD terms. The separate table download page gives no
  clear redistribution grant. Cite the paper and the chosen background.
- [Ploeckinger & Schaye (2020)](https://arxiv.org/abs/2006.14322)
  [data version 1.0](https://doi.org/10.7910/DVN/GR3L5N) declares CC0 1.0
  in [dataset metadata](https://api.datacite.org/dois/10.7910/dvn/gr3l5n).
  Cite both data and article. No separate license was confirmed for
  the companion routines. The data service returned HTTP 403 here.
  The reader was checked using a synthetic Table 6 layout only.
- Cite the collisional paper and its electronic catalogue J/ApJS/168/213.
  Acknowledge catalogue access through CDS, Strasbourg. No blanket
  redistribution permission for these tables was assumed.
- No third-party source, scientific files or snapshot rows are included.
  The [guide](../../thermochemistry.md) discusses time-dependent alternatives
  and why equilibrium cannot replace histories.

## Outcome

[PR #172](https://github.com/wx-ys/pynbody-extras/pull/172) adds
`IonizationEquilibrium`, `HydrogenPartition` and `SpeciesBudget`.
The [guide](../../thermochemistry.md) covers explicit model selection,
physical units and shared fields for profiles, columns, spectra and flows.

A second review reproduced 18 failures and added a cross-unit integration
test. It corrected cosmological coordinate conversion, inferred redshift
endpoints, rounding at unit abundance, hydrogen ratios near underflow,
trace atoms in molecular gas, the net loss near thermal balance and
profile cooling times on masked rows. Directly supplied rates remain
available for energy accounting.

For the self-shielding threshold we used equation 13 with the photoionization
rates and mean cross sections in [Rahmati et al. (2013), Table 2](https://arxiv.org/abs/1210.7808).
All 18 pairs were checked. For HM12 at z = 1, 10⁴ K and gas fraction
0.17, the printed inputs give 3.1815 × 10⁻³ cm⁻³. The tabulated threshold
is 3.3 × 10⁻³ cm⁻³. Using the equation consistently keeps the temperature
dependence and treats custom spectra in the same way.

Independent high-precision evaluations covered 4,662 pure-H states
and 2,740 molecular fits. Maximum relative differences were below
2.8 × 10⁻¹⁴ for the atomic solution and relaxation time and 6.8 × 10⁻¹⁴
for nonzero atomic and molecular shares. These are arithmetic checks,
including extreme values outside the calibrations. Repeating the
published-grid and snapshot comparisons above reproduced all non-timing
statistics. The original Table 6 file remains unverified.

For 1,024 gas states, compare the same losses specified per mass, per
volume, per nH² and per ne nH. Converting comoving SI densities and
specific energies in km² s⁻² gave the same net signs and positive-loss
times as the physical reference in cgs. Relative errors were below
1.4 × 10⁻¹⁵.

The [cross-platform run](https://github.com/wx-ys/pynbody-extras/actions/runs/52109683670/job/161129535320)
also exposed [BUG-0026](https://github.com/wx-ys/pynbody-extras/blob/519b50516c2a0048481f1445004e06b26294c893/docs/work/BUG-0026/en.md)
in projected velocities. Reusing the existing correction preserves weak
velocity gradients under a large common offset. Recompute affected
projections from particle data. A saved map cannot restore lost precision.
