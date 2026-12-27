# ADR-078 · Equilibrium ions and hydrogen accounting

[简体中文](0078-thermochemistry.zh-CN.md) · [FEAT-0088](../work/FEAT-0088/en.md)

Implemented in PR #172. Keep the boundaries of [ADR-067](0067-framework-boundaries.md)
and use the existing particle, field and result protocols.

## Physical contract

Compute hydrogen nuclei with the same proton mass as GasSpecies. Use the
element mass fraction in the gas phase for metal ions and the adopted
element mass in atomic mass units. A metal ion fraction alone cannot fix its
number density. Never infer a solar abundance pattern from total metallicity.

Adopt the pure-H Case A balance and rates in [Rahmati et al. (2013), Appendix A](https://arxiv.org/abs/1210.7808).
Treat the fitted attenuation as an option on the incident background only.
Keep the low-redshift fit separate. An explicitly supplied local rate has
already reached the parcel. A table owns its complete radiation prescription.
A stored neutral fraction already includes any ionization correction.
An effective pressure on an unresolved equation of state does not identify a
unique kinetic temperature. Require an explicit decision for flagged rows.
Mask cooling times that would combine effective energy with a kinetic
temperature replacement. Carry that exclusion into profiles that divide
their own energy field by the model rate. Mask out-of-grid rates for
the NaN policy and retain explicitly clipped rates. Subtract gross
terms in the common source units before scaling the net loss.
In the pure-H model, compute thermal rates only
with explicit mean photoelectron heat per ionization. Use the same
collisional rate for particle balance and energy loss.
Expose the inverse restoring slope of the pure-H rate equation at its
stable root. It tests local timescale separation under fixed conditions.
It cannot reconstruct an earlier state or infer a metal recombination time.

Conserve neutral nuclei before splitting them into H I and H₂. For a
complete hydrogen group close the interpolated fractions together. Preserve
incomplete ionic budgets and never normalize a set of selected metal ions.
The molecular fits in [Diemer et al. (2018), Appendix C](https://arxiv.org/abs/1806.02341)
use the neutral column. Make the assumed path length and averaging scale
explicit. Keep the two-stage estimate distinct from a joint molecular table.

## Ownership and reproducibility

Use numerical kernels for equilibrium, interpolation and molecular fits.
Keep external formats in products. Store small explicit grids or a digest
and a selection of a local file in the recipe. Read only selected channels.
No provider fetches external data. Fail on a different file at replay.
A stored result remains readable without the original table.

Keep the table's native interpolation convention by default. Where
trace fractions jump to a numerical floor, allow an explicit dimensionless
scale for interpolation in inverse hyperbolic sine. Pin the scale in the
recipe and grid cache. Compare with held-out knots, including fractions
below the scale. A reduction in tail error for one ion need not generalize.

GasSpeciesField projects one named quantity from all three species
providers. Enforce alignment at the receiving calculator. Preserve the
existing signed specific energy loss and distinguish the gross terms.
A shell budget sums masses. Fluxes weight the same particles by their
normal velocities in the frame chosen by the caller.

## Alternatives and limits

[Hummels et al. (2017), Appendix B](https://doi.org/10.3847/1538-4357/aa7e2d)
illustrate resolution-dependent errors even in a closure test. Expose the
validity mask and reject extrapolation by default. Joint molecular and
dust models require the volume, gas-phase and rate conventions in
[Ploeckinger & Schaye (2020), Table 6](https://arxiv.org/abs/2006.14322).
Keep equilibrium separate from any future integration over tracked
parcels with initial populations, time steps, thermodynamic histories,
radiation and reaction rates. A snapshot alone cannot supply those histories.
