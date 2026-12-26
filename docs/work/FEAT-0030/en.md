# FEAT-0030 · Measure radial mass flux and match particle IDs in query order

[中文](zh-CN.md) · [Handoff](handoff.md)

## Goal

Measure instantaneous mass flow through a spherical shell in a selected snapshot view and locate rows for a list of particle or tracer IDs. Keep the existing Calculator DAG, input identity, SubLink topology and storage contracts.

## Acceptance criteria

- [x] `RadialMassFlux(rmin, rmax)` measures the signed sum of mass times radial velocity divided by shell width in the current frame. Use the half-open shell, exclude the origin, and return zero for an empty shell. Support inward, outward and net flow, a minimum radial speed, a chosen mass field and unit-aware dynamic bounds.
- [x] Test the native gas view, recipe replay, unit conversion and invalid inputs. No implicit centering, wrapping or Hubble flow.
- [x] `pynbodyext.util.arrays.match_ids(reference, query)` returns two integer index arrays. Require a unique reference and preserve query order and repeats. Skip misses, return empty index arrays for no matches and handle mixed signed and unsigned integers exactly.
- [x] Document the measurement frame, flow sign and ID matching rules in English and Chinese.

## Outcome

[PR #65](https://github.com/wx-ys/pynbody-extras/pull/65) merged on 2026-12-16 (`956f9ce`). [Verification](handoff.md)

The [examples](../../particle_recipes.md#shell-flux-and-particle-ids) show a gas outflow measurement and a repeated ID query. The rate is in Msol/yr, with inflow negative and outflow positive. ID matching returns row indices in each array and makes no inference about ancestry.

[Flow tests](../../../tests/test_radial_mass_flux.py) check the sign, unit conversions and a real Gadget view against pynbody's radial velocity. [ID tests](../../../tests/test_match_ids.py) cover order, repeats, missing IDs and integer boundaries. See the [local verification log](handoff.md).
