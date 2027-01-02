# BUG-0036 · Keep stellar formation windows and wind budgets independent of batching and row order

[Handoff](handoff.md) · [ADR-100](../../adr/0100-formation-and-wind-budgets.md)

## Scope

Stage 4, third batch. Recheck the physical inputs to a recent stellar formation rate, the outflow measured by a wind or a transport profile and their ratio. Preserve selection order and multiplicity where meaningful. Record changes to scientific conventions before editing the owning implementation.

## Acceptance

- [x] Keep formation times, bin membership and recent rates invariant when adding earlier stars. Use scalar pynbody ages for distinct positive formation epochs. Preserve exclusion of winds and the precedence of explicit formation times.
- [x] Check time, velocity, expansion and direction inputs including missing values, unit wrappers and recipe reconstruction. Count unresolved radial signs independently of the requested speed cut.
- [x] Separate the inverse cumulative and interpolated percentile definitions. Verify equal-speed permutations and weight splits, distinct mass and flux weights, empty support, projected velocities and a genuine weak signal.
- [x] Compare net shell and slab rates with a direct signed reference under severe cancellation. Keep both directional and face totals. Check that metal transport uses total gas mass on the same rows.
- [x] Convert wind and stellar mass rates to common units before division. Verify detached and shared-graph ownership, zero denominators and incompatible inputs. Version affected calculations and run integration and full tests.

## Review plan

Use manufactured particles with known units and an independent scalar epoch calculation. Run direct, joint pipeline, key reconstruction and portable result checks. Record baseline failures, remaining limits and check totals in the handoff.

## Results for review

Reproduce with `uv run --no-sync python -m pytest tests/test_stellar_window_inputs.py tests/test_transport_budgets.py`. Against the baseline, a star at the 100 Myr boundary dropped out when the sample reached 1001 positive epochs. Reordering equal speeds changed the reported 90th percentile from 10 to 82 km/s. An outflow of 0.1 Msol/yr expressed per Gyr against a rate of 0.1 Msol/yr gave a loading of 1e9.

The corrected rate in the boundary example stays at 1 Msol/yr. Both wind weightings return 10 km/s for all three requested quantiles in the tied sample under the new default. The loading is one. Review the method and version table in [ADR-100](../../adr/0100-formation-and-wind-budgets.md) before comparing results. Large numbers of distinct epochs cost more to convert. Check the physical sample and formation window separately.

All 50 new controls and 700 focused checks passed, including graph replay and portable output. Full suite with local data and slow tests passed 10972 cases. All six modules with the 11 optional skips passed separately with pandas. External PostgreSQL was not exercised. See the [handoff](handoff.md).

## PR review

In mixed precision, count the position rounding in both the radial projection and expansion, and the velocity rounding only in the projection. Compare alternate parent masses with the precision of both stored columns in a common unit. Keep zero mass exact and reject resolved tracer differences. Put the standalone projection and grouped sum in the radial and moments kernels. Exercise both directly and through the scientific providers.

## Integration

Merged in [#195](https://github.com/wx-ys/pynbody-extras/pull/195) at `de577b98`. The tested formation windows and wind budgets agree across equivalent orderings and batches. See the [integrated checks](../../design/measurement-replay.md).
