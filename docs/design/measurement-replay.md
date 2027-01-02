# Reproducing a measurement across execution and storage

[Design records](README.md) · [Calculator reference](../../pynbodyext/calculate/REFERENCE.md) · [Result store](../../pynbodyext/calculate/store/REFERENCE.md)

The L15.42 review followed a measurement from the original pynbody snapshot to a later read.
Use these checks together when a change affects more than one step. The links below identify
the decision and a small set of executable controls for each area.

## Three questions before reuse

1. **Which physical values should be present?** Evaluate an independent control. Check selected rows, units, masks and validity as well as the final statistic. A recipe can reproduce an incorrect value exactly.
2. **Does execution preserve them?** Run each input separately, then in both orders in a pipeline. Compare a rebuilt recipe, a warm read and a forced refresh. After a failure, measure again on the original snapshot.
3. **What was published?** Check the typed input and recipe, the run and the immutable version from a second reader. Include a successful null and a failed or partial run. Reopen the store and read the original version after writing a new one.

For a worked example, [the replay test](../../tests/test_calibrated_replay.py) puts 1 and 3 solar masses
at 0.25 and 0.75 kpc. A limit of 1 kpc a at a = 0.5 includes only the first particle.
At a = 1 it includes both. A measured 2500 m/s/h at h = 0.5 gives a systemic velocity of
5 km/s. The two input velocities of −5 and 4 km/s then fall in the same channel.
The expected spectra are [1, 0] and [4, 0] solar masses, in either order.

Run the following from the repository root in a built checkout.

```sh
uv run --no-sync python -m pytest -q tests/test_result_writes.py tests/test_bin_calibration.py tests/test_calibrated_replay.py
```

## Decisions and regression controls

| Area and implementation | What to verify | Tests |
| --- | --- | --- |
| [Result writes and sample cells](../adr/0011-sample-cell-references.md) · [#188](https://github.com/wx-ys/pynbody-extras/pull/188) | Reject incomplete writes before encoding and preserve a successful null as a distinct sample. | [result writes](../../tests/test_result_writes.py), [sample recovery](../../tests/test_sample_recovery.py) |
| [Temporary frames](../adr/0093-measurement-frames.md) · [#189](https://github.com/wx-ys/pynbody-extras/pull/189) | After normal and exceptional exits, compare the next independent measurement with its entrance frame. | [transform exit safety](../../tests/test_transform_exit_safety.py), [measurement frames](../../tests/test_measurement_frames.py) |
| [Publication recovery](../adr/0094-managed-publications.md) · [#190](https://github.com/wx-ys/pynbody-extras/pull/190) | Check visibility from a second reader and bind recovery to the operation, run and pinned version. | [publication recovery](../../tests/test_publication_recovery.py), [shared publication](../../tests/test_shared_publication.py) |
| [Input identity](../adr/0095-reuse-identities.md) · [#190](https://github.com/wx-ys/pynbody-extras/pull/190) | Change one calibration or the order of filters and compare both orders with isolated computations. | [calibrated measurements](../../tests/test_calibrated_measurements.py), [ordered filters](../../tests/test_ordered_filters.py) |
| [Quantities and rows](../adr/0096-measurement-boundaries.md) · [#191](https://github.com/wx-ys/pynbody-extras/pull/191) | Keep units, unknown values, row order and multiplicity through selection and measurement. | [physical inputs](../../tests/test_physical_inputs.py), [measurement membership](../../tests/test_measurement_membership.py) |
| [Graph execution](../adr/0097-execution-and-replay.md) · [#192](https://github.com/wx-ys/pynbody-extras/pull/192) | Check that a reconstructed calculation identifies the same work and a failed publication leaves no usable partial record. | [replay integrity](../../tests/test_replay_integrity.py), [publication atomicity](../../tests/test_publication_atomicity.py) |
| [Numerical decisions](../adr/0098-scientific-decisions.md) · [#193](https://github.com/wx-ys/pynbody-extras/pull/193) | Compare sampled outcomes against independent orbit and stellar age controls. | [orbit validity](../../tests/test_orbit_validity.py), [stellar clock consistency](../../tests/test_stellar_clock_consistency.py) |
| [Grids and fluxes](../adr/0099-grid-and-surface-geometry.md) · [#194](https://github.com/wx-ys/pynbody-extras/pull/194) | Verify cell membership and signed flux when units, layout or face orientation change. | [grid membership](../../tests/test_grid_membership.py), [surface geometry](../../tests/test_surface_geometry.py) |
| [Stellar and wind budgets](../adr/0100-formation-and-wind-budgets.md) · [#195](https://github.com/wx-ys/pynbody-extras/pull/195) | Hold the physical time window and selected rows fixed while varying order and batching. | [stellar window inputs](../../tests/test_stellar_window_inputs.py), [transport budgets](../../tests/test_transport_budgets.py) |
| [Crossings and feedback](../adr/0101-crossings-and-feedback.md) · [#196](https://github.com/wx-ys/pynbody-extras/pull/196) | Check event brackets, abundance inputs and the feedback state on either side of a threshold. | [crossing precision](../../tests/test_crossing_precision.py), [chemical feedback inputs](../../tests/test_chemical_feedback_inputs.py) |
| [Synthetic observations](../adr/0102-observation-inputs-and-geometry.md) · [#197](https://github.com/wx-ys/pynbody-extras/pull/197) | Check spectral support and geometry against known line and projection inputs. | [observation inputs](../../tests/test_observation_inputs.py), [spectral coverage](../../tests/test_spectral_coverage.py) |
| [Catalogues and histories](../adr/0103-catalogue-and-history-boundaries.md) · [#198](https://github.com/wx-ys/pynbody-extras/pull/198) | Check catalogue cuts, neighbour selection and event identities on controlled snapshots. | [catalogue boundaries](../../tests/test_catalogue_boundaries.py), [history boundaries](../../tests/test_history_boundaries.py) |
| [Sampling and statistics](../adr/0104-sampling-quantiles-and-field-precision.md) · [#199](https://github.com/wx-ys/pynbody-extras/pull/199) | Check the actual sampled segment and the support of weighted percentiles before comparing their values. | [transfer boundaries](../../tests/test_transfer_boundaries.py), [quantile support](../../tests/test_quantile_support.py) |
| [Public types and aperture axes](../adr/0106-public-annotations-and-aperture-axes.md) · [#201](https://github.com/wx-ys/pynbody-extras/pull/201) | Resolve exported types and compare nearly circular moments across implementations, including undefined angles. | [public property hints](../../tests/test_public_property_hints.py), [kinematic axes](../../tests/test_kinematic_axes.py) |
| [Re-saving and calibrated axes](../adr/0107-result-origins-and-axis-calibration.md) | Reject a substituted source address and preserve the active frame through binning, masked copies and database replay. | [bin calibration](../../tests/test_bin_calibration.py), [calibrated replay](../../tests/test_calibrated_replay.py) |

## Historical results and limits

Keep the original pin when repeating an observation. Reading a stored value, rebuilding a recipe
and rerunning an older implementation are separate operations. Use the original code and
environment for an exact historical rerun. For a corrected measurement, use the source data,
record the new method and compare the two pins before changing any reported result.
[ADR-107](../adr/0107-result-origins-and-axis-calibration.md) covers changes to bin and execution
versions. The [installation decision](../adr/0105-single-distribution.md) covers packaging separately.

The controls above sample the review findings. They do not establish a count of affected results
in research databases. The SQLite example exercises two readers on one machine. It cannot
establish PostgreSQL concurrency, production memory use, or the validity of a particular
simulation catalogue. Those require independent checks on the intended deployment and data.
