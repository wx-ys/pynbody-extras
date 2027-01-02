# BUG-0031 · Separate scientifically distinct inputs, execution order and calibrations

[Handoff](handoff.md) · [Identity](../../../pynbodyext/calculate/store/REFERENCE.md)

## Scope

Stage 1D follows the publication work on the same branch. Detect collisions by comparing independent evaluation with both execution orders, one pipeline, repeated store calls and explicit recomputation. Keep positive controls for safe reuse and pinned history. Do not change physical methods or guess missing calibration data.

## Acceptance

- [x] L15.2 T01 and L15.6 D12. Equal root rows can expose different fields through family and generic views. Separate their reusable identities, including identical masks. Restrict durable reuse when the view cannot be faithfully reconstructed.
- [x] L15.6 D14. Give unverified copy-on-access snapshots independent session identities. A display name cannot establish a file origin.
- [x] L15.7 V01. Preserve evaluation order for compound filters with observable effects through keys, reconstruction and execution. Preserve proven safe reuse.
- [x] L14.7 R04, L15.25 B01, L15.29 §56 and L15.42 §2.2. Preserve the conversion conditions of cosmological array parameters and values or explicitly refuse ambiguous reuse. Compare constants, surface thresholds and black-hole switching states against physical inputs, including different calibrations of a single target. Verify independent, cached and replayed paths.

## Integration

Merged in [#190](https://github.com/wx-ys/pynbody-extras/pull/190) at `045a35bf`. Calibrated inputs remain distinguishable across execution orders. Ordered filters retain their selection semantics. See the [integrated checks](../../design/measurement-replay.md).
