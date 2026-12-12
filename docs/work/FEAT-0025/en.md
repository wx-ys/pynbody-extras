# FEAT-0025 · Save materialized bin fields on a shared grid

[ADR-0025](../../adr/0025-readable-keys-and-bin-values.md)

## Reproduction

Portable encoding raised ValueError for BinNDResult. Copying a live grid into a Study cell recursed through its owner.

## Decision

Snapshot already materialized fields only. Share edges across fields, particle selections and SPH maps. Preserve units, dtype and geometry. Store a compact field inventory with each version. Reject missing fields without touching particles.

## Acceptance criteria

- [x] A blank, a mass-only and a later density version remain independent. A rectangular image redraws with two colormaps. A SQLite text round-trip preserves the record. A database reopen and cache-hit test covers the SQLAlchemy adapter.

## Verification

`python -m pytest -m "not data and not slow" tests/test_saved_bins.py tests/test_value_codec.py tests/test_result_store.py tests/test_database.py`

[Handoff](handoff.md)

## Outcome

Each version kept its field list. The 2 × 3 map redrew with `magma` and `viridis`. A SQLite cache hit needed no particles after reopen.

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [Platform checks](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
