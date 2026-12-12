# BUG-0014 · Preserve eager bin measurements in calculator signatures

[ADR-0025](../../adr/0025-readable-keys-and-bin-values.md)

## Reproduction

An eager transformed sum became [3, 4] instead of [1, 3] after replay. A NaN fill missed the apply cache. The last radial bin counted both stars when the parent selection contained one.

## Decision

Keep ordered active queries in the constructor state, normalize string and sequence input, and lift them once to the product grid. Respect explicit empty fills. Scope each selection by its parent and use the canonical filter hash.

## Acceptance criteria

The lazy hash stays unchanged. Eager and lazy hashes differ. Replay measures in the original frame. Both root-first and subset-first counts agree with their particle sets.

## Verification

`python -m pytest -m "not data and not slow" tests/test_bin_signature.py tests/test_saved_bins.py tests/test_pipeline_branch_scopes.py`

[Handoff](handoff.md)
