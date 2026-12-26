# SPIKE-0004 · Handoff / 交接

## 2026-12-13 · Triage

- State: draft
- Done: Separated this review from PR #62. The evidence is in TASK-0004.
- Next: Compare `python tests/import_graph.py --cycles` with `--eager --cycles`. Choose one group and identify its caller and owner.
- Blockers: Agree on the scope before changing core behavior or dependencies.

## 2026-12-13 · Transaction and cycle review

- State: review. The runtime split requires a maintainer decision. No import exception requested.
- The two graph modes locate eight deferred components and zero startup components. The directed inventory in `test_package_layers_contract.py` covers 84 edges within them.
- `test_description_checks_replay_before_hierarchy_in_callers_transaction` confirms validation order. `test_typed_halo_replay_preserves_aliases_and_rollback` confirms rollback and a read-only reopen. The recovery suite covers failure before publication and replay without a second version.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #64](https://github.com/wx-ys/pynbody-extras/pull/64) merged on 2026-12-16 at [`21ae176`](https://github.com/wx-ys/pynbody-extras/commit/21ae1769ea451264bc74254953f10d173e4a423d).
- Verification: Checked the merge against the paired acceptance record and the evidence above. [PR #72](https://github.com/wx-ys/pynbody-extras/pull/72) implemented the engine move.
