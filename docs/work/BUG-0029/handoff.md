## 2027-01-01 — Stage 1B

- State: in-progress
- Baseline: #188 merged at e28811a5. All five hosted jobs passed. The one obsolete language check in the local full run passed after a test-only fix. The optional pandas modules passed separately.
- Decision: Extend temporary measurement ownership beyond Pipeline. Keep successful direct handles under caller control. Protect native writes and keep required cleanup independent of diagnostics.
- Next: Reproduce the six reviewed cases on the merged baseline before changing their owning paths.

## 2027-01-01 — Measurement frame implementation

- State: review
- Failing checks: 17 initial operand, postprocessor and interruption cases failed. Per-bin evaluation and progress failures left shifted particles. Large shifts lost aperture members and a partly written native rotation left incompatible fields. Later controls exposed error masking by end callbacks and a leaked handle in a standalone group with a bare transform.
- Done: The engine owns temporary frames through materialization. Direct transforms hand off successful handles. Reversion survives observer failure and preserves primary exceptions. Native shifts and rotations protect loaded target fields before entry. See ADR-093.
- Integration: The first version field polluted scope searches and folding a versioned scope into a short constructor dropped its identity. Moved the version to the owning execution node and kept wrappers with metadata explicit. A dependency check caught a new import cycle, removed by declaring frame requirements on the nodes.
- Tests: 333 focused and integration tests passed with one optional pandas skip. All 101 tests in the six pandas-dependent modules passed with the optional dependency available. Old lifetime assertions now check default restoration or request explicit retention. Re-run the complete suite on the final code.
- Limits: Keep exclusive access to the root. Changed fields, converted units and late-loaded vectors use the native inverse. Inverse arithmetic for a direct handle after delivery belongs to pynbody. External custom apply hooks own writes before they return a handle. No new guarantee for periodic wrapping or concurrent writers.

## 2027-01-01 — Verification on the final implementation

- State: review
- Earlier full run: The scope query failed before moving the execution version to its wrapper. A fresh interpreter also read the new recipe format while the parent still had the earlier format loaded. Both checks passed together on the final code.
- Full coverage: Used the Makefile equivalents with the managed Python 3.11 environment. The fast selection passed 10,564 tests with 11 optional pandas skips and two warnings. The complementary data or slow selection passed 76 tests with two warnings. The selections total 10,651 tests. A separate run with pandas enabled passed all 101 tests in the six affected modules and the fresh-interpreter stability check, covering every skip. Counts overlap.
- Commands: `uv run --no-sync python -m pytest -m "not data and not slow"` and `uv run --no-sync python -m pytest -m "data or slow"`. Windows, local fixtures, no private simulation or external database.
- Checks: Distribution metadata, lock, Ruff, both mypy checks, package layering, new private imports, the 410-tool audit, generated catalogue and bilingual documentation passed. Regenerated the work index. A disposable clone produced the same active queue and passed the retention checks without removing unrelated records in this worktree.
- Next: Review ADR-093, the native storage and stack assumptions, performance on large snapshots and signature compatibility before integration. No independent human review or hosted checks for this branch yet.

## 2027-01-01 — PR #189 review

- State: review
- Decision: The project owner delegated review decisions under the approved plan. Adopt ADR-093 for temporary measurement frames. No independent human code review is recorded.
- Failures: A direct compound handle could undo an explicitly retained predecessor. Fully retained standalone chains could switch from a subset to the root while keeping their old recipe identity. An extension could catch a failed cleanup and keep measuring, and a failed direct cleanup could replace an earlier collected error. Reproduced nine failing cases across these paths.
- Done: Separate a reversible step from its retained predecessor. Keep the target and live views of fully retained standalone scopes. Check frame validity before lookup and after execution, including inside extensions. Unwind failed direct delivery against the original error and record cleanup diagnostics. Updated the transform API documentation.
- Verification: 392 targeted tests passed with one optional pandas skip. All 101 tests in the six pandas modules passed separately. On 100,000 synthetic float32 particles, three repeats each of translation, rotation and their chain restored positions and velocities exactly and preserved the next independent position sum. This control does not establish a production memory bound.
- Next: Verify the revised commit on the hosted matrix and check all remaining review threads before integration.

## 2027-01-01 — Review of native chain ownership

- State: review
- Decision: Keep each temporary native step on its own stack entry. The review's compound predecessor path occurs on direct delivery failure. A normal managed chain has no such predecessor link. Preserve edits through the native inverse and restore unchanged rows exactly. A failed fully tracked direct compound handoff rolls back to its entry values.
- Evidence: Verified each managed step consumes only its own backup, the outer handle stays active after a large float32 translation, and an edited field survives a two-step inverse. Added during-measurement assertions for the translation, the two target rows and both unaffected rows. Clarified enclosing Pipeline and output lifetimes in both languages. All 69 focused exit and restoration tests passed.
- Review boundary: The project owner delegated the decision. The checks above are automated and no independent human approval is claimed.

## 2027-01-02 — Codex / integration

Verified [#189](https://github.com/wx-ys/pynbody-extras/pull/189) (`1ff98bd9`) in the history of `1c9f09d0`. The integrated rerun passed [the transform exit safety tests](../../../tests/test_transform_exit_safety.py) and [the measurement frames tests](../../../tests/test_measurement_frames.py). Closed at the documented scope.
