# TASK-0004 — Consolidate implementation ownership and enforce package boundaries

## Scope and acceptance

Start from the existing PR #61 contents. Preserve public imports, scientific results, units, ordered particle identities, aliases, stored bytes, error boundaries and optional dependency behavior. Establish one implementation per operation, migrate every affected caller, test observable behavior and retire duplicate paths in the same commit.

- Enumerate every Python module and its runtime dependencies. Exercise the existing import order, lazy boundaries and startup cycles on realistic failure cases.
- Compare repeated SQL reads and selection decoding at the level of one operation. Preserve independent transactions, validation, live handles and recovery.
- Align image pixels once per operand, keeping geometry and masks intact. Keep acceleration and potential conversions separate where semantics differ.
- Keep contributor tooling in sync. Record ownership, decisions requiring scientific or architecture review and exact validation results in the [handoff](handoff.md).

Each batch needs a failing regression, focused checks and independent review. Run the repository checks together after integration. Keep unresolved decisions separate from safe changes.

## Review outcome

[Architecture and ownership](../../design/architecture.md) · [ADR-029](../../adr/0029-implementation-ownership.md) · [Red/green evidence](handoff.md)

The package graph, startup rules and deferred cycles now share a scanner. The package tests run in the existing cross-platform job. Repository reads, process-local bindings, image alignment, gravity preparation, logging and work-item management have one owner per operation. Public imports, calculator hashes, database schemas and native algorithms remain unchanged.

## Prioritized review queue

| Priority | Evidence and decision | Acceptance for a follow-up |
| --- | --- | --- |
| P1 · Scientific | In `gravity/pyn_gravity.py` the tree helpers set leaf capacity and multipole order on construction. `gravity/base.py` subsequently uses method defaults. A 64-particle seed-3 probe with 63/1 built 8/3. Passing 63/1 directly to the method changed raw potential by up to 0.001692214 in that case. | Decide constructor versus method precedence and reproducibility policy. Compare direct/tree convergence, caller overrides and saved results before changing numerical outputs. |
| P1 · Display | For a 2×2 image with values −1, 2, 3, 8, linear `draw`, `imshow` and `pcolormesh` return limits (−1, 8) even for `symmetric=True` or explicit (−3, 4). `draw_image` resolves a scale before the concrete draw call resolves it again. | Choose precedence for explicit norms, one-sided limits and symmetry. Verify artists, color bars and log scales together before changing figures. |
| P1 · Particle semantics | The family-mask limitation in [FEAT-0029](../FEAT-0029/handoff.md) applies with and without the scoped cache. | Decide family-specific field derivation and versioning. Compare gas fields, units, membership order and cached measurements on the Gadget fixture. |
| P2 · Architecture | Eight existing same-layer deferred cycles, no explicit startup cycle. Database still relies on ORM internals for transactional input creation, validation and load preparation. | Review each component in `python tests/import_graph.py --cycles`. For each split, preserve lazy imports and transactions, then shrink the inventory. Keep read-only checks and recovery across reopen. |
| P2 · Core | An exact AST comparison of function bodies with at least five source lines after docstrings found one duplicate pair, the two HTML renderers’ `block` dispatch in `core/calculate/display.py`. Shorter `blocks` loops and parameter resolution in node filters and properties also merit review. | Review a single dispatch under the core guardrail. Keep sanitizer restrictions, escaping, drilldowns and custom node behavior. Preserve separate output policies. |
| P2 · Identity and storage | Logical snapshot v1 tuple layout is read across runtime, sample and ORM. `ValueCodec._decode`, Study export, selection-frame replay and result discovery are the highest-risk branching paths in their respective areas. | Review layout ownership and representative historical fixtures before editing. Keep validator policies separate. Check typed identities, aliasing, malformed payloads, digest stability and errors. |

## Verification

Windows, CPython 3.11.15 and pynbody 2.8.0. The clean fast baseline passed 2,114 tests. The final fast run passed 2,150, with seven optional skips and eight deselections. Both isolated source-distribution tests passed separately. Ruff, mypy across all 151 package modules, lock and metadata checks, the bilingual ledger and both quickstarts passed. The unfiltered run stopped after 80 passes when the OSF proxy timed out.

## Verification still required

Run the six external-data cases with both OSF data packages, seven optional pandas cases and hosted operating-system jobs before claiming full compatibility. No remote publication or migration is part of this worktree.
