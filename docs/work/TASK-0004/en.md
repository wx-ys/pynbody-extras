# TASK-0004 — Consolidate implementation ownership and enforce package boundaries

## Scope and acceptance

Start from the existing PR #61 contents. Preserve public imports, scientific results, units, ordered particle identities, aliases, stored bytes, error boundaries and optional dependency behavior. Establish one implementation per operation, migrate every affected caller, test observable behavior and retire duplicate paths in the same commit.

- [x] Enumerate every Python module and its runtime dependencies. Exercise the existing import order, lazy boundaries and startup cycles on realistic failure cases.
- [x] Compare repeated SQL reads and selection decoding at the level of one operation. Preserve independent transactions, validation, live handles and recovery.
- [x] Align image pixels once per operand, keeping geometry and masks intact. Keep acceleration and potential conversions separate where semantics differ.
- [x] Keep contributor tooling in sync. Record ownership, decisions requiring scientific or architecture review and exact validation results in the [handoff](handoff.md).

Each batch needs a failing regression, focused checks and independent review. Run the repository checks together after integration. Keep unresolved decisions separate from safe changes.

## Review outcome

[Architecture and ownership](../../design/architecture.md) · [ADR-029](../../adr/0029-implementation-ownership.md) · [Red/green evidence](handoff.md)

The package graph, startup rules and deferred cycles now share a scanner. The package tests run in the existing cross-platform job. Repository reads, process-local bindings, image alignment, gravity preparation, logging and work-item management have one owner per operation. Public imports, calculator hashes, database schemas and native algorithms remain unchanged.

## Second pass

The seven follow-up commits preserve catalogue revision bytes and typed IDs, reuse checked metadata within each operation and keep particle weights independent of the binning solver. See [ADR-029](../../adr/0029-implementation-ownership.md) for the rules and [the handoff](handoff.md) for differential tests and measured costs.

## Findings at review

See [current priorities](../../design/README.md) for the follow-ups. The table records evidence at review.

| Priority | Evidence and decision | Acceptance for a follow-up |
| --- | --- | --- |
| [BUG-0018](../BUG-0018/en.md) · Scientific | In `gravity/pyn_gravity.py` the tree helpers set leaf capacity and multipole order on construction. `gravity/base.py` subsequently uses method defaults. A 64-particle seed-3 probe with 63/1 built 8/3. Passing 63/1 directly to the method changed raw potential by up to 0.001692214 in that case. | Decide constructor versus method precedence and reproducibility policy. Compare direct/tree convergence, caller overrides and saved results before changing numerical outputs. |
| [BUG-0020](../BUG-0020/en.md) · Display | For a 2×2 image with values −1, 2, 3, 8, linear `draw`, `imshow` and `pcolormesh` return limits (−1, 8) even for `symmetric=True` or explicit (−3, 4). `draw_image` resolves a scale before the concrete draw call resolves it again. | Choose precedence for explicit norms, one-sided limits and symmetry. Verify artists, color bars and log scales together before changing figures. |
| [BUG-0019](../BUG-0019/en.md) · Particle semantics | The family-mask limitation in [FEAT-0029](../FEAT-0029/handoff.md) applies with and without the scoped cache. | Decide family-specific field derivation and versioning. Compare gas fields, units, membership order and cached measurements on the Gadget fixture. |
| [SPIKE-0003](../SPIKE-0003/en.md) · Catalogue registration | A local four-particle fixture with 1, 2 and 4 halo IDs required 13, 16 and 22 SELECTs. Repeated registration still opened one immediate transaction per ID. | Decide whether failures should keep the already registered prefix or roll back a page or the entire inventory. Before batching writes, test conflicting hosts, retries, two writers, original ID order and an error partway through registration. |
| [SPIKE-0004](../SPIKE-0004/en.md) · Architecture | Eight existing same-layer deferred cycles, no explicit startup cycle. Database still relies on ORM internals for transactional input creation, validation and load preparation. | Review each component in `python tests/import_graph.py --cycles`. For each split, preserve lazy imports and transactions, then shrink the inventory. Keep read-only checks and recovery across reopen. |
| [TASK-0005](../TASK-0005/en.md) · Core | An exact AST comparison of function bodies with at least five source lines after docstrings found one duplicate pair, the two HTML renderers’ `block` dispatch in `core/calculate/display.py`. Shorter `blocks` loops and parameter resolution in node filters and properties also merit review. | Review a single dispatch under the core guardrail. Keep sanitizer restrictions, escaping, drilldowns and custom node behavior. Preserve separate output policies. |
| [SPIKE-0005](../SPIKE-0005/en.md) · Identity and storage | Logical snapshot v1 tuple layout is read across runtime, sample and ORM. `ValueCodec._decode`, Study export, selection-frame replay and result discovery are the highest-risk branching paths in their respective areas. | Review layout ownership and representative historical fixtures before editing. Keep validator policies separate. Check typed identities, aliasing, malformed payloads, digest stability and errors. |

## Verification

Windows, CPython 3.11.15 and pynbody 2.8.0. The clean fast baseline passed 2,114 tests. The second pass reached 2,180 fast passes with seven optional skips and eight deselections. With pandas 3.1.2 and both official OSF packages available, unfiltered pytest passed all 2,195 cases, including distribution builds. The only warning was the existing empty ParamSum selection. Package Ruff, mypy across 151 modules, lock and metadata checks, bilingual documentation and both quickstarts passed.

## Outcome

The [PR checks](https://github.com/wx-ys/pynbody-extras/actions/runs/48990432537) and [post-merge checks](https://github.com/wx-ys/pynbody-extras/actions/runs/48991651037) passed on Windows, Ubuntu and macOS. Hosted runs exclude external data. The Windows run above includes both official fixtures.

[PR #62](https://github.com/wx-ys/pynbody-extras/pull/62)
