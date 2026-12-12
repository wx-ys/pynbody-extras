# TASK-0004 — Consolidate implementation ownership and enforce package boundaries

## Scope and acceptance

Start from the existing PR #61 contents. Preserve public imports, scientific results, units, ordered particle identities, aliases, stored bytes, error boundaries and optional dependency behavior. Establish one implementation per operation, migrate every affected caller, test observable behavior and retire duplicate paths in the same commit.

- Enumerate every Python module and its runtime dependencies. Exercise the existing import order, lazy boundaries and startup cycles on realistic failure cases.
- Compare repeated SQL reads and selection decoding at the level of one operation. Preserve independent transactions, validation, live handles and recovery.
- Align image pixels once per operand, keeping geometry and masks intact. Keep force and potential conversions separate where semantics differ.
- Keep contributor tooling in sync. Record ownership, decisions requiring scientific or architecture review and exact validation results in the [handoff](handoff.md).

Each batch needs a failing regression, focused checks and independent review. Run the repository checks together after integration. Keep unresolved decisions separate from safe changes.
