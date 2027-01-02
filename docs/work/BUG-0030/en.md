# BUG-0030 · Confirm managed results and recover one publication at a time

[Handoff](handoff.md) · [Publication](../../../pynbodyext/database/REFERENCE.md)

## Scope

L15.42 stage 1C covers W08, W11 and T01–03. Reproduce an interruption between durable payload and metadata confirmation. The same result is hidden from Database discovery but reusable through another SQL store. A separate repository can complete its Run with a different version. A pinned pending value can be re-saved, and re-saving a confirmed cache hit loses the member and frame observations. Recovering one receipt can finish every reuse of that version.

## Decisions and acceptance

- [x] Ordinary shared-store readers respect pending writes. Allow inspection of the pinned payload, flag its pending state and block re-publication. Preserve standalone store behavior and unrelated table prefixes.
- [x] Reserve managed Run completion for its owning operation. Reject unrelated, missing and conflicting receipts without metadata changes. Match input, recipe, pinned version, Run and reuse status.
- [x] Recover one exact operation with its receipt. Receipt-only recovery addresses the original producer. Repeated completion is idempotent and never finalizes later reuses. Test concurrent connections.
- [x] Preserve recorded member and frame evidence for an unchanged confirmed same-database copy. Record the parent and unavailable evidence for other copies. Do not infer new observations from an equal scalar. Offer alias binding without creating a measurement.

Maintain separate payload and metadata transactions. Preserve pinned history, typed identities and the standalone ORM contract. No changes to scientific calculations, retry scheduling or general storage migration. Run focused interruption and concurrency tests before integration checks and the full suite.

## Integration

Merged in [#190](https://github.com/wx-ys/pynbody-extras/pull/190) at `045a35bf`. An independent reader cannot reuse an unconfirmed result. Only a matching operation and version can complete recovery. See the [integrated checks](../../design/measurement-replay.md).
