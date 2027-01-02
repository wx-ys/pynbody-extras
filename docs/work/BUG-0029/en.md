# BUG-0029 · Restore temporary measurement frames on every exit

[Handoff](handoff.md) · [Pipeline scopes](../../adr/0022-pipeline-transform-scopes.md)

## Scope and reproduction

L15.42 stage 1B, E01, E09, C06, C11, D16 and D17. A measured x sum on [1, 2, 4] kpc is 7 kpc and a shift by −1 kpc gives 4 kpc. Adding the two measurements can yield 8 instead of 11. A failure inside the measurement, bin evaluation or a progress callback can leave a shifted snapshot. A float32 translation by 74,000 kpc can erase small separations even after inverse arithmetic. Rotation can fail after writing only some fields.

## Decision and acceptance

- [x] The engine owns temporary measurement transforms from entry through materialization on every route. Preserve explicit retention and transfer a successful standalone transform handle to its caller. Test both expression orders, caching, observation, batch, postprocessing and interrupts.
- [x] Protect affected native fields before the first write, including partial rotation failures. Check exact entry values after a large translation and repeat an independent aperture measurement. Preserve the caller's outer frame.
- [x] Restore in reverse order even if a progress callback fails or the bin uses minimal evaluation. Preserve the original exception. If restoration cannot be established, stop sibling evaluation and prevent publication.

Keep scientific definitions, units and existing pinned records intact. Distinguish changed execution semantics from historical cached recipes. No change to periodic wrapping, global simulation identity, recovery protocols or concurrent access guarantees. Run focused fault injection, integration checks and the full suite.

## Implementation for review

[ADR-093](../../adr/0093-measurement-frames.md) defines ownership and restoration costs. The engine restores a group consuming a bare transform after the group finishes. Progress errors during unwinding remain secondary to the measurement error. The built-in translation and rotation paths keep the affected rows and handle partial writes. A failed cleanup stops the run. Verify or reload that input before reuse.

The `measurement_scope_version` field belongs to the execution node. Searches can still match the same ordered scope declarations. The revised expression gives 11 kpc, and the aperture after a large shift returns 1 solar mass. Pinned controls retain 8 kpc and 3 solar masses. The project owner delegated review decisions under the refactoring plan. Preserve fully retained chains on their original targets and prevent a caught restoration error from enabling more measurements. No independent human code review is recorded.

## Integration

Merged in [#189](https://github.com/wx-ys/pynbody-extras/pull/189) at `1ff98bd9`. The next independent measurement sees the original frame after success or a recoverable failure. See the [integrated checks](../../design/measurement-replay.md).
