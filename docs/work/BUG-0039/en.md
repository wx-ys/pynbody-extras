# BUG-0039: Make catalogue, environment, halo and event measurements reproducible

## Context

Phase 4, batch 6 implements the accepted L15.33–36 review on top of 86ec610f. See [ADR-103](../../adr/0103-catalogue-and-history-boundaries.md).

## Goal

Make physical sample selection, geometry, discrete halo boundaries and receipt reuse reproducible across equivalent inputs.

## Actual behavior

At a 100 pc caliper, 1 and 1.1 kpc fail to match. SFRs 530 and 53 give a quenched fraction of 0.5. Two physical 1 kpc profile values at different epochs stack to 1.5 a kpc. A mirrored companion at -0.2 in a box of side 100 is lost. Omitting a measured projection changes the dimension of density. Rotation selects 5.3 or 9 kpc for one halo. A 0.1/Gyr cut supplied as an array loses a recovery. Stacking v1 and v2 gives 3 or 9 depending on order.

## Expected behavior

Respect inclusive distance limits, strict activity cuts, per-row cosmology, measured geometry and pinned observations. Require an explicit choice for an ambiguous radius or version.

## Reproduction

```python
from pynbodyext.properties import star_forming_sequence

sample = star_forming_sequence([1e10, 1e10], [530, 53], [9, 11], reference=[True, False])
assert sample.quenched_fraction[0] == 0
```

## Non-goals

Keep overlap ties, gap semantics, SubLink mass ratios and ADR-076 boundary distinctions. No real-tree audit, native changes, storage migration or new estimator.

## Acceptance criteria

- [x] Physical profile stacks commute with row permutations. Equality and both sides of matching and activity limits are tested.
- [x] Direct and ranked density respect masked pc inputs. Mirroring preserves sphere, slab, rank and isolation decisions. Reject projection conflicts.
- [x] Find both rotated halo roots, keep the single-root path and record the choice in the recipe.
- [x] Preserve recovery, duration and gaps. Deduplicate identical observations and reject conflicting receipts, values or validity under both weightings.

## Design notes

Use per-row physical units and the original minimum-image coordinates. Resolve discrete spherical overdensity candidates before accepting a scalar. Compare saved identities before pooling event samples.

## Test plan

Replay the synthetic review cases before implementation. Run focused and integration regressions, repository checks and the full suite. Verify generated documentation.

## Outcome

The 100 pc control is selected and the tenfold SFR contrast is active. The two-epoch median is 1 kpc. At both signs of 0.2 the companion lies in the sphere and slab. Rank reuse inherits the projected area. A rotated two-root halo now requires a choice between 5.3 and 9 kpc. Equivalent thresholds recover the event at output 2. Repeated windows count once and a version conflict requires selection. VirialRadius and NeighbourDensity now use method version 1.

All 47 new cases and the 922 focused checks including them passed. Across 611 test modules, 11224 passed with 11 optional pandas skips, covered separately. Both old SQLite results remained readable. See the [handoff](handoff.md) for controls and limitations. No external PostgreSQL run or new real-tree audit.

## Open questions

Real-tree validation remains with TASK-0006.

## Integration

Merged in [#198](https://github.com/wx-ys/pynbody-extras/pull/198) at `d9a824ac`. Catalogue cuts, neighbour selections and event identities match the controlled histories. TASK-0006 retains the real-tree validation. See the [integrated checks](../../design/measurement-replay.md).
