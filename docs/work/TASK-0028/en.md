# TASK-0028 · Refresh the entry guides and reconcile the work archive

## Context

The root guide puts database use before installation. The science index misses worked examples and some decisions link to retired files. Merged changes still appear in the open queue.

## Goal

Give readers a short, runnable path from installation to measurement and make historical evidence easy to find.

## Acceptance criteria

- [x] Both languages cover installation, a first calculation, links to the current catalogue and all topical guides.
- [x] Check examples and local links. Distinguish implemented decisions from proposals and superseded workflows.
- [x] Reconcile the queue against merge and acceptance evidence. Keep unfinished validation visible.
- [x] Archive only eligible completed items with paired monthly rows pointing to a commit containing each full item. Preserve append-only logs and refresh the index and packaged guides.

## Test plan

Check navigation, run the examples, verify the archived files in Git and run the Makefile checks on Windows.

## Non-goals

No changes to scientific methods, public APIs or the retention policy.

## Outcome

The [entry guide](../../../README.md) now runs from a three-star snapshot through binning,
half-mass radius, a two-dimensional image and an offline catalogue query. The
[longer examples](../../particle_recipes.md) share a synthetic star, gas and dark matter snapshot.
The [science index](../../README.md) covers all topical guides.

The archive commit `af9e956` added 16 paired history rows against `b06fdef`. Separately,
61 merged items left the open queue after checking acceptance records. The
[identity decoder](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/SPIKE-0005/en.md) still needs a decision. The [real TNG check](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0006/en.md)
still needs reference data. See [verification](handoff.md).

[PR #147](https://github.com/wx-ys/pynbody-extras/pull/147) brings the archive and the updated guides together.
