# FEAT-0047 · Accelerate conservative deposition, particle groups and catalogue statistics

[中文](zh-CN.md) · [ADR-036](../../adr/0036-deposition-and-catalogue-reductions.md) · [Verification](handoff.md)

## Goal

Reduce the cost of particle and catalogue reductions while preserving discrete
conservation, selection boundaries, physical units and recipe identity.

## Acceptance criteria

- [x] Compare projected and three-dimensional SPH deposits against the original
  grid-centre tree. Exercise nonuniform and periodic cells, weights, signed
  components, unresolved sources and kernel boundaries.
- [x] Match friends-of-friends labels, counts, parents, leaves and sorted
  binding inputs. Include coincident particles and closed linking lengths.
- [x] Compare scalar and vector block statistics to the original NumPy merge.
  Include zero weights, extreme offsets, strided inputs, unit conversions
  and switches between aligned and unaligned blocks.
- [x] Preserve coincident distinct catalogue members, identity exclusions,
  directed and unordered pairs, weighted sums and all leave-one-region-out estimates.
- [x] Check the installation with and without native measurements. Measure
  complete public calls with identical inputs and record memory tradeoffs.

## Reproduction

Build the optional extension in the project environment. Run from the root
with the Gadget test snapshot available and use a new baseline directory.

```sh
git worktree add --detach .cache/groups-baseline 127a3ad
python -X utf8 benchmarks/compare/deposition_and_groups.py --source .cache/groups-baseline --save .cache/groups-before.npz
python -X utf8 benchmarks/compare/deposition_and_groups.py --compare .cache/groups-before.npz --save .cache/groups-after.npz
```

The script checks all recorded quantities and units. Native timings include
tree construction and bin assignment. See the [handoff](handoff.md) for
repeat counts, peak allocation limits, numerical comparisons and validation.

## Outcome

Native deposition, grouping and catalogue reductions were checked against reference calculations.

[PR #87](https://github.com/wx-ys/pynbody-extras/pull/87) merged on 2026-12-21 (`90be41e`). [Verification](handoff.md)
