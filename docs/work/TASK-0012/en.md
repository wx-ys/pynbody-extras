# TASK-0012 · Organize source files and separate English and Chinese guides

[简体中文](zh-CN.md) · [Verification](handoff.md)

## Scope

A contributor should be able to start from the [repository map](../../../README.md#repository-map),
choose a language, find a public name and follow it to the implementation and tests.
The package guides previously presented Chinese content at English default paths.
Runnable examples lived among documents and two measurement scripts imported a third to select a checkout.

## Acceptance criteria

- [x] Use English for default contributor and package guides. Preserve Chinese siblings, reciprocal links and two independent paths through the package tree.
- [x] Group public measurements by analysis task. Check the English and Chinese indexes against the actual objects exported from each module.
- [x] Introduce Python modules with English docstrings. Preserve package import paths, public names, stored recipe identities and scientific definitions.
- [x] Group executable analyses under [examples](../../../examples/README.md) and comparisons under [benchmarks](../../../benchmarks/README.md). Update current links and reproduction commands.
- [x] Run all three examples and compare all three measurement suites with pre-move results. Check standalone help, archived units and exact PPV comparisons.

## Implementation

The [properties index](../../../pynbodyext/properties/README.md) follows the same seven topics as
`properties.__all__`. Modules stay in their existing layers. Each measurement runner still accepts
`--source`, `--snapshot`, `--repeats`, `--save` and `--compare`. The isolated SQLite CI program
remains in `scripts/`. Historical decisions, generated bilingual work records and earlier
handoff commands retain their original format.

## Verification

See the [guide tests](../../../tests/test_package_guides.py), [comparison tests](../../../tests/test_measurement_benchmarks.py)
and [handoff](handoff.md).

## Outcome

The [package map](../../../pynbodyext/README.md) links to paired guides, implementation owners and focused tests.

[PR #91](https://github.com/wx-ys/pynbody-extras/pull/91) merged on 2026-12-21 (`a39852d`). [Verification](handoff.md)
