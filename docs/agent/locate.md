# Locate a change in the checkout

[简体中文](locate.zh-CN.md) · [Package owners](../../pynbodyext/AGENTS.md) · [Scientific contracts](disclosure.md)

Run [locate.py](../../scripts/locate.py) from the checkout. Search in English if you
only know the capability or contract. Then choose a qualified name or tool ID.

```sh
python scripts/locate.py --find "particle cache"
python scripts/locate.py calculator/AbundanceProfile
python scripts/locate.py calculator/SurfaceFlux
python scripts/locate.py surface_flux
python scripts/locate.py SavedResultRef --json
python scripts/locate.py TimelineView.cells_for_label
python scripts/locate.py post/image.smooth
python scripts/locate.py pynbodyext/database/study.py --limit 2
```

## Read and verify

1. Start with the nearest `AGENTS.md`, the matching contract section and the
   indicated source lines. Line numbers are inclusive. Follow a dependency by
   its qualified name. For an installed scientific definition use `disclose`
   with the tool ID and `section="Notes"`.
2. Run the proposed `tests` for the symbol, then the `integration` checks
   matched to callers or linked from local guides. Inspect each test's assertions. Add a failing
   case for the change and run the [repository checks](../../AGENTS.md).
3. Text shows four entries per group by default. Use `--limit` to adjust
   the preview and `--json` for every match before changing a shared contract.

## What the evidence covers

The [release catalogue](audit.md) supplies IDs, descriptions, roles and aliases.
The checkout supplies definition spans, direct dependencies, guide links and
test matches. For an unpublished symbol use its full definition path. A file
path forces module lookup if a callable has the same name. Refresh the
catalogue after changing public metadata.

`callers` identifies explicit import sites including re-exports, qualified
uses and possible instance attribute matches. The [import walk](../../tests/import_graph.py)
includes deferred imports and excludes type-only imports. Inspect receiver types,
dynamic registration, indirect calls and persisted recipes separately. Test
suggestions rank literal mentions and guide links. A missing hit cannot prove
the absence of callers or coverage.

For a shared change inspect `--json` and follow each affected helper. The `consumers` group
adds indirect paths explicitly linked beside the symbol in its local guide. Integration
suggestions put checks linked beside the definition or role first. Verify the actual
receiver and serializers on both sides of every format.
