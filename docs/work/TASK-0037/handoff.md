## 2026-12-28 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-28 — Codex

- State: review
- Done: reproduced the three notebook examples. Separated calculator inputs and scope from folded sections, preserved all declared leaf steps including repeats, and distinguished stored results and non-reconstructible recipes. Bounded grid, array and diagnostic previews. Moved static checks to Bin1D construction and migrated query-only examples. Regenerated the disclosure catalogue.
- Next: review the constructor migration, then integrate and regenerate shared outputs.
- Commands: ran the display, bin, result and replay tests, built the offline catalogue and checked the repository using the Makefile equivalents.
- Failing test: initial tests exposed late geometry errors, verbose axes and address-only saved grids. The new lazy-array test first blocked its own setup. It now instruments only rendering. A stale catalogue was refreshed and the sandboxed local Git clone was rerun outside the sandbox.
- Blockers: none for review. Rich output still contains the expanded reports. Browser heights depend on host styles and fonts.
- Files: see the promoted guides and tests in meta.json.
- Env: Windows, managed Python 3.11.15 with existing native binaries and local snapshot fixtures. At 640 CSS pixels in headless Chrome, the filtered property, nested frame and 25-bin radial grid changed from 389/254/608 to 101/100/124 pixels high. At 320 pixels the 12 examples retained the card width when opening each section.

## 2026-12-28 — Verification

- State: review
- Done: 540 final focused and integration cases passed. Seven valid recipes matched main at 3bc3dc1 for the full hash, signature JSON, pretty expression and dependency tree. Included the original right-nested chain, its scoped radial bin and all three ways of declaring bins.
- Next: review and integrate on main. The new construction requirement applies to discovery-only axes too.
- Commands: distribution version and lock checks, Ruff, both mypy checks, the fast suite, all pytest markers, disclosure refresh and check, and the work item index and checks against origin/main. With no Make executable, used uv run --no-sync python in the managed environment.
- Failing test: fast run 9,295 passed and 2 failed. Full run 9,370 passed and 1 failed. Regenerating the packaged catalogue fixed the fast run's stale guide check. Git for Windows could not create its MSYS process object for a local shallow clone in the sandbox in both runs. Both complete affected modules passed outside the sandbox, 62 tests. The long runs started before the final display refinements and extra regressions, covered in the final focused run.
- Blockers: none for review. Full suite reported 15 warnings from SQLite, the empty-selection example and upstream pynbody usage and HDF units.
- Files: tests/test_disclosure.py, tests/test_docs_work_items.py and the promoted tests.
- Env: same Windows environment, using cached build dependencies for the full run.

## 2026-12-28 — On-demand graph display

- State: review
- Done: bounded graph inspection before both notebook MIME formats. Rich and simple summaries list report attributes. Added nested auto, summary and full overrides. Kept raw repr stable for mapping-key order. Previewed long chains, grids and wide pipelines. Recorded failures remain visible and a partial cache hit rate cannot round to all or none.
- Next: review the automatic thresholds and use the notebook guide for exporting complete reports.
- Commands: ran the focused display, signature, contract and layering tests. Replayed the seven baseline recipes. Rendered actual cards in headless Chrome with 320 and 640 CSS pixels available. Compared warmed full and automatic MIME bundles in alternating order, excluding the first pair.
- Failing test: the first draft placed the chain count on single transforms. Mypy and two original transform tests caught it. Moved the count to TransformChain. An independent check found that changing raw repr could reorder calculator dictionary keys. A regression now re-encodes the signature in every mode.
- Blockers: none for review. Automatic limits estimate cost. Uncollected node errors still require a metadata scan. Explicit reports use the original builders.
- Files: calculate/display.py, nodes/_tree.py, nodes/mixins.py and composition types, bins/nodes.py, result/repr.py, notebook guides and promoted display tests.
- Env: managed Windows Python 3.11.15. HTML for 1,001 synthetic execution levels fell from 1,564,068 to 13,848 bytes. A three-star run with 1,000 output names and two execution nodes gave 250.8 versus 26.7 KiB for the recipe and result together. All 1,000 outputs were 6 Msol. Timings are local observations during concurrent test runs.

## 2026-12-28 — On-demand verification

- State: review
- Done: 9,312 fast and 9,386 full tests passed. Both suites began before the final row alignment, hit-rate and bin and chain previews. The final focused and integration run passed 550 cases including the two added regressions. All seven baseline identities, expressions and dependency trees still matched. IPython 9.19.1 formatted both requested MIME types, the individual execution tree and the selected node. The two simple summaries used 1,247 HTML bytes together.
- Next: ready for review on codex/compact-repr.
- Commands: Makefile equivalents for packaging, lint, both type checks, fast and full tests, disclosure refresh and verification, work index and bilingual documentation checks against origin/main.
- Failing test: none remaining. Regenerated the catalogue after the last source changes and checked it again.
- Blockers: none for review. The full suite had 15 warnings about SQLite, empty input, a deprecated pynbody function and HDF units.
- Files: same as above, plus the regenerated API inventory and packaged catalogue.
- Env: existing managed environment, local data and cached packages. Used the installed IPython formatter for the notebook check without adding it as a runtime dependency.

## 2026-12-28 — PR #178

- State: done
- Done: linked the verified implementation at 64fbd73 to PR #178 for integration at the owner's request. The work record and queue are the only changes since local verification.
- Next: confirm the final PR checks, verify the merged tree and fast-forward local main.
- Commands: compared the branch with origin/main, checked the diff and refreshed the work index.
- Failing test: none outstanding.
- Blockers: none known.
- Files: TASK-0037 and docs/work/INDEX.md.
- Env: Windows, managed Python 3.11.15.
