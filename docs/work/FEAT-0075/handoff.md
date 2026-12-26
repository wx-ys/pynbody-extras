## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-24 — Measurement choices across seven subjects

- Ready for local review on `codex/agent-api-audit`, based on `245d248`. The user requested local commits only. No issue, push or pull request.
- The [bilingual guide](../../agent/matrices.md) explains how to walk from a family to a goal and source, compare alternatives and follow the final operation and its upstream components. The matrix links to `Extension` for the five actions. A data gap alone does not justify a new measurement.
- The catalogue retains all ten original bar routes under their existing paths. Each route separates the initial `Inputs` from the final operation's `Parameters`. `Output` covers both returned products and yielded chunks. There are 198 distinct final entry names. API bodies use the installed text with explicit language fallback.

| Subject | Families | Goals | Input paths | Of which composed |
| --- | ---: | ---: | ---: | ---: |
| Dynamics | 10 | 31 | 46 | 9 |
| Gas | 15 | 38 | 55 | 7 |
| Catalogues | 8 | 20 | 34 | 6 |
| Histories | 6 | 15 | 26 | 7 |
| Projection | 13 | 31 | 57 | 10 |
| Fields | 10 | 24 | 47 | 15 |
| Statistics | 6 | 16 | 38 | 7 |
| Total | 68 | 175 | 303 | 61 |

- Red tests first exposed missing family links and selectors (23 cases) and missing authoring checks (13 cases). Follow-up failures covered extension guidance and the distinction between particle inputs and an existing cube. The compiler rejects duplicate keys, invalid targets, unexpected keys, and incomplete bilingual entries.
- Development checks exercised the 61 compositions using synthetic data or test fixtures. For example, a stellar disc measured with `FourierModes` and `BarStructure` yielded 3.5 kpc without requiring velocities. Additional checks distinguished a cancelling SZ signal from an empty map and verified `hardness=None` for nonstandard X-ray bands. Calibration for a new dataset remains the caller's responsibility.
- The regression tests in `tests/test_measurement_matrices.py` walk every path, remove each of the 1,185 required inputs in turn and reject each of the 316 prerequisites independently. The counts are per route. `ready` only covers declarations. Callers must verify the actual frames, samples, units and validity limits. The reader does not discover arbitrary runtime plugins, inspect arrays or run a planner.
- Run `uv run --no-sync python scripts/build_disclosure.py` after editing [matrix sources](../../agent/matrices/) or linked API documentation. Run the same command with `--check` to verify the 4,589-node catalogue.
- Windows, CPython 3.11.15, uv-managed environment. The unfiltered suite passed 6,605 tests. The fast suite passed 6,535 with 70 deselected. Both reported 13 existing warnings for SQLite WAL, an empty selection and an upstream angular momentum deprecation. Those runs began before the final input and output refinements. The final focused run passed all 157 tests covering the matrices, authoring, disclosure, API audit and package guides. Distribution metadata, lockfile, registry, inventory, catalogue, Ruff, mypy and documentation checks passed.
- An offline build produced the core sdist, core wheel and full metapackage wheel. `scripts/check_installation_artifacts.py pair` passed. In an isolated temporary installation with site packages disabled, all 13,485 section and language combinations round-tripped over 16,176 pages, and every matrix entry passed the declaration checks without loading scientific modules. With dependencies enabled, all seven subject examples ran and all 225 property exports resolved from the wheel. Linux and macOS were not tested.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 at [`36f0446`](https://github.com/wx-ys/pynbody-extras/commit/36f0446e555ac1fa7acdba14e773c1b0fcfb3285).
- Verification: Checked the merge against the paired acceptance record and the evidence above. [PR #146](https://github.com/wx-ys/pynbody-extras/pull/146) later replaced the route interface.

## 2026-12-26 · Historical links

- Files: [`docs/agent/matrices.md`](https://github.com/wx-ys/pynbody-extras/blob/36f0446e555ac1fa7acdba14e773c1b0fcfb3285/docs/agent/matrices.md), [`docs/agent/matrices`](https://github.com/wx-ys/pynbody-extras/tree/36f0446e555ac1fa7acdba14e773c1b0fcfb3285/docs/agent/matrices)
