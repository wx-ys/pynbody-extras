## 2026-12-24 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-24 — Local blind evaluation and follow-up

- Ready for local review on `codex/agent-api-audit`. No issue, push, PR or external model service. Read [the report](en.md) for prompts, scoring criteria, limitations and reproduction.
- Baseline `da362c1` and changes `5551abc` and `8411024` preserve the exact A, B and C readers. The three independent contexts per round worked through an isolated JSON wrapper with installed wheels, one log per question. The checked-in request traces can be verified with `replay.py`. Response hashes and separately counted `o200k_base` tokens were verified for all 286 calls. No package dependency was added.
- A and B met the same 12 scientific criteria, including a correct stop for incomplete data. Four missing result details were addressed. B used 105 calls and 25,430 interface tokens versus A's 120 and 27,952. B exposed five heading translation errors and one missing family selector. All 105 requests work on the final wheel. Five invalid A requests still require the caller to separate evidence from sections or free text from exact identifiers.
- C used seven new problems across all subjects. Each decision passed review. Three Chinese queries needed an English retry. The final title and input changes put the expected paths in the top three on replay of all seven initial phrases. The new cooling-time options require the specific thermal energy and a separate electron input where appropriate. The installation now has 68 measurement families, 176 goals, 305 input paths and 4,592 catalogue nodes.
- First failures included nine missing search behaviours, six missing result or example contracts, seven incompatible section or selector calls and five Chinese retrieval or cooling prerequisites. Added `tests/test_discovery_search.py`, `tests/test_discovery_outputs.py` and `tests/test_discovery_reports.py`. In `probes.py` the two measurement implementations and both postprocessors ran on synthetic fixtures. The B postprocessor was renamed to coexist with A.
- Windows CPython 3.11.15, uv environment. B passed 6,550 fast tests with 70 deselected and 6,620 unfiltered tests. C passed 6,627 unfiltered tests. The suites reported 13 warnings for the local SQLite WAL version, an empty selection and an upstream angular momentum deprecation. The final label, gas example and five new test cases were checked separately in a 305-test focused run. Linux and macOS were not tested.
- Offline `uv build`, the paired installation check, the seven scientific workflows and all 225 property exports passed. With site packages disabled, all 13,513 section and language combinations round-tripped over 16,278 pages. All 305 paths resolved their API signatures and passed individual checks for missing inputs and failed prerequisites. Both B and C replayed without API errors. The full scientific validity of arbitrary data and unseen problem formulations remains for users to verify.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #132](https://github.com/wx-ys/pynbody-extras/pull/132) merged on 2026-12-24 at [`36f0446`](https://github.com/wx-ys/pynbody-extras/commit/36f0446e555ac1fa7acdba14e773c1b0fcfb3285).
- Verification: Checked the merge against the paired acceptance record and the evidence above. [PR #146](https://github.com/wx-ys/pynbody-extras/pull/146) later replaced the route interface.
