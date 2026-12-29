## 2026-12-30 — Codex

- State: in-progress
- Done: verified the 91 prior stellar tests and scoped this revision to visualization of the existing kinematic decomposition.
- Next: exercise the measured and recipe paths, verify views and units, then run the regression suite and submit for review.
- Commands: uv run --no-sync python -m pytest -q tests/test_stellar_maps.py
- Failing test: none in the baseline.
- Blockers: none for implementation. Review the map API and scientific conventions before integration.
- Files: docs/work/FEAT-0091, pynbodyext/analysis/stellar_maps.py, pynbodyext/viz, tests/test_stellar_maps.py.
- Env: managed CPython 3.11 on Windows with headless plotting.

## 2026-12-30 — Codex

- State: review
- Done: added a registered map observation, recipe and scene access, a comparison figure and configurable map, colour and orbital panels. Reused the existing labels, proposals and fitted groups. Preserved the source coordinates and estimator definitions.
- Next: review the weighting and camera conventions in [ADR-083](../../adr/0083-stellar-maps.md). Track the full regression and compatibility results in [PR #180](https://github.com/wx-ys/pynbody-extras/pull/180) before integration.
- Commands: the two new test modules passed 46 cases including the final inclined detector check. The earlier integration selection passed 362. The fast run before that last test passed 9,444 with 11 optional skips and 74 deselections. The six affected table modules passed 101 cases with the optional dependency. Ran the example, all nine paired guide blocks, version, lock, lint, type, import, disclosure and documentation checks. Started the all-marker run including the inclined detector case.
- Numerical checks: compared eight fields against individual particle responses on 64 randomized detectors. Replayed saved measurements on local multi-family samples and checked mass and light against the full population and both detector cuts. No private images, data or individual measurements are included. The single-thread 256-column benchmark at one million synthetic stars gave median times of 0.69 s for the soft mass maps and 3.94 s for the full overview including a canvas draw. Traced peaks were 103 and 138 MiB respectively. Setup, fitting and file output are excluded.
- Failing test: two early cropped-view cases required bitwise density agreement after converting 2300 pc to 2.3 kpc. Roundoff in the pixel area changed a populated bin by less than 5e-16 in relative terms. Kept exact pixel occupancy, checked densities within eight machine epsilons and reran both cases.
- Blockers: no known visualization failure. The base has 18 expired work records. Their retirement is separate from this change. The standard documentation check reports the due items. Human review is pending.
- Files: the paired guides, decision, example, benchmark and tests in meta.json, analysis/stellar_maps.py, extensions/postprocessors/stellar.py and the stellar view adapters in viz.
- Env: Windows, managed CPython 3.11.15, headless figures, four computation threads for regression and one linear algebra thread. Timings use three warm repeats.
