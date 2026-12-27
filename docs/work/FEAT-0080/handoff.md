## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 02:38 +08:00 — Codex @ Windows

- State: in-progress
- Done: created a separate worktree from f44e876, implemented the two native sweeps, ImageData and the registered ImagePlan operation. Added ADR-071, user guides, a comparison script and regenerated the API catalogue.
- Next: complete the repository checks and request human review.
- Commands: uv sync --frozen --all-packages --all-extras, python -m pytest tests/test_fit_isophotes.py tests/test_fit_isophotes_post.py, python scripts/refresh_disclosure.py, uv run --no-sync --with photutils==3.0.0 python benchmarks/compare/fit_isophotes.py --repeats 5
- Failing test: the first measured and planned calls raised AttributeError. Flattened discs at PA 0.4 and 1.56 exposed oscillation and overshoot. A PA crossing zero reversed the sign of order three. Scaling intensities by 1e-180 or 1e180 defeated unscaled sums of squares. All 41 new cases passed after the corrections.
- Blockers: human review is needed before merging the proposed native decision.
- Files: cpp/image/isophotes.cpp, pynbodyext/imaging/image/_ellipse.py, pynbodyext/imaging/image/data.py, pynbodyext/calculate/bins/images.py, pynbodyext/extensions/image_posts/morphology.py
- Env: Windows, MSVC 14.44, CPython 3.11.15, NumPy 2.3.5, pynbody 2.8.0. Photutils 3.0.0 ran in an isolated uv environment for comparison only.

## 2026-12-27 02:46 +08:00 — Codex @ Windows

- State: review
- Done: synchronized the branch with 4975026 after PR #155 and rebuilt the extension and catalogue. The combined build passed 87 focused cases including all 41 new cases, the packaged catalogue check, Fast LIC and layer checks. The public examples executed and a fresh direct fit left both calculate and Matplotlib unloaded.
- Commands: ran the Makefile checks with the worktree uv environment. Metadata, lock, Ruff, both mypy invocations, paired documentation, disclosure refresh verification and pre-commit passed. The scientific docstring audit found zero issues.
- Failing test: an earlier full run reached 7983 passed and 11 skipped with one failure in test_packaged_catalog_matches_sources_and_every_node_is_reachable after the fitting guide was added. Regenerating from the finished guides fixed it. The final fast selection passed 7919 with 11 skipped. The complementary data or slow selection passed all 71. Seven Fast LIC tests introduced by the base update were covered separately in the 87 focused checks.
- Evidence: after the base update, three timed calls per case reproduced 28/28 converged radii with 290 iterations for each implementation. Medians on the clean and noisy examples were 5.58 and 5.31 ms in C++ versus 1200.44 and 1150.36 ms for Photutils. Numerical differences matched the five-repeat comparison in the specification.
- Next: review ADR-071 and the gradient and coverage decisions in the pull request.
- Blockers: no local test failures remain. Human review is pending.

## 2026-12-27 03:20 +08:00 — Codex @ Windows

- State: review, [PR #156](https://github.com/wx-ys/pynbody-extras/pull/156).
- Done: revised ADR-071 and the acceptance criteria for a typed result. The version 2 Post and direct calls return IsophoteList. Indexing yields Isophote. Both support the 34 numerical attributes checked against Photutils 3.0.0, formal errors, plotting, retained sample locations and portable storage. Use a fresh plan for the new product.
- Failing tests: the prototype lacked IsophoteList, raised KeyError on integer indexing and had no plot method or geometry errors. Normalizing aperture coordinates initially excluded eight boundary pixels in a radius-13 circle and four for an axis ratio of 0.5.
- Checks: rebuilt the extension. All 51 focused cases passed, including masked arcs, independent covariance projection, extreme scales, aperture boundaries and unit-aware offline drawing. Ran the three examples in the guide and the comparison script. The metadata, lock, Ruff, both mypy checks, documentation, catalogue verification and scientific docstring audit passed. The full suite is running.
- Evidence: five warmed calls on each benchmark disc gave 6.44 and 7.83 ms in C++ versus 1168.14 and 1143.72 ms in Photutils 3.0.0. Rechecked angle and ellipticity uncertainties by SVD of the design matrix on each implementation's own samples. The benchmark now includes that check outside the timing loop.
- Next: record full-suite and CI results in the PR. Review the independent-sample approximation before using these errors for inference. The proposal requires human review before merge.

## 2026-12-27 03:25 +08:00 — Codex @ Windows

- State: review.
- Failing test: test_the_image_package_exports_its_public_api found two additional public names. The image layer shares its result types with the drawing namespace. Documented this in both specifications and added Isophote and IsophoteList to the exact export set. No existing names or assertions were removed.
- Checks: all 197 tests covering the solver, profile, replay, public names, class identities, annotations and package guides passed. A separate interpreter restored compressed JSON for a profile, a valid ring and a failed ring with the native module and Photutils disabled. It preserved physical units and drew the saved ellipses.
- Next: see PR #156 for the full local run and hosted results. Human review of ADR-071 remains pending.

## 2026-12-27 04:03 +08:00 — Codex @ Windows

- State remains review for PR #156 and proposed ADR-071.
- Red tests exposed underestimated errors when interpolated samples shared pixels, near-circular fits reaching their iteration limit and a shallow noisy gradient returning code 5 instead of recovering after a longer measurement.
- Post version 3 projects sparse bilinear weights onto the fitted modes, accounts for shared pixels across the gradient rings and switches to two shape components near circularity. A weak gradient can trigger a second measurement at twice the distance. Stored profiles retain the original errors.
- Rebuilt the extension for CPython 3.11 and 3.12. All 225 solver, image API and guide tests passed on the final build. Metadata, lock, Ruff, mypy, documentation, catalogue and scientific docstring checks passed. The full suite started before the last gradient refinement. See the PR for final test details.
- Rechecked the analytic benchmark against Photutils 3.2.0 and compared both C++ versions and the reference on identical local maps. Kept private maps, timings and figures out of Git. See the paired specifications for public benchmark evidence.
- Human review should cover the near-circular transition and the conditional nature of the formal uncertainties.

## 2026-12-27 04:20 +08:00 — Codex @ Windows

- State remains review for PR #156. ADR-071 covers the version 4 recipe and the response of the mean to a geometry refit.
- Initial failures included unexpected method and sampling arguments, missing int_err_fit and missing method metadata after storage. A fixed angle at zero ellipticity could repeatedly select an impossible negative shape correction.
- Exposed separate geometry and sampling choices, a damped fallback for slow fits, valid-only nearest selection and fitted mean errors. Reuse angular terms and sparse pixel slots. Keep the harmonic basis on detached results.
- All 113 focused tests passed, including dense noise projections, partial locks, masked arcs, known shapes and plan replay. Both mypy runs, Ruff, metadata, lock, documentation, catalogue and scientific docstring checks passed after regenerating the catalogue. Repeated the analytic comparison against Photutils 3.2.0 and all local map comparisons, with identical inputs for each solver.
- The previous full run passed 8034 tests with 11 skips, with the final gradient retry tested separately. The version 4 full run is in progress. One additional noisy-disc test was run separately after collection. Check PR #156 for final counts. Await human review before merging.

## 2026-12-27 — Codex / Windows

- State: done
- Merged PR #156 at `26bbb9c` after review. The full run passed 8068 tests with 11 skips and the five hosted jobs passed.
- Rebuilt the local main checkout and passed 129 focused tests. Verified the saved comparison columns and the default profile.
- Next: track the CPU and threading follow-up in TASK-0033. Keep this item through retention.
- Blockers: none.
