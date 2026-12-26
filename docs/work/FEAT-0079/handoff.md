## 2026-12-26 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-26 22:44 +08:00 — Codex @ Windows

- State: in-progress
- Done: Implemented two-image midpoint LIC with seeded noise, Hann and box weights, registered masks and signed pixel spacings. Added Panel.lic and a replayable value.lic Post for one SavedBins or orthographic Observation. Rebuilt the catalogue. Executed both language guides.
- Done: Observed the central galaxy of the Halo 274 zoom at snapshot 099. The stellar angular momentum inside two stellar half-mass radii sets the vertical axis. At a 12 kpc depth, pixels with abs(X) < 10 kpc and 5 < Z < 20 kpc had median density-weighted radial velocity +154.6 km/s. The reflected region had -28.5 km/s. The median signs persisted at depths of 6 and 24 kpc. These are projected velocities, not fluxes. The public panel reproduced both numerical textures exactly. External results and input files are outside version control.
- Next: Maintainer review of the local implementation and examples. No issue or PR was published.
- Commands: uv run --no-sync python with scripts/sync_distribution_versions.py --check, Ruff, both Makefile mypy invocations, scripts/build_disclosure.py --audit-docs, scripts/refresh_disclosure.py and --check, scripts/render_index.py and scripts/check_docs.py. uv lock --check passed.
- Failing test: tests/test_image_lic.py first failed on the missing import, tests/test_panel_lic.py on AttributeError and tests/test_lic_post.py on a missing registry key. A shifted mask initially failed to raise. The first fast run passed 7777 tests and found two missing guide links. Both passed after updating the indexes. The full suite passed all 7850 tests with 13 warnings. The focused guide, layering, discovery and LIC run passed 88 tests.
- Blockers: none for local use.
- Files: pynbodyext/imaging/image/lic.py, pynbodyext/extensions/posts/lic.py, pynbodyext/plot/panels/layers.py, image exports, tests, paired LIC and vector guides, agent inventories and release catalogue.
- Env: Python 3.11.15, uv 0.13.9, pynbody 2.8.0, NumPy 2.3.5, SciPy 1.16.3.

## 2026-12-26 23:17 +08:00 — Codex @ Windows

- State: in-progress
- Done: Added Fast LIC with reuse of long paths, two-pass Enhanced LIC, OLIC and FROLIC through ImageData, Panel.lic and value.lic. Added unsteady_line_integral_convolution for registered velocity series. Physical time conversion supports SimArray clocks and per-frame masks preserve typed bin order and edges. Updated the paired guides and rebuilt the public catalogue.
- Done: Compared the same 80 by 60 kpc edge-on detector at 12 kpc depth on snapshots 098 and 099 of the Halo 274 zoom. Both use the 099 stellar basis and independent centres and bulk velocities. The 099 projection and both classic textures matched the previous experiment exactly. In the upper and lower apertures described above, 098 had medians +134.9 and +106.4 km/s. Only the two endpoint snapshots were measured. The 31 intermediate projected gas velocities follow linear interpolation over 136.488 Myr. The UFLIC illustration does not trace material elements. Magnetic components were only passed to steady algorithms.
- Done: Recorded 93 elapsed times across 320 by 240 and 640 by 480 detectors. Used three trials with fixed seeds per measurement. At 320 by 240 the 099 gas medians were 270.1, 159.6, 518.7, 260.2 and 12.8 ms for classic, fast, enhanced, olic and frolic. The 098 to 099 UFLIC sequence took 11.245 s for 32 intervals plus initial noise. Timings exclude input preparation and display. Replayed all 33 temporal arrays exactly after the clock and mask fixes. Local results, movie, arrays and scripts are outside the source tree.
- Next: Maintainer review. No remote publication.
- Commands: uv run --no-sync python with pytest, Ruff, both mypy invocations, distribution version check, documentation index and checks, disclosure audit, refresh and freshness check. uv lock --check passed. Ran all five code blocks from each language guide with supplied example inputs.
- Failing test: the new methods first raised TypeError for method. Five new regressions exposed incorrect handling of times with units, missing times and mask alignment. The full run passed 7,901 tests and reported one outdated catalogue after guide edits. After refresh, all 116 tests in the disclosure, LIC, image API and package guide rerun passed, including the five added regressions and the catalogue test.
- Blockers: none for local use. The temporal example is an interpolation between widely spaced measurements. Low-motion regions can show grid-aligned texture.
- Files: pynbodyext/imaging/image/{lic,_lic_core,_lic_fast,_lic_oriented,uflic}.py, image namespaces, panel and Post, LIC and image API tests, paired guides and generated inventory.
- Env: Windows, Intel Core i7-1360P, Python 3.11.15, NumPy 2.3.5, OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1.

## 2026-12-26 23:51 +08:00 — Codex @ Windows

- State: in-progress
- Done: Extended FEAT-0079 using the existing C++17 image extension under ADR-038. Shared bilinear sampling, midpoint RK2 walks, deterministic sliding-window hits, sparse disk drawing and ordered temporal scatter retain NumPy fallback per symbol. Python still supplies registration, units, masks and random draws. The Fast LIC seed-count test now observes the shared seed generator so the original cost bound applies to either backend.
- Done: Rebuilt with MSVC and OpenMP. Across three trials with NumPy, one and four native threads, all 279 timed calls agreed elementwise with pre-optimization arrays on this machine. Matched 8,294,400 values per configuration across 30 static maps and the 33-frame gas sequence. At 640 by 480 the five 099 gas medians with four threads were 311.8, 143.2, 642.6, 320.3 and 16.7 ms for classic, fast, enhanced, olic and frolic respectively. The 320 by 240 UFLIC sequence dropped from 11.872 to 1.237 seconds. FROLIC is serial. Timings exclude detector preparation and display. Another 64 measurements on the 099 gas map compared 4, 8, 12 and 16 threads with matching results. Results and reproduction scripts are kept outside the checkout.
- Next: Human review of the native kernels before merge. No remote publication.
- Commands: uv run --no-sync --with setuptools python setup.py build_ext --inplace --force, distribution version and lock checks, Ruff, both mypy invocations, disclosure audit/refresh/check, docs index and validation, pytest and a separate PYNBODYEXT_OPENMP=0 wheel build. The no-OpenMP wheel reproduced all six 320 by 240 gas cases. A blocked native import exercised the NumPy fallback.
- Failing test: new native tests first raised AttributeError for absent lic_trace, lic_fast_batch and lic_unsteady symbols. A first implementation accumulated a maximum difference of 1.41e-8 in long magnetic paths. A scaled magnitude with a fused multiply-add matched the local NumPy rounding. Final checks passed 7,930 tests in the full suite and 58 focused native and guide tests.
- Blockers: none for local use. Platform-specific floating-point implementations can still differ. The ongoing work item awaits review.
- Files: cpp/image/lic*.cpp, cpp/image/lic.hpp, cpp/bindings/module.cpp, numerical image adapters, installation smoke checks, LIC tests, paired C++ and LIC guides and generated catalogue.
- Env: Windows, MSVC 19.44, Python 3.11.15, pybind11 3.1.0, NumPy 2.3.5.

## 2026-12-27 00:17 +08:00 — Codex @ Windows

- State: in-progress
- Done: Moved Fast LIC scheduling, integration, convolution, ordered scatter and normalization into one C++ call under ADR-038. Kept the NumPy random draws and older batch fallback. Added a bounded, caller-owned LICCache for steady geometry on the numerical and panel paths. Dense methods share coordinates, Fast LIC retains reachable segments and FROLIC also checks droplet locations. UFLIC and recipe identity are unchanged.
- Done: Used a separate copy of the previous native build and the same Halo 274 projections for 098 gas, 099 gas and 099 magnetic fields at 320 by 240 and 640 by 480. All 360 main measurements matched the reference arrays exactly here. The 30 changed-parameter comparisons and 80 thread trials also matched. For Fast LIC at 640 by 480 with four threads the 099 gas medians in ms were 129.9 previous, 82.2 uncached, 99.3 first cached and 22.9 on reuse with 35.5 MiB retained. The corresponding magnetic values were 152.4, 99.4, 112.9 and 28.8 with 42.8 MiB. Ten successive gas renderings with changing seeds and windows took 1.553 s before the change and 0.361 s including first construction. Kept the measurements, scripts, figures and projections outside the checkout.
- Next: Human review of the native kernels before merge. No remote publication.
- Commands: Rebuilt with uv run --offline --no-sync --with setuptools python setup.py build_ext --inplace --force and built a separate PYNBODYEXT_OPENMP=0 wheel. Checked version and lock, Ruff, both mypy runs, disclosure audit and refresh, docs, installation, focused tests and the full pytest suite. Also tested fallback with the previous binary and with the extension unavailable.
- Failing test: The new tests initially raised ImportError for LICCache and AttributeError for lic_fast and lic_paths. The final build passed 144 focused tests and 7,955 full-suite tests with 13 warnings. The serial wheel matched 20 first and repeat calls on 099 gas and magnetic inputs.
- Blockers: None for local use. This work item awaits review. Timings and exact floating-point equality describe this machine.
- Files: cpp/image/lic.cpp, cpp/image/lic_fast.cpp, imaging/image/_lic_cache.py, LIC adapters, panel layer and image exports, native and public tests, installation smoke checks, paired guides and generated catalogue.
- Env: Windows, Intel Core i7-1360P, MSVC 19.44, Python 3.11.15, pybind11 3.1.0, NumPy 2.3.5. The main timings used four OpenMP threads and one OpenBLAS thread.

## 2026-12-27 00:22 +08:00 — Codex @ Windows

- State: review
- Done: The maintainer requested submission and merge of the LIC work following the implementation and performance report. Prepared the six methods, optional native kernels, tests and paired guides for review. Reused ADR-038 and ADR-056.
- Next: Check pull request verification, record the result and merge the reviewed revision.
- Commands: scripts/render_index.py, scripts/check_docs.py, git diff --cached --check and the project pre-commit hooks.
- Failing test: The missing LIC APIs, native entry points and cache were covered before implementation. The last local run passed 7,955 tests.
- Blockers: None known. Check the hosted workflow before merging.
- Files: FEAT-0079 and the LIC implementation, tests and guides listed above.
- Env: Windows and the uv-managed project environment.

## 2026-12-27 00:30 +08:00 — Codex @ Windows

- State: done
- Done: [PR #153](https://github.com/wx-ys/pynbody-extras/pull/153) implements all acceptance criteria. Commit 0e01e2c also rescales extreme finite components when their magnitude or reciprocal overflows. All 159 LIC, image export and guide checks passed after rebuilding. The rebuilt extension reproduced all 90 fresh, first-use and cached renderings across 30 measured maps, plus the 33-frame UFLIC sequence, with zero mismatched values.
- Next: Retain the completed item for the documented retention window. Refer to the PR for the final hosted checks and the [cross-platform run](https://github.com/wx-ys/pynbody-extras/actions/runs/51975359386) for the implementation revision.
- Commands: Rebuild the OpenMP extension, run pytest on the LIC modules, test_plot_image_public_api.py and test_package_guides.py, then run render_index.py and check_docs.py.
- Failing test: Four extreme-vector cases first failed for classic and Fast LIC at 1e-320 and 1.7e308. Each now passes with and without the native extension, including first-use and cached native paths.
- Blockers: None known.
- Files: cpp/image/lic.hpp, pynbodyext/imaging/image/_lic_core.py, tests/test_lic_native.py, paired work records and generated index.
- Env: Windows, Python 3.11.15, MSVC 19.44 and NumPy 2.3.5.

## 2026-12-27 00:40 +08:00 — Codex @ Windows

- State: done
- Done: The first Ubuntu P2 run exposed five exact comparisons between cached and direct dense convolution that differed by a few rounding units. Both paths now round the weighted sample before adding it, following NumPy's separate multiply and add. This prevents implicit multiply-add contraction from depending on inlining. Kept all equality checks intact.
- Next: See [PR #153](https://github.com/wx-ys/pynbody-extras/pull/153) for verification on the final revision, including the replacement cross-platform run.
- Commands: Rebuilt the OpenMP extension and ran test_lic_cache.py, test_lic_dense_plan_native.py and test_lic_native.py. All 39 passed locally.
- Failing test: [Ubuntu 3.11](https://github.com/wx-ys/pynbody-extras/actions/runs/51975359386/job/160699404956) found differences up to 5.64e-16 relative in those five tests. The original Windows full run passed 7,959 cases.
- Blockers: Check the revised commit on Ubuntu before merge.
- Files: cpp/image/lic.cpp and this log.
- Env: Windows, MSVC 19.44 with OpenMP.
