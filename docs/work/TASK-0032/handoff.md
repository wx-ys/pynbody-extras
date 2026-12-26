## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 01:34 +08:00 — Codex @ Windows

- State: in-progress
- Done: Extended the existing ADR-038 image kernel without changing the public API or recipe. Fast LIC keeps two interpolation fractions and a tagged 32-bit cell per reachable sample, and retains each pixel's normalization mass. SSE2 processes vector components during tracing and pairs of noise samples during replay. Exact grid coordinates and tails use scalar reads. Both paths consume contributions in the original order.
- Done: Compared the f44e876 extension, a build with PYNBODYEXT_LIC_SCALAR defined and the SSE2 build. Reused the 098 gas, 099 gas and 099 magnetic projections at 320 by 240 and 640 by 480 with Hann and box kernels. The 864 public timings, 540 native replay timings and 96 memory checks all matched the old textures bit for bit. Both builds also matched 480 synthetic arrays, including masked inputs and edges.
- Done: With four threads the median speed ratios over twelve configurations were 1.14 for uncached calls and 1.29 for cache hits. The isolated SIMD replay ratio was 1.019 with some slower cases. On the 099 gas projection at 640 by 480, Hann replay via the public API went from 22.71 to 18.36 ms. Retained cache storage grew from 35.55 to 45.50 MiB. The Windows working set high-water mark for a fresh worker grew from 175.30 to 182.39 MiB. Simulation assets, scripts and measurement records remain outside the checkout.
- Next: Review the native change before merge. No PR or publication was requested for this follow-up.
- Commands: Rebuilt with uv run --offline --no-sync --with setuptools python setup.py build_ext and separate output directories. Checked the lock and distribution metadata, Ruff, both mypy commands, disclosure audit, generated catalogue, guide checks, work index and the full suite. The final build passed 7,964 tests with 13 warnings.
- Failing test: The five tests in test_lic_fast_simd.py initially failed on missing plan properties and the scalar replay option. A separate Windows UCRT probe exposed inconsistent weights with directed rounding. Using the stored nearbyint choices for both destination and distance fixed all four rounding modes. All 34 focused cache and Fast LIC cases passed on the corrected build.
- Blockers: None for local use. Other compilers and CPU targets were not tested. The new representation requires additional cache space.
- Files: cpp/image/lic_fast.cpp, tests/test_lic_fast_simd.py, both LIC and C++ guides, the generated catalogue and TASK-0032.
- Env: Windows, Intel Core i7-1360P, Python 3.11.15, MSVC 19.44, NumPy 2.3.5, pybind11 3.1.0, OpenMP 4 threads and OpenBLAS 1 thread.

## 2026-12-27 02:13 +08:00 — Codex @ Windows

- State: in-progress
- Done: Extended the previous local SIMD work in TASK-0032. Kept both double-precision interpolation fractions and encoded the cell displacement and three flags in one byte. Each line stores its first cell. The plan now accounts for 17 bytes per sample, 16 per segment, pixel normalization, batch capacity and the two bit planes used for large OpenMP reductions. A step outside the coding range discards the incomplete plan without interrupting the first render.
- Done: A 64-seed block uses 32-bit hit indices on cacheable grids. Its reusable scratch arrays occupy 12 bytes per candidate during replay and 20 bytes on the first render. Four disjoint pixel ranges consume their selected hits in increasing row, block and lane order. Small or sparse batches and single-thread calls reduce serially. The public batch binding still returns platform indices in the original shape.
- Done: Reused Halo 274 gas from 098 and 099 and the 099 magnetic projection at 320 by 240 and 640 by 480. Each used Hann and box windows. Both the historical 20-byte SIMD extension and the new extension used the same noise inputs. The 576 public timings, 864 native timings, 96 memory records and 864 controlled reduction measurements matched the reference before display transforms. Both builds also agreed on 480 synthetic images and passed four UCRT rounding checks. A standalone serial build without explicit SIMD reproduced the 12 measured fields and both noise seeds.
- Done: Median ratios across 12 cases were 1.05 for uncached calls, 1.03 for building the cache, 1.25 for hits and 1.23 for a new seed. Median reductions were 12.4 percent in retained cache and 3.3 percent in fresh-process peak working set. On 099 gas at 640 by 480 with Hann the public hit changed from 18.11 to 15.00 ms, retained cache from 45.50 to 40.00 MiB and peak working set from 182.86 to 175.47 MiB.
- Done: In separate processes the median raw replay time ratios were 1.04, 1.09 and 0.93 for one, two and four threads, respectively. Nine of twelve four-thread cases were slower. For a control experiment the old and new translation units were built as private test modules in the same process. Interleaving all six method orders gave 1.19 overall and 1.13 for switching only the reduction on one plan with four workers.
- Done: A separate four-thread rerun alternated public and native calls on each production plan. Four fresh processes per version with six pairs per case gave 1,152 additional exact results. The median speed ratios were 1.21 for native replay and 1.16 for public hits. The 098 gas Box case at 320 by 240 slowed slightly. Keep both measurements when judging thread scaling.
- Next: Review the kernel before merging. No publication requested for this iteration.
- Commands: Rebuilt with uv run --offline --no-sync --with setuptools python setup.py build_ext --inplace. All 70 focused tests passed. The 11 SIMD and plan tests passed separately with OMP_NUM_THREADS at 1, 2 and 4. Distribution metadata, lock, Ruff, both mypy commands, work index, packaged catalogue and disclosure audit passed.
- Failing test: The 128 by 192 storage test originally observed 3,652,312 bytes against a 3,188,410 byte ceiling. The new plan uses 3,152,666 bytes. The partitioned case checks repeated hits, masks, truncated paths, ties and edge fractions against ordered native batches.
- Commands: The full suite passed 7,965 cases with 13 warnings and one failure. The archive index render case hit Windows error 5 while replacing INDEX.md in its temporary fixture. All 37 work item and guide tests passed on rerun. The original failing case passed again in isolation after the suite finished. No change was made to the archiver or its tests.
- Blockers: None for local use. Timings are machine dependent. Cross-platform CI has not been run on these local changes.
- Files: cpp/image/lic_fast.cpp, tests/test_lic_fast_simd.py, the C++ and LIC guides in both languages, disclosure catalogue and TASK-0032. Scientific inputs and measurement files remain outside the checkout.
- Env: Windows x64, Intel Core i7-1360P, MSVC 19.44, Python 3.11.15, NumPy 2.3.5, pybind11 3.1.0, OpenMP and single-thread OpenBLAS.

## 2026-12-27 02:16 +08:00 — Codex @ Windows

- State: review
- Done: Prepared the Fast LIC interpolation, compressed plans and ordered parallel reduction for review together. The base is the merge of PR #153.
- Next: Check the compiled extension across platforms, merge the reviewed changes and synchronize main.
- Commands: Checked origin/main, the work index, documentation and the staged patch.
- Failing test: The earlier storage regression and its passing result are recorded above.
- Blockers: None known.
- Files: TASK-0032, native Fast LIC, parity tests, user and native guides and the generated catalogue.
- Env: Windows x64, Python 3.11.15.

## 2026-12-27 02:18 +08:00 — Codex @ Windows

- State: done
- Done: Linked the implementation and verification evidence in [PR #155](https://github.com/wx-ys/pynbody-extras/pull/155). All five acceptance criteria are covered. The current source and tests are in commit 9703c74.
- Next: Refer to the PR for checks on the final revision and the merge commit.
- Commands: Regenerated the index and checked the paired work items. The earlier entries record the build, tests, timings and memory measurements.
- Failing test: The interpolation interface and cache storage tests now pass. The isolated Windows archive fixture also passed on rerun.
- Blockers: No open implementation issues.
- Files: TASK-0032 and the generated work index.
- Env: Windows x64, Python 3.11.15.
