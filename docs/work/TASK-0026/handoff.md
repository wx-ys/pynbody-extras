## 2026-12-25 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-25 21:14 +08:00 — Codex @ Windows

- State: in-progress
- Done: Recorded the maintainer's selection of option B in ADR-068. Isolated the six host families and kept both independent calculator groups explicit. Centralized particle inputs, separated numerical kernels and removed obsolete readers. Documented the required database tables, qualified post names, field grammar, current file tags and native interfaces.
- Failing test: The initial detached-operation probes reproduced six failures, including the eager multiband, scene, PPV, measurement and calculator imports and a single-consumer shared helper. Other regressions exercised partially published fields, duplicate and irreversible dictionary keys, missing recipe leaves, mutable borrowed buffers and current density names rejected on read.
- Commands: Ran cold-process probes, registration and storage tests, mypy with and without the project plugin, Ruff, route and catalogue checks, and the MSVC/OpenMP gravity tests. Built a clean core wheel after isolating the previous build directory. Ran the repository suites with data, SQLite and a separate temporary PostgreSQL server per run.
- Evidence: Compared the package and native binaries at a701147 and this branch in separate processes. For an identical 2,048-star sample (NumPy default_rng seed 230065), compared 11 recipe keys, JSON signatures and hashes after reconstruction and 42 numeric outputs. A second pass compared 66 outputs including saved spin profiles, weights, masks, empty bins, axis edges and adjacent float32/float64 boundary values. On Gadget subhalo 0 at snapshot 103 (15,682 particles) and AREPO agora_100 (347,413 particles), compared another 69 outputs following the frames and gas sound speed in test_bin_radial_science.py. All 177 unit labels, shapes, dtypes and byte strings matched their references. All 164 derived column declarations matched. The operation inventory lost only value.as_volume.
- Next: Record the final suite, distribution and documentation results and link the pull request.
- Blockers: none
- Files: docs/adr/0068-scientific-inputs.md, pynbodyext/, cpp/measurements/, tests/, scripts/, benchmarks/compare/
- Env: Windows CPython 3.11.15, pynbody 2.8.0, uv-managed project environment.

## 2026-12-25 21:18 +08:00 — Codex @ Windows

- State: in-progress
- Done: Verified all 474 Python files and all packaged resources against the source tree in the rebuilt Windows wheel. Ran 270 tests against the extracted package with 468 package modules including the native binary loaded from that directory. In a separate wheel copy, adding one file in each host discovered six probes, retained all five colliding qualified post names, and skipped private helpers and both explicit calculator groups.
- Commands: Built pynbodyext-core with uv. Ran the same 177 comparisons against the wheel. Repeated the real-data runs in paired processes with PYTHONHASHSEED set to 0, 24 and 125. Each pair matched exactly. Across different hash seeds the order of the cm and a factors in the printed surface-density unit varied on both versions. Array bytes and physical units were unchanged.
- Failing test: A concurrent check caught the offline catalogue during guide edits. Regenerated it, ran refresh_disclosure.py --check and reran its source comparison against the final wheel. All passed.
- Next: Finish the unfiltered and marker-separated runs before committing.
- Blockers: none
- Files: docs/volume_rendering.md, docs/volume_rendering.zh-CN.md, pynbodyext/_disclosure.json.gz
- Env: Windows CPython 3.11.15, MSVC with OpenMP.

## 2026-12-25 21:24 +08:00 — Codex @ Windows

- State: review
- Done: Completed P0–P5. Verified the unfiltered suite, then both marker partitions against the final documentation and generated catalogue. No historical data was migrated.
- Commands: pytest with data, slow cases, SQLite and temporary PostgreSQL passed 7,583 tests in 862.61 s. The fast partition passed 7,512 in 629.93 s. The data or slow partition passed 71 in 116.02 s. The 13 warnings concerned the SQLite WAL version, an empty selection and a pynbody deprecation. The build tests require access to the local uv cache.
- Checks: sync_distribution_versions.py --check, uv lock --check, Ruff, mypy with and without the project plugin, check_docs.py, refresh_routes.py --check, refresh_disclosure.py --check, git diff --check and native gravity tests all passed. Verified the wheel's 477 source and resource files. Linux and macOS were not exercised.
- Next: Submit the implementation for integration into main.
- Blockers: none
- Files: TASK-0026 and ADR-068, implementation, tests, bilingual guides and generated files
- Env: Windows CPython 3.11.15, pynbody 2.8.0, MSVC/OpenMP.

## 2026-12-25 21:26 +08:00 — Codex @ Windows

- State: done
- Done: Implementation d4dc2c5 passed all repository hooks and was submitted in [PR #145](https://github.com/wx-ys/pynbody-extras/pull/145) against a701147. The closing commit records the PR and verification without changing the tested package.
- Commands: Ran the work index generator and documentation checks. Confirmed that only the work item and its index changed since the tested commit.
- Next: Retain this work item for the repository retention period.
- Blockers: none
- Files: docs/work/TASK-0026, docs/work/INDEX.md
- Env: Windows CPython 3.11.15.
