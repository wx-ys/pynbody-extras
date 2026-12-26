## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — Review on Windows

Continues [FEAT-0062](../FEAT-0062/en.md) on its open review branch. [ADR-052](../../adr/0052-adaptive-and-spectral-observations.md) documents the new contract and requires human review. No changes to the dependency set or persisted custom spectra.

### Red to green

- The leaf extension initially had no `leaf_segments` entry point. The original scalar traversal count is now tested with the fallback selected explicitly. Native tests independently check geometry, parity and shared traversal.
- The initial reconstructed statistics run had nine failures against the previous rejection. The changed requirement enables those modes. Check isolated extrema, clipped plateaus, large offsets, positive weight support, shared reductions and the fallback implementation.
- APEC imports initially failed and the camera test lacked `viz.xray_maps`. A second failing test exposed inconsistent parsec and kpc inputs in the snapshot example. Both guides now exist and the broken-link checks pass.

### Validation

- Rebuilt the extension locally with MSVC and OpenMP, CPython 3.11.15. The standalone C++ gravity suite passed using MSVC. Distribution checks, offline uv lock validation, Ruff, both mypy invocations and docs checks passed.
- Initial full run passed 5,014 tests. Final disjoint runs passed 4,946 fast tests and 70 data or slow tests after two additional cases. Focused tests passed 89 cases. Existing warnings concern SQLite and an empty fixture. Both X-ray guide examples ran with the real v3 table.
- On one split zoom snapshot, 8,583 leaves and 64² rays gave identical column density, mean temperature and peak depth. Median observation time fell from 1.414 s in Python to 9.86 ms with the native traversal on this machine. Tree construction and file access were excluded. The aligned 512² column recovered the selected mass.
- The 401² reconstructed comparison retained all 16 neighbors for every hit generator. Twelve independent quadrature rays from a larger input selection agreed to 2e-14 km/s in dispersion and 6e-15 kpc in peak depth.
- The external yt 4.4.4 check used isolated unyt 3.0.4. APEC v3 band emission agreed to 1e-12 in energy. Photon rates differed by 4.5e-8 relative due to the keV conversion constant, or less than 1e-12 with a common constant. Camera tests include dimming, solid angles, dark rays and physical masks. No real observations or instrument response calibration were used.

Linux, macOS and live database services remain untested. Inspect the optional extension and physical conventions before merging. Private products and the external table are outside version control.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #104](https://github.com/wx-ys/pynbody-extras/pull/104) merged on 2026-12-23 at [`a3c5468`](https://github.com/wx-ys/pynbody-extras/commit/a3c5468a138f89d9c88b0bb1cf7ed1e89168fcd0).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
