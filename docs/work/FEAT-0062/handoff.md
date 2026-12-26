## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — Windows validation and review

FEAT-0062 is ready for review. See [ADR-051](../../adr/0051-observation-diagnostics.md) for the proposed public contract. The additions reuse View, Scene, ImageData and the volume reducers. No runtime dependency on yt or change to the native extension is required.

### Failing evidence

- Importing the AREPO adapter and panel module failed. View lacked dispersion and effective weight. The existing tile reader rejected field selection. A measured leaf tree entered the ordinary Cartesian adapter. The transfer scan and browser entry points were absent.
- Malformed AREPO scaling metadata and inconsistent empty shards initially passed. An extreme sample weight could erase another histogram bin. A leaf scalar named `edges` interfered with the clip bounds. New tests exercise each case and reject corrupt split planes.

### Verification

- Windows, CPython 3.11.15, repository uv environment. Distribution versions, offline lock check, Ruff, both mypy commands, docs index and documentation validation passed. The fast suite passed 4,908 tests with 70 deselected. The final full suite passed 4,980 tests. The 10 warnings concerned the existing SQLite library version and a deliberately empty input.
- The four new test modules plus package guides and import checks passed 79 tests. Exercised pan, scroll, disconnect and pixel-to-ray selection with Agg. Ran the panel examples in both languages. Linux, macOS and live database services were not exercised.
- On a split cosmological zoom snapshot, region counts agreed with an independent read. The 401 by 401 gas example used a 22 kpc cube and 20,919 generators with a checked exclusion radius. Compared with a larger generator selection, absolute differences stayed below 3.1e-9 solar masses per square parsec for column density and 7.7e-9 km/s for velocity and dispersion. All six maps agreed exactly between tiled and ordinary projection. Reintegrating the largest-dispersion sightline reproduced its four scalar diagnostics. No private fixtures or products are required by the test suite.

### Review boundary

Review the View additions and the adaptive traversal adapter before merge. Leaf observations are eager and still traverse in Python. Extrema and dispersion require piecewise constant inputs. Detector previews sample one pixel per block. Quantitative work uses the unmodified, full-resolution maps. HDF5Storage verifies the entire pinned file by default. The example expects an explicit physical center and reference velocity.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #104](https://github.com/wx-ys/pynbody-extras/pull/104) merged on 2026-12-23 at [`a3c5468`](https://github.com/wx-ys/pynbody-extras/commit/a3c5468a138f89d9c88b0bb1cf7ed1e89168fcd0).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
