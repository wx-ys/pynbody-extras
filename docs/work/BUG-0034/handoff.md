## 2027-01-02 — Codex

- Start from main after #192. Use ADR-098 and the paired BUG-0034 criteria for this stage 4 batch.
- Next, check the analytic, order, clock and backend controls in the independent locked environment before implementation.

## 2027-01-02 — Local integration

- Decision for review in ADR-098. Keep the existing calculation and storage boundaries. A compiled potential now retains the measured fit, domain and central constraints. Integration checks initial, completed and saved positions. No continuous-time guarantee. The stellar timeline checks the first observation and observed birth interval for each ID. A gap still suppresses a transition. Gas transport checks per-particle budgets. Use the same group sums and percentile decisions across equivalent inputs.
- Reproduced 21 failures in 28 baseline cases after correcting the point-profile fixture. Extended the new tests to 35 cases. The earlier gap fixture assigned a later birth to a known ID. Keep it as a negative control and test the same gap topology on consistent dates. Historical recipe digests stay unchanged. Check both obsolete observation and obsolete bin versions.
- The first integration pass exposed a detailed light-cone path that still used a dot product, a Cartesian regression expecting its rounded result, and a new cross-package private import. Use the common signed reducer, retain the Voronoi reference and pass the native mass scale through the existing population reader. No change to per-particle chemistry and binned rate conventions.
- Windows, Python 3.11.15, pynbody 2.8.0 and NumPy 2.3.5. Used uv sync --locked --all-packages --all-extras and a fresh native build. Ran the Makefile checks via uv run --no-sync python. Ruff, both mypy passes, the import graph against origin/main, docs, package version and lock checks and the catalogue audit passed. 410 tools and 5187 nodes. Generated the open work index and kept unrelated expired items outside this change.
- 599 focused tests passed. Full pytest run with data and slow cases in four disjoint filename groups over all 600 modules. a-d 2325 passed, e-o 3003 passed, p-r 2163 passed, s-z 3376 passed. Total 10867 passed with 11 optional pandas skips. All 101 cases in those six modules passed separately with pandas 3.1.2. No external PostgreSQL, hosted OS matrix or private simulation data used in local verification.
- Next, review the version and impact table together with the boundary examples. The batch covers the listed cases only. Recompute from original inputs for the new classifications. Pinned measurements are historical evidence.

## 2027-01-02 — PR #193 review

- Three float32 cohort tests selected none of the expected 32 IDs in Gyr, Myr and dimensionless units. ParticleSample v1 retains a scale for each promoted scalar and the timeline maps it into each stacked column's units. Cohorts and migration recover the stored precision. Older promoted doubles require fresh samples or a known original migration unit. Native doubles remain doubles.
- Existing initial-state recording, full migration history validation and the declared linear spectral velocity map passed the new counterexamples. Kept those controls. Made the compiled adapter private and documented the shared ray reducer at its owning module, including direct tests.
- 668 focused checks passed. Verify the final full local run and hosted checks before merging. Read the updated ADR-098 table for the additional sample version.

## 2027-01-02 — Codex / integration

Verified [#193](https://github.com/wx-ys/pynbody-extras/pull/193) (`232af3c4`) in the history of `1c9f09d0`. The integrated rerun passed [the orbit validity tests](../../../tests/test_orbit_validity.py) and [the stellar clock consistency tests](../../../tests/test_stellar_clock_consistency.py). Closed at the documented scope.
