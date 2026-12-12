## 2026-12-12 — Windows, CPython 3.11.15, SQLAlchemy 2.0.52, pynbody 2.8

- State is review. The user chose explicit serial reuse across batches, release on exit and independent loads outside the scope. See [ADR-028](../../adr/0028-particle-cache.md).
- Six initial particle cache cases failed because the method was absent. The replica test now selects the original and alternative by their URI since SQL row order is unspecified. Two pinned saves share a cache address and have distinct versions. A Path-backed HDF root exposed pynbody's string suffix assumption. A full slice gives a string name before the fork restores the ordinary file identity.
- Three particle requests originally read full root metadata six times. They now read it three times. A saved Selection reference now needs one SELECT instead of two per description. Incorrect IDs and root counts fail. A separate regression caught the JSON round trip when applying already decoded indices. In a five-run local probe of 200,000 indices across two families, the median time for this step fell from 97.9 to 26.1 ms with identical order.
- A Study result hit read the pinned payload four times. It now reads it three times and still decodes once. A second connection refreshing between preflight and execution yields the newer version. Recovery rejects a missing historical receipt even when a newer version is present.
- The first local synthetic Tipsy comparison used 100,000 dark matter particles, ten disjoint subhalos of 80 particles each and two columns, ParamSum("mass") and ParamSum("x"). Manual mode bypassed database result reuse. Three interleaved runs per case had median wall times of 0.818 s without particle reuse and 0.336 s with reuse. Loader calls fell from 20 to one. Both columns matched. A separate tracemalloc probe saw peaks of 58.28 MiB and 15.30 MiB. These are traced allocations for this particular run, not process memory bounds. Large root fields are still copied on access.

## 2026-12-12 — Family fields and verification

- Using the nine-particle Gadget fixture, the native gas, DM and stellar views preserve lazy fields and units across repeated particle requests. The existing mask path `ParamSum("rho").filter(FamilyFilter("gas"))` attempts an SPH derivation on the generic view. With `"u"` it raises a family-level KeyError. Both results reproduced with caching off and on. Direct `obj.load().gas` array access works. The guide records this limitation. Changing the filter's scientific semantics and cache identity is outside the approved particle reuse decision.
- The two quickstarts passed with `uv run --no-sync python`. The branch script loaded one root for two independent pages and retained its unbound middle snapshot. The focused cache, Gadget, selection, receipt and preflight checks passed 27 cases. Ruff, mypy, package versions, the uv lock, bilingual documentation and whitespace checks passed.

- Final Windows run with `python -m pytest -q -m "not data" --tb=short -rs` passed 2,116 tests in 173 s. Seven optional pandas tests skipped. The existing empty-selection warning came from the result-query test. The unfiltered run stopped after 80 passes when the proxy timed out connecting to OSF. Six external-data tests and the Ubuntu and macOS CI jobs remain unverified.

## 2026-12-13 · Integration check

- State: done
- Done: [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) merged. In the synthetic Tipsy example, loads fell from 20 to one and both columns agreed. [BUG-0019](../BUG-0019/en.md) covers gas fields through `FamilyFilter` with caching on or off.
- Verification: [Windows, Ubuntu and macOS](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298) passed after merge. [TASK-0004](../TASK-0004/handoff.md) records the later 2,195-test Windows run with pandas and both OSF datasets.
- Next: Keep this record through the retention window.
