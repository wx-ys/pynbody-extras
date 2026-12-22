## 2026-12-22 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-22 — Windows implementation and review

Built on the merge of #96 at `baaba7c`. The [decision](../../adr/0044-volume-posts-and-multiband.md)
is proposed for human review. The [guide](../../volume_rendering.md#chain-physical-measurements-before-display)
and [AGORA comparison](../../../examples/volume_posts.py) cover the public entry points.

### Reproduction and validation

The new tests first failed on missing VolumePlan, _volume_ops, VoronoiData,
MultibandImage and RenderResult.multiband. After adding the image class, the
portable codec rejected it. Added ordered encoding and a duplicate-band check.
Additional reproductions caught loss of units for unmasked geometry wrapped in a
MaskedArray and overflow in the RGB gain at very faint white points.

Built the four kernels in the uv environment with MSVC 2022, Python 3.11.15,
NumPy 2.3.5 and pynbody 2.8.0. The fast suite passed 4,474 tests (64 deselected)
and the full suite passed 4,538 in 261.02 s. Both used two OpenMP threads and
one BLAS thread. Ten warnings cover SQLite WAL and an empty selection.
A fresh process with the native extension disabled passed 54 focused tests
(13 native cases deselected). The standalone MSVC gravity executable reported
ALL PASS. Distribution metadata, offline lock, Ruff, both mypy runs, package
guides, index and docs checks passed. All ten Python snippets match between
the English and Chinese volume guides. Ran the recipe and channel examples on
a synthetic gas selection and the comparison figure on agora_100.hdf5.
The independent full-period cosmobox column matches to relative tolerance 1e-9.

### Timing and limits

Run `uv run --no-sync python benchmarks/compare/volume_posts.py --threads 4 --repeats 7`.
The table gives public-call medians for a synthetic 128 × 96 × 80 grid and
1024 × 768 bands. The last column uses a separate one-thread, five-repeat run.

| Operation | Reference ms | Native ms | 4 threads | 1 thread |
| --- | ---: | ---: | ---: | ---: |
| Gaussian | 52.721 | 17.378 | 3.03× | 1.06× |
| x derivative | 28.212 | 4.438 | 6.36× | 2.94× |
| Ratio | 12.402 | 3.159 | 3.93× | 1.59× |
| Colour | 38.618 | 6.163 | 6.27× | 2.16× |
| RGB asinh | 69.722 | 14.173 | 4.92× | 1.58× |

Maximum absolute difference was 5.551e-16 for smoothing and zero for the other
sampled operations. Results depend on hardware and workload. These measurements
exclude rendering and I/O. Linux and macOS remain untested. New VolumePlan keys
can require refilling caches. The old binding still replays. See the guide for
the Gaussian support limit, gas membership, calibration and unit assumptions.

## 2026-12-22 — Merge

[PR #97](https://github.com/wx-ys/pynbody-extras/pull/97) merged into main at
`7c174a6c706a4ba05032fba196e4daa423dd472c`. FEAT-0056 builds on these operations.
