## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 03:32 +08:00 — Codex on Windows

- State: review
- Done: Resolved #106 with shared particle batches and query labels, opt-in inverse CDF, centre-sampled SPH, projection validation and native multi-level inversion. Preserved explicit upstream sampling. Reviewed the revised public weight requirements and cache compatibility in ADR-054.
- Failing test: Red runs included 17 grouped and projection cases, 21 SPH cases, 22 initial resolution cases and 15 sightline cases. Follow-up controls caught subdivision at half weight, nonfinite negative weights, the unmodified density signature and cancellation near overflow.
- Commands: Rebuilt the CP311 extension with MSVC and OpenMP. Ran the Makefile equivalents for metadata, offline uv lock, Ruff, both mypy modes, fast tests, documentation and the full suite. The standalone C++ suite passed using MSVC. An unfiltered run passed 5,208 tests. After the last regression was added the two complementary groups passed 5,139 fast and 70 data or slow cases, with ten existing SQLite and empty-input warnings. Rechecked 28 guide and work-item cases.
- Files: See the linked tests in en.md. Scripts, benchmark inputs, figures and snapshot arrays stay outside version control.
- Env: Windows, Python 3.11, pynbody 2.8. No Linux, macOS or live PostgreSQL run.
- Next: Human review of default SPH sampling, signed weight policy, persisted labels and the native interval table. Old ambiguous archives need remeasurement. Use the explicit upstream sampler only for compatible historical comparisons.
- Blockers: None for review.

### Validation on the zoom snapshot

- Identical positive column weights on 4,206,231 segments produced identical inverse P16, P50, P84 and central widths over 160,801 rays. Splitting all constant segments preserved every median. A separate spatial test used 10,260 gas centres. Its six maps shared support after converting smoothing lengths and masses to equivalent units.
- Six SPH reductions on 4,096 equal-kernel controls took 323 ms separately and 82 ms together in the final local replay. On paired 512 × 128 native samples the 33-level sparse and dense affine workloads improved by factors of 3.68 and 1.09. One constant percentile took 3.74 ms versus 3.28 ms before. These are local measurements.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #107](https://github.com/wx-ys/pynbody-extras/pull/107) merged on 2026-12-23 at [`0177fd8`](https://github.com/wx-ys/pynbody-extras/commit/0177fd8d577d9a411fd78dbcfae21969726711e7).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
