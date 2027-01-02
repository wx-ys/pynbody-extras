## 2027-01-02 — Codex / Windows

- State: in-progress
- Done: replayed L15.33–36 at 86ec610f. Seven findings reproduced. The masked pc density path already agrees with ranked density and rejects missing coordinates.
- Next: add red tests, fix owners and run repository checks.
- Commands: uv sync --locked --all-packages --all-extras --python 3.11.15 and synthetic probes
- Failing test: synthetic caliper, physical profile stack, dex cut, mirrored neighbour, rank projection, SO rotation, activity and receipt probes
- Blockers: none
- Files: BUG-0039 and ADR-103
- Env: Python 3.11.15, pynbody 2.8.0, NumPy 2.3.5

## 2027-01-02 — Codex / numerical checks

- Reproduction at 86ec610f used the synthetic cases from L15.33–36. The initial 33 cases gave 21 failures and 12 passes. The final 47 cases against the unchanged baseline tree gave 33 failures and 14 passes, including new interface and version checks. All 47 passed on the branch. Run `uv run --no-sync python -m pytest tests/test_catalogue_boundaries.py tests/test_history_boundaries.py tests/test_virial_radius.py`.
- Two 1 kpc physical measurements now give a median of 1 kpc with both contributors in all three representations. The 100 pc endpoints at 1 and 1.1 kpc match. A control at 1100.01 pc stays out. An additional sweep over decimal endpoints from 1 to 4000 pc in steps of 17 showed 44 missed pairs in Mpc when only one endpoint contributed a rounding allowance. Using both endpoints resolved all 708 comparisons across pc, kpc and Mpc. Zero-width cuts stay exact and integer offsets are tested before float conversion. All 4000 tenfold SFR contrasts at five masses stayed on the active side. The overlap fractions, ties and unmatched object in the review example were unchanged.
- Fully present pc masks already worked at baseline. Both direct and ranked paths still return 1 kpc and 0.238732414638 per cubic kpc. At either sign of 0.2 the sphere and slab include the companion. Both signs of 0.20001 remain outside. Projected rank reuse returns 0.318309886184 per square kpc. An independent full-pair check covered 3444 rank distances, three unit scales, three sight lines, full and restricted depths, reordering, aperture membership and heavier companions.
- The isolated single root in the review example was 5.30029296875 kpc in both orientations. The inferred mean density divided by target was 0.99983418696. With the larger shell the two choices give 5.3 and 9 kpc. Verified 120 rotated and permuted samples with both density definitions. In a separate experiment with a solution exactly at the next shell, 332 of 1000 rotations lost a root before accounting for radial rounding. All 1000 now resolve the interior mass and both roots. A separate run of 1000 rotated and permuted pynbody snapshots confirmed both selected roots and exactly two enclosed particles at the inner boundary. Check coverage independently. No inference about the frequency of multiple roots in real haloes.
- All nine unit and threshold representations confirmed rejuvenation at output 2. Missing samples restart the duration test. The synchronous merger ratio remains 1/4. A companion without a simultaneous mass has no ratio. The event survives a missing main progenitor with an unknown change. Two v1 windows count once. Mixing v1 and v2 fails in both orders under both weightings, with explicit selection available per database and calculation address.
- A temporary SQLite store written by the version-zero calculators was reopened in the branch environment. Both pinned results remained readable before and after version-one writes. Rebuilding old recipes emits the expected version warnings. The current recipes missed the old entries and hit their own. The old neighbour distance 0.20000000000000284 remained pinned alongside 0.2. The old halo radius 8.9990234375 remained pinned alongside the requested inner root of 5.3.


## 2027-01-02 — Codex / verification

- State review. Branch codex/catalogue-environment-halo-evolution from 86ec610f. Locked Python 3.11.15, NumPy 2.3.5 and pynbody 2.8.0 with a fresh native build. Focused integration passed 922 cases in 47 modules, including all 32 modules from the review and the three new regression files.
- Ran the Makefile equivalents with uv. All 611 test modules, including data and slow cases, ran in four disjoint groups. a-d 2438 passed, e-o 3081 passed, p-r 2164 passed, s-z 3541 passed. Total 11224 passed, 11 optional pandas skips. With the installed optional pandas dependency all six affected modules passed separately (101 checks).
- Formatting initially left a stale source location. Regenerated disclosure and repeated its audit and equality check. A concurrent comparison with the packaged catalogue during the final radius revision also failed. After generation settled, a node-by-node comparison matched and the entire affected test group passed. Packaging, lock, Ruff, both mypy checks, imports, 410 tool documentation records, generated routes, kernel doctests and bilingual docs passed.
- Limits include a centred sample, finite radial support, a common reference population and the available time cadence. No external PostgreSQL run or new TNG tree validation. TASK-0006 retains the separate real-tree comparison. Next step is hosted checks and review of [ADR-103](../../adr/0103-catalogue-and-history-boundaries.md).

## 2027-01-02 — Codex / integration

Verified [#198](https://github.com/wx-ys/pynbody-extras/pull/198) (`d9a824ac`) in the history of `1c9f09d0`. The integrated rerun passed [the catalogue boundaries tests](../../../tests/test_catalogue_boundaries.py) and [the history boundaries tests](../../../tests/test_history_boundaries.py). Closed at the documented scope.
