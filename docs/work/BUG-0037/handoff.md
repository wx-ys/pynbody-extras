## 2027-01-02 — Codex, Stage 4 fourth batch

- Started from de577b98 after PR #195. Review the [paired requirements](en.md) and [decision](../../adr/0101-crossings-and-feedback.md) for separate contracts on geometric events, element masses and feedback power.
- Reproduce with `uv run --no-sync python -m pytest tests/test_crossing_precision.py tests/test_chemical_feedback_inputs.py`. On the unchanged baseline, the first 57 controls gave 41 failures and 16 passes. Running the complete 66 against that package gave 50 failures and 16 passes. Some controls exercise new fields, diagnostics and input rejection.
- A 0, 2, 0 kpc trajectory completed one cycle with 2 kpc and none with 0.002 Mpc. A surface point at (3, 12, 4) kpc was classified inside 13 kpc. The continuous field path lost the low bit of a parent key equal to 2**63 + 1.
- A masked hydrogen mass could yield a zero number ratio. A particle with Fe + O greater than its total metallicity passed the original per-column bounds. In the two-state example, an exact ratio 0.1 became 0.09999999999999999 in other units and switched to a power 40 times as large for the chosen efficiencies.
- The calibration and replay controls already distinguish pivots from different source epochs. Preserve the existing signature mechanism. A changed estimator or new measurement payload has its own method version.
- The first integration run had one failure in 764 cases. The exposure table named the former owner of black_hole_accretion. Changed the defining import in the curated namespace and regenerated the route and bilingual measurement index. Existing imports and the BlackHoleAccretion class location remain available.

## 2027-01-02 — Codex, integration

- State review. All 66 new controls and all 773 focused checks passed. Used a separate integer lattice from −13 to 13 on each axis. All 59,049 classifications across three length scales agreed with the integer squared-radius reference, including 78 surface points per scale. In 108 combinations of units, selectors and mass regimes, states, flags and powers agreed with the independent thresholds 0.025, 0.1 and 0.2.
- Locked environment with Python 3.11.15, NumPy 2.3.5, pynbody 2.8.0 and the rebuilt native extension. Ran Makefile equivalents via uv. Distribution versions and lock, Ruff, both mypy commands, private imports, docs, routes and generated disclosure passed. The 410-tool documentation audit reported zero issues.
- Verified on Windows that five catalogue entries can be queried before importing the calculation package, all three accretion function imports resolve to the same object and the four measurement versions match the decision. Use Python -I -X utf8 when isolating the interpreter here. With -I alone, Python ignored the UTF-8 environment setting and the upstream pynbody configuration failed to decode under GBK.
- The first full run flagged a stale packaged guide after the measurement index was regrouped. The only different node was pynbodyext/properties/README.md. Rebuilt the catalogue and reran the nine disclosure cases and the entire 152-module group.
- Full suite with slow tests and data across 606 modules. a-d 2391 passed, e-o 3032 passed, p-r 2164 passed, s-z 3465 passed. Total 11052 passed, 11 optional skips. All six affected modules passed separately with pandas (101 tests). No external PostgreSQL run.
- Pinned historical measurements remain intact. Resample a rounded host key from its integer source. Old frames may lack the original position precision. Use the new membership flags before attributing a marginal crossing to motion. Verify the composition convention and selector separately. Model power does not measure deposited energy.
- Next step is hosted checks and review of the [decision and version table](../../adr/0101-crossings-and-feedback.md). No local blockers.

## 2027-01-02 — Codex, PR #196 review

- Against f7845c8e the 22 review controls gave 10 failures and 12 passes. Sampled integer vector components outside the continuous exact range of float64 could be rounded. Reject them before conversion, including velocities, while leaving unselected rows alone. Reject the six possible pairs of duplicate composition fields before making a recipe.
- All twelve nonfinite parameter controls already passed. The four threshold parameters reach scalar_in_units through quantity_value. Retain this shared guard and exercise both array and measurement calls. No additional method versions within this unreleased change.
- The new aperture examples exercise absence and unit conversion. The initial list assignment created a floating ID field in pynbody. With an explicit integer array all 19 doctest statements passed. All 88 focused file cases and 795 integration cases passed, as did the 101 optional pandas checks. Lock, distribution, Ruff, both typing checks, package boundaries, guides and the regenerated catalogue passed.
- State review. Record the repeated full-suite results in PR #196 and verify hosted checks at the reviewed commit before merging. External PostgreSQL remains untested.

## 2027-01-02 — Codex / integration

Verified [#196](https://github.com/wx-ys/pynbody-extras/pull/196) (`333e88cf`) in the history of `1c9f09d0`. The integrated rerun passed [the crossing precision tests](../../../tests/test_crossing_precision.py) and [the chemical feedback inputs tests](../../../tests/test_chemical_feedback_inputs.py). Closed at the documented scope.
