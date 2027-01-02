## 2027-01-01 — Stage 1D

- State: in-progress
- Baseline: The architecture review found a shared result for switches expected to give 0.025 and 0.1 at fixed black-hole mass. Family views and ordered filters independently showed false hits.
- Next: Reproduce on the branch based on 1ff98bd9 and check each boundary before the combined PR.

## 2027-01-01 — Validate distinct scientific inputs

- State: review
- Decision: ADR-095 retains explicit family field access, session-only identities for native forks, declared filter order unless proven safe, and unit-dependent calibration factors. Re-register old unqualified subsets for managed replay. Keep fixed values visible.
- Evidence: Reproduced 2 versus approximately 0.0633 in a cold gas density sum, 2 versus 5 in ordered mass selection, 1 versus 0 square kpc for a surface, and 0.025 versus 0.1 for a feedback threshold. The two physical controls now agree independently, in both pipeline orders, in cache, after forced recomputation and across a fresh Python process. Verified unlabelled SimArray replay separately. The copy and particle-cache checks passed 54 cases.
- Limits: Convert a detached array to physical units before arithmetic that creates a new ordinary SimArray. Ambiguous historical calibration and operand order cannot be reconstructed from missing metadata. No scientific formula changed.
- Next: Combine with BUG-0030 for the branch-wide gate and one hosted review.

## 2027-01-02 — Codex / integration

Verified [#190](https://github.com/wx-ys/pynbody-extras/pull/190) (`045a35bf`) in the history of `1c9f09d0`. The integrated rerun passed [the calibrated measurements tests](../../../tests/test_calibrated_measurements.py) and [the ordered filters tests](../../../tests/test_ordered_filters.py). Closed at the documented scope.
