# BUG-0018 · Honor gravity tree parameters supplied by the caller

[中文](zh-CN.md) · [TASK-0004](../TASK-0004/en.md) · [Handoff](handoff.md)

## Reproduction

With `p = np.random.default_rng(3).normal(size=(64, 3))` and `m = np.ones(64)`, construct `Gravity(p, m, leaf_capacity=63, multipole_order=1)`. Call `tree_potentials` and `tree_accelerations` at `theta=0.7, threads=1`. Omitting the method options builds a tree with 8 and 3. Passing 63 and 1 to the methods changes the maximum absolute raw differences to 0.001692214 for potential and 0.004158083 for acceleration. The snapshot helpers also lose the requested values.

## Acceptance and verification

- [x] Add a failing test in `tests/test_pyn_gravity.py` that inspects the actual tree options for both helpers. Compare omitted, constructor-only, method-only and conflicting options, including repeated calls.
- [x] Review override order and how to distinguish previous measurements before changing numerical behavior.
- [x] Check direct sums, tree convergence, self and separate targets, units and unchanged defaults. The example differences are diagnostics, not tolerances.

## Outcome

Tree calls inherit each omitted option from the constructor. Explicit options override one call without changing the cached tree. The defaults remain 8 and 3. Recompute earlier measurements that requested nondefault options through the affected path. For reproducibility, record the actual options and code revision alongside the results. Existing files are unchanged.

[PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) merged. The constructor and per-call tree parameter checks passed. [Verification](handoff.md)
