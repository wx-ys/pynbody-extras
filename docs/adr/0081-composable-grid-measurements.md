# ADR-081 · Composable grid measurements

[简体中文](0081-composable-grid-measurements.zh-CN.md) · FEAT-0089

The owner chose B + A3 + B3 + C1 for P0–P6. The implementation requires review before integration.

## Decision

Keep one grid executor. Bind selection and frame to the complete plan. Axis specifications are internal. Reject ambiguous component scopes before execution. A Calculator used to compute a coordinate remains an independent dependency. Isolate reversible transformations on each subset. Reject operations that cannot restore the shared frame.

Use the native r or rxy field to assign a fixed physical grid. Keep force, velocity projection, direction and global light radii at their required precision. Time, pair separation, iterative shapes and streaming remain distinct. A geometry consumer can request bounds alone. Live scientific measurements borrow validated particle inputs. A local group may share equivalent measurements across Query and Property when view, frame, scientific settings and version agree. Independent products must not expose mutable cache state. Split gas phase partitioning from the fields required by individual moments.

Support direct Calculator columns and explicit per_bin settings. The active source owns dependencies and computes within the measurement frame. A projection can name the result and read it without executing a second calculator. Retain original typed keys, units, validity and full calculation identity through storage. Restrict scalar columns to numeric results. Keep general live apply for arrays with a fixed shape.

## Frame lifetime

This decision tightens [ADR-022](0022-pipeline-transform-scopes.md) for live grids. A particle read using membership from a different pynbody transformation can silently mix coordinates. Remember the transformation handle at assignment. Check it before reading more particles or reusing a grouped measurement for an independent Property. Selected and eager columns remain readable after reversion. Rebuild after editing arrays in place. Arbitrary in-place changes are outside the transformation stack.

## Consequences

Preserve current scientifically useful constructors. Historical layouts need no compatibility bridges. Version changed scientific meanings and reject ambiguous inputs. Leave pinned observations untouched. Remeasure affected historical results from the original selection. Never silently substitute one component's gravity, a different family, a new weighting or a shifted percentile convention.
