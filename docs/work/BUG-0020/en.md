# BUG-0020 · Preserve linear color limits on artists and color bars

[中文](zh-CN.md) · [TASK-0004](../TASK-0004/en.md) · [Handoff](handoff.md)

## Reproduction

Use `ImageData(np.array([[-1., 2.], [3., 8.]]), extent=(0, 2, 0, 2))`. With `colorbar=True`, `display.draw`, `imshow` and `pcolormesh` give (−1, 8) for `symmetric=True`, for `vmin=-3, vmax=4` and for `vmin=-3` alone. Explicit `Normalize(-3, 4)` and the log case with bounds 1 and 5 work.

## Acceptance and verification

- [x] Add a failing assertion that all three artists and their bars use the requested bounds (−3, 4). Compare shared axes and uneven bins.
- [x] Document precedence for explicit norms, one-sided limits and symmetry before changing ambiguous combinations.
- [x] Check symmetric bounds, log scales, contour levels and existing error cases in `plot/image/display.py`.

## Outcome

Each drawing path resolves the scale once. A supplied linear Normalize instance controls its bounds. Otherwise explicit limits take precedence over symmetry. With just one bound the other follows the valid pixels. Symmetric mode uses the largest finite absolute value. The artist and its color bar share the same scale.

[PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) merged. The linear limit tests passed for artists and color bars. Named scales are tracked separately in [TASK-0007](../TASK-0007/en.md). [Verification](handoff.md)
