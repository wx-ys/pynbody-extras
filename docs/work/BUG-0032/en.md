# BUG-0032 · Preserve physical inputs and exact membership at measurement boundaries

[Handoff](handoff.md)

## Scope

Stage 2 of the architecture review. Use one branch for related corrections and independent regression controls. Pynbody continues to own live arrays and units. Apply a missing-data policy at the consumer that knows what the quantity means. Do not replace physical methods or use one global tolerance.

## Acceptance

- [x] Physical inputs. Check PPV velocities, spectra and apertures, stellar windows and observation time, dynamic radii and related threshold users. All-valid wrappers keep the original scale. Reject missing required values before scalar extraction. Verify direct calls, composition, reconstruction and store reuse.
- [x] Array inputs. Check shock and neighbour measurements, including source units, invalid inputs, missing components and valid zeroes. Keep meaningful gaps for curves that allow them.
- [x] Membership. Compare mixed exact integers and floating bin edges near 2^53. Keep automatic and final samples consistent. Preserve masks through axis selection. Reject unknown boolean membership.
- [x] Field roles. Rotate physical vectors while leaving element fractions and identity columns unchanged. Exercise loaded and deferred access, and check the input after exit.
- [x] Geometry. Verify grid deposit and sampling on both sides of periodic boundaries, ray corner order and nonzero thin intervals, and physical endpoints of tabulated emission. Compare members, weights, support and outputs with independent controls.

Keep pinned measurements readable. Separate revised calculations from historical cache entries even with unchanged plain parameters. Compare live and detached X-ray samples at a different epoch against physical endpoints, including the adjacent exterior value. The evidence covers the tested paths, with further domain-specific review items tracked separately.

## Integration

Merged in [#191](https://github.com/wx-ys/pynbody-extras/pull/191) at `3d149027`. The controls preserve physical units and particle selection, including masked values and repeated rows. See the [integrated checks](../../design/measurement-replay.md).
