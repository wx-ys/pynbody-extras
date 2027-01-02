# BUG-0041 · Resolve public annotations and stabilize projected position angles

[Decision](../../adr/0106-public-annotations-and-aperture-axes.md) · [Handoff](handoff.md)

## Context and goal

Stage 4, batch 8 implements review L15.40–41 on the merged #199 and #200 tree, 2b2e0931. Resolve the default runtime annotations exposed by the properties namespace. Preserve the meaning of nearly circular aperture measurements across execution backends. Remove verified implementation leftovers at their owners.

## Actual behavior and reproduction

```python
from typing import get_type_hints
from pynbodyext import properties as p

for fn in (p.OrbitOccupations, p.build_library, p.gas_projection_image, p.orbit_starts, p.start_space):
    print(get_type_hints(fn))
```

Resolving each separately raises NameError. The first missing names are Param, OrbitStarts, ImageData and Mapping (twice). The library signature also uses Path. All 1,547 export paths resolve and the offline catalogue is cold.

For centres (±1, ±1) kpc, set the four weights to 1, 1, 1, 1 + δ and take a circular aperture of radius 1.5 kpc. Add a velocity step in x. At δ = 4e-12 the stored relative split is 9.99977878278e-13. The accelerated path returns a photometric angle and a misalignment of about 44.99682 degrees. Both should be missing. At δ = 5e-12 the resolved angle should be 45 degrees. The accelerated path gives about 44.99746 degrees.

## Acceptance criteria

- [x] Resolve all public properties annotations with standard typing tools, including generated source annotations. Preserve offline discovery, lazy image resolution, export identity and actual call signatures.
- [x] Compare the centred moment split against its trace with a strict 1e-12 cut. Test defined and undefined angles, reflections, velocity degeneracy, nested apertures and saved calculations against independent references.
- [x] Keep compensated signed integrals and exact corner ownership on both public projection paths. Verify genuine thin intersections and the dynamic column coverage factory. Preserve the existing working implementations.
- [x] Share Python expansion limits, check the independent native bounds, update all callers of reduced internal signatures and retain required callbacks and runtime cache identities.
- [x] Run focused and full tests, validate the current installation, documentation and generated discovery data. Advance affected recipes without pre-release compatibility paths.

## Outcome

Standard reflection now resolves the five missing annotations. Offline discovery still loads no scientific dependencies. The image class loads on demand. The strict spatial split test gives no direction at the cut, 45° for the resolved example and 135° for its reflection. Both affected recipes have version 2. Recalculate affected measurements from the original inputs. Stored references keep the values originally saved.

The signed sums and ray corner examples already passed on the merged base. The added public integral tests and existing corner tests protect those results. The Python expansion bounds have one owner. Removed the unused study binding, the pixel-width helper’s count parameter, the smoothing argument to the pair search, `NodeInput.scope_cache_token` and the `_precomputed_structured_sig` argument. The dynamic column factory, subscribed callbacks and actual cache identities remain in use.

See the [verification record](handoff.md) for the numerical references, installation checks and limits.

## Integration

Merged in [#201](https://github.com/wx-ys/pynbody-extras/pull/201) at `1c9f09d0`. Runtime annotations resolve. Nearly circular apertures agree across the tested backends, including cases where no angle is defined. See the [integrated checks](../../design/measurement-replay.md).
