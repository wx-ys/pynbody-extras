# BUG-0021 · Tolerate inertia roundoff and resolve deferred public annotations

[中文](zh-CN.md) · [Verification](handoff.md) · [Galaxy measurements](../FEAT-0031/en.md)

## Reproduction

A single rounding step in one triangle triggered `ValueError: Expected a finite, real, symmetric 3 by 3 tensor.`
Independent inspection of `StudyTable.align_redshift` raised `NameError: name 'Mapping' is not defined`.
Generated constructors also inherited annotations containing names outside the subclass module.

```python
from typing import get_type_hints

import numpy as np
from pynbody.array import SimArray
from pynbodyext import StudyTable
from pynbodyext.properties import InertiaTensor, PrincipalAxes

a = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 2]], dtype=np.float32)
a[0, 1] = np.nextafter(a[0, 1], np.float32(2))
moments, axes = PrincipalAxes(source=InertiaTensor()).process(SimArray(a, "Msol kpc^2"))
np.testing.assert_allclose(moments, [0, 2, 2], rtol=1e-7)
assert get_type_hints(StudyTable.align_redshift)["other"] is StudyTable
assert "source" in get_type_hints(PrincipalAxes.__init__)
```

## Acceptance criteria

- [x] Average roundoff in either triangle before decomposition. Preserve the source array, its units and the right-handed basis. Check single and double precision, small and large scales, and a zero principal moment.
- [x] Reject genuine skew, invalid dimensions, nonfinite values and significant negative moments. Compare integer entries exactly before conversion to double precision.
- [x] Resolve the types of redshift alignment, particle batches, inertia and flux calculators, ID matching, morphology and merger trees with plain `typing.get_type_hints`. Include the inherited calculator fields and generated constructors.
- [x] Exercise cold imports in separate processes. Reading a detached table requires no database. Layout inspection requires no Matplotlib axes. Drawing annotations resolve an actual `Axes` without importing pyplot.

## Decision

For floating tensors, compare the maximum difference across the diagonal to eight input machine epsilons times the largest absolute entry. Normalize first to avoid overflow. A fixed absolute tolerance could accept a badly skewed tensor in small units. Each row of a 3 by 3 matrix changes by at most two half-differences. Allow that measured bound in addition to eigensolver roundoff when clipping a small negative moment. Exactly symmetric tensors keep their previous negative-moment threshold.

Make names already available in the underlying layers visible to runtime introspection. Resolve cyclic or heavy types only on demand. The image package registers its own types after view initialization. The plot layer describes the three tree operations it uses through a read-only protocol, preserving the [dependency boundaries](../TASK-0007/en.md). Calculator execution, signature identity, persistence and optional dependency requirements stay unchanged.

## Scope

This repair covers the interfaces above. Other image operations with binning and artist types continue to use `pynbodyext.plot.image.resolve_type_hints`.

## Outcome

Inertia checks tolerate rounding near zero. Deferred public annotations resolve without eagerly importing plotting code.

[PR #67](https://github.com/wx-ys/pynbody-extras/pull/67) merged on 2026-12-17 (`66e8529`). [Verification](handoff.md)
