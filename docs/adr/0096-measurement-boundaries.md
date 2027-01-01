# ADR-096 · Resolve physical inputs and record field roles

[简体中文](0096-measurement-boundaries.zh-CN.md) · BUG-0032 · 2027-01-01

## Quantities and membership

Read validity and the unit owner before extracting a number. An input's own epoch calibrates its physical value. The destination defines the output unit. Promote scalar values before scaling, retaining the documented precision of frozen axes. Missing required parameters and unknown boolean decisions stop evaluation. Missing coordinates drop the row from edge generation and assignment. Missing circular speeds interrupt the curve.

Use the final interval convention when sampling quantiles. Compare integer coordinates exactly when floating promotion would merge distinct values. Treat interval ownership, periodic wrapping, ray length and table support as separate questions. A common tolerance can add mass, erase a thin segment or invent support.

## Rotation and replay

Pynbody owns the transformation stack and lazy loading. A three-column array can represent elemental channels or integer identifiers. AlignVec therefore supplies the names of spatial vectors to one pynbody Rotation subclass for capture, application, lazy loading and inverse. Additional vector fields are explicit recipe parameters. Persist the resolved names beside the matrix for selection replay. A historical native rotation without names keeps its original semantics.

Changes to calculation keys distinguish new measurements from previously cached ones. Leave pinned values untouched. The change affects measurement boundaries and frame handling. It does not change the force law, stellar ages or the contents of emission tables.

## Geometry and tabulated support

Wrap a periodic coordinate only outside the half-open fundamental interval. Cartesian ray segments are ordered by crossings. In a close comparison Python uses rational values of the supplied floats, while the native traversal compares cross-products with their rounding residuals and walks between faces. The comparison threshold only selects precision. Even a single representable step between distinct faces can carry flux. Construct inclined orthographic rays relative to the camera centre where translating the edges preserves separate cells and the periodic span.

For emission tables compare converted input endpoints in their source units. The exact source equivalent counts as the table endpoint. A true exterior sample follows the requested bounds policy. Apply dimensionless redshift before integrating a band.

## Existing measurements

Strict replay checks the recorded algorithm version. An older Bin1D or AlignVec recipe must be rebuilt under the current rules before a fresh calculation. For a published study, read the pinned value or its recorded selection frame. Recomputing with new rules creates a separate result. The original recipe digests stay in the upgrade tests.

## Review of the upgrade boundary

The maintainer accepted the direction of PR #191 and delegated the disposition of review comments and the merge after successful checks. The decision covers the calculator identities, named vector replay and native geometry above. This records the maintainer's direction, without claiming a separate GitHub approval.

Advance the method versions of consumers of the revised axes, shell and stellar time parameters even for ordinary numbers. The array encoding alone cannot protect those requests. For X-ray emission, both the forward conversion and the inverse support check use the field's epoch. The live frame supplies missing factors.
