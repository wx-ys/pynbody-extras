# ADR-095 · Distinguish field access, filter order and parameter calibration

[简体中文](0095-reuse-identities.zh-CN.md) · BUG-0031 · 2027-01-01

The reuse key must retain the facts used to choose fields, order observable operations and interpret calibrated physical quantities. The following changes apply to future computations. Pinned values remain historical evidence.

## Particle views

A subset identity records an explicit family name or a generic access mode alongside the ordered root-index digest. An exact selection also retains this mode when materialized. Equal indices and equal boolean masks do not establish equal field access. Old unqualified subsets cannot establish their original field access. Allow inspection of pinned measurements and require registration of a fresh view for managed replay. Native copy-on-access snapshots receive a session identity. Only an isolated copy created by the database from a validated root can retain the root's stable identity.

## Filter order

Evaluate the declared operand order on reconstruction unless both concrete predicates declare a read-only mask with simple literal parameters. A compound filter without that guarantee gets an order version even when the declared order happened to match the old sorted key. Historical ambiguous recipes cannot recover the original order. Rebuilding them reports this limitation. Independent evaluation and fixed results remain separate operations.

## Calibration

A SimArray parameter records just the scale factor and Hubble parameter used by its reduced unit. Preserve raw values, units and the relevant factors. An explicit empty calibration distinguishes an unbound value from an older encoding that omitted this information. Reject ambiguous reconstruction of historical calibrated parameters. Historical values remain readable with a warning. No scale is inferred from the current target.

A detached calibrated array retains its context for unit conversion, views and re-encoding. Convert it to physical units before arithmetic that creates a new ordinary SimArray. The design leaves pynbody arithmetic unchanged. Data revisions and explicit refreshes remain necessary for mutations of the target snapshot.

See [field access](../../tests/test_family_access_identity.py), [order](../../tests/test_ordered_filters.py), [calibration](../../tests/test_array_calibrations.py) and [physical controls](../../tests/test_calibrated_measurements.py).
