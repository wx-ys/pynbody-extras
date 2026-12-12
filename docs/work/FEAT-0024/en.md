# FEAT-0024 · Rebuild calculators from readable signature keys

[ADR-0025](../../adr/0025-readable-keys-and-bin-values.md)

## Reproduction

Display text lacked an independent inverse. Jobs and studies needed the same registered-type preflight as readable keys.

## Decision

Expose calculator.signature_key and CalculatorBase.from_key. Keep the full signature hash for caching. Use one registered-type and version check across keys, jobs and Study. Query metadata by key without calling constructors.

## Acceptance criteria

A filtered sum replays in a fresh interpreter with trusted modules loaded. Preserve output order and nested parameters. Reject duplicate fields, unregistered types, changed versions and unreplayable parameters.

## Verification

`python -m pytest -m "not data and not slow" tests/test_readable_keys.py tests/test_signature_roundtrip.py tests/test_signature_type_identity.py`

[Handoff](handoff.md)
