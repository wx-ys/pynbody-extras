# Maintaining shared utilities

[Simplified Chinese](AGENTS.zh-CN.md) · [Package guidelines](../AGENTS.md) · [Usage](README.md)

Keep this layer independent of calculator classes and the database.

- Test [derived arrays](../../tests/test_util_arrays.py) and [integer ID matching](../../tests/test_match_ids.py) when changing field access or row selection.
- Dependency probes cache results within the process. Test both missing and unloadable extensions with the [native availability tests](../../tests/test_native_availability.py).
- After class path changes check [signature identity](../../tests/test_signature_type_identity.py) and [persistent keys](../../tests/test_flat_packages.py).
