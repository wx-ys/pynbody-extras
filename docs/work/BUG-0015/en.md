# BUG-0015 · Round-trip local result paths across Windows and POSIX

[ADR-0013](../../adr/0013-local-external-file-references.md)

## Reproduction

A native drive path was treated as a URI scheme. A file URI could acquire a leading slash before the drive, or a decoded network path.

## Decision

Recognize an absolute Windows drive and an absolute POSIX path independently of the reader platform. Reject network paths and keep the caller's exact descriptor text. Inspect only native paths.

The inspection test creates a real symbolic link where possible. If Windows denies link creation with error 1314, the test redirects only the link's stat call to the real target. Other errors still fail the test. Inspection itself never creates links.

Use POSIX names when comparing local sources with wheel and sdist entries. Keep the wheel rebuild in a short temporary path on Windows. The tests and the release check share the same artifact assertions.

## Acceptance criteria

- [x] Local paths and file URIs with spaces round-trip. Foreign paths can be stored without access. The native inspection and checksum contracts still apply.
- [x] An absent link target reports `missing` and becomes `available` once created, including on Windows accounts without link privileges. CI tests the installed core without SQLAlchemy, then the full workspace with SQLAlchemy on Windows, Ubuntu and macOS. Compiler-equipped runners must import the native extension.

## Verification

`uv run --no-sync python -m pytest tests/test_external_file_refs.py tests/test_installation_contract.py`

On Windows with a legacy code page, set `$env:PYTHONUTF8 = '1'` in the current PowerShell session before running Python. The isolated core check uses `python -I -X utf8` because `-I` ignores Python environment variables.

[Handoff](handoff.md)

## Outcome

All 115 Windows path and packaging tests passed. Foreign paths round-trip unchanged. Inspection rejects them before filesystem access.

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [Platform checks](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
