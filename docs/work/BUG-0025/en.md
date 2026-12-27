# BUG-0025 · Restore Python 3.14 calculator imports and tier CI by cost

[简体中文](zh-CN.md) · [Issue #151](https://github.com/wx-ys/pynbody-extras/issues/151) · [Verification](handoff.md)

## Context and reproduction

On CPython 3.14, importing `ProjectedKinematics` raises
`TypeError: Field.__init__() missing 1 required positional argument: 'doc'`.
After fixing the field, importing `ShiftPosTo` raises
`TypeError: 'mode' is a field but has no type annotation`.
The [previous run](https://github.com/wx-ys/pynbody-extras/actions/runs/51932547261)
used Python 3.11 on every operating system.

```python
from pynbodyext.extensions.properties.kinematics import ProjectedKinematics
from pynbodyext.transforms import ShiftPosTo
```

## Goal and acceptance criteria

- [ ] Preserve declared and inherited parameters, keyword-only arguments, field display and scientific results on Python 3.11–3.14.
- [ ] Run P0 on Ubuntu for each supported minor from 3.11 through 3.14. Collect tests and exercise imports, calculators and signatures. Cancel superseded PR runs.
- [ ] Run P1 on Ubuntu 3.11 for pull requests. Check the lock, packaging, lint, typing, documentation and fast suite.
- [ ] Keep P2 available manually on Ubuntu 3.11, Windows 3.14 and macOS 3.13. Preserve isolated core probes, native checks, non-data suites, metrics and optional SQLite comparisons.
- [ ] Run P3 weekly and on demand on Ubuntu with real snapshots, pandas, PostgreSQL and installed packages.

## Design and test plan

Use the interpreter's field attributes and its class annotation interface.
Keep the Python floor, scientific algorithms, recipes and dependency declarations unchanged.
Separate broad version coverage from expensive OS and data runs. Assert the interpreter in CI.
Reproduce both failures on 3.14, then run focused tests, the repository checks,
the full local suite and hosted jobs. Record skips and elapsed times separately.

Use the same single-value lookup signature for populated standard enums in both the API inventory and installed catalogue. Python 3.14 changed the metaclass signature reported by introspection.

## Python 3.13 field observation

The first P2 run missed snapshot reads in four macOS tests. The same sequence
on Windows returned a cached 3 instead of 7 after a mass edit. Observe the
ordinary field access method called by SimSnap for string keys. Keep the
existing observation scope and restore the hooks on exit. P0 now checks a
frequently used read across 600 observation scopes and a mutation through a
non-cached child. Recompute affected results if an observed run reused a value
after editing fields in a long-lived Python 3.13 process.

Merged in #152 (`acfee84`).
