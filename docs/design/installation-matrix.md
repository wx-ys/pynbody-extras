# Installation checks

[Install from source](../../README.md#installation) · [Upgrade from a split installation](../adr/0105-single-distribution.md#upgrade-from-a-split-installation) · [Distribution ownership](../../CONTEXT.md#distribution-ownership)

## Current project

Build from the repository root with `uv build`. The [compatibility workflow](../../.github/workflows/compatibility.yml)
checks the resulting sdist and wheel with [the artifact checker](../../scripts/check_installation_artifacts.py).
Use a fresh environment outside the checkout to test the installed wheel. Run from
the checkout with the **installed environment's** interpreter in isolated mode.

```sh
python -I scripts/check_installation_artifacts.py probe native
```

Use `probe missing` to test an intentionally uncompiled installation. The native
probe checks the compiled kernels and a circular velocity measurement. Both paths
exercise the offline catalogue, Python and package versions, bundled resources,
particle mass measurement, SQLite, PowerBin and a cmyt colour map.

## Earlier evidence

TASK-0002 tested the former two-distribution design on Linux x86-64 and CPython
3.11.9. It covered source and wheel installs, editable installs, ownership on
uninstall, serial and OpenMP builds, and operation without a compiler.
The [original matrix, commands and platform limits](https://github.com/wx-ys/pynbody-extras/blob/d9a824ace1c4143da522652454a3c18f8ed32f3a/docs/design/installation-matrix.md)
apply to [ADR-019](../adr/0019-full-core-distribution-ownership.md). Use the
[current decision](../adr/0105-single-distribution.md) for upgrades.
