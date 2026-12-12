# BUG-0016 · Use compiler-specific flags for the Windows native extension

[ADR-019](../../adr/0019-full-core-distribution-ownership.md) requires an import check for the optional native extension. On Windows, MSVC 14.44 rejected the serial fallback flag `-Wno-unknown-pragmas` with D8021. The optional build still exited successfully without a binary. A separate OpenMP probe duplicated a long temporary path under the object output directory and hit WinError 206. On code page 936, MSVC also warned that UTF-8 source text could be misread.

Use the compiler type to choose build flags. MSVC uses `/O2 /utf-8` and probes `/openmp` only at compile time, with the normal linker. GCC and Clang keep their existing switches, including Homebrew libomp candidates on macOS. The probe now checks `_OPENMP` and passes a short relative source path. A failed probe or `PYNBODYEXT_OPENMP=0` retains the serial fallback.

[Compiler contract tests](../../../tests/test_native_build_flags.py) cover MSVC, MinGW, Linux GCC-style flags and macOS libomp. On Windows x64, both serial and OpenMP builds imported with CPython 3.11.15 and passed the same 52 fast gravity, circular-velocity and SPH tests. [Verification details](handoff.md)

## Outcome

Serial and OpenMP builds each passed 52 Windows tests. The installed native extension also imported on Ubuntu and macOS.

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [Platform checks](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
