# BUG-0016 · 为 Windows 原生扩展选择适配编译器的参数

[ADR-019](../../adr/0019-full-core-distribution-ownership.md) 要求实际导入可选原生扩展。Windows 上的 MSVC 14.44 收到串行回退参数 `-Wno-unknown-pragmas` 后报 D8021。可选构建仍以成功状态退出，却未生成扩展。OpenMP 探测还会在目标文件目录下重复拼接过长的临时路径，引发 WinError 206。在代码页 936 下，MSVC 也警告可能误读 UTF-8 源文件。

按编译器类型选择构建参数。MSVC 使用 `/O2 /utf-8`，只在编译时传入 `/openmp`，随后用标准链接参数验证。GCC 和 Clang 保留原有配置，包括 macOS 上的 Homebrew libomp 候选项。探测程序会检查 `_OPENMP`，源文件改用短相对路径。探测失败或设置 `PYNBODYEXT_OPENMP=0` 时仍可串行构建。

[编译参数契约测试](../../../tests/test_native_build_flags.py) 覆盖 MSVC、MinGW、Linux 的 GCC 参数和 macOS libomp。在 Windows x64 与 CPython 3.11.15 下，串行和 OpenMP 版本均可导入，并分别通过相同的 52 项重力、圆周速度和 SPH 快速测试。[验证记录](handoff.md)

## 结果

Windows 串行与 OpenMP 构建分别通过 52 项测试。Ubuntu 与 macOS 也成功导入了安装后的原生扩展。

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [三平台验证](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
