# BUG-0015 · 跨 Windows 和 POSIX 往返保存本地结果路径

[ADR-0013](../../adr/0013-local-external-file-references.md)

## 复现

Windows 本地盘符会被当成 URI 协议。文件 URI 在盘符前可能多出斜线，也可能在解码后变成网络路径。

## 方案

独立识别 Windows 本地盘符和 POSIX 绝对路径，拒绝网络路径。描述符保留原文，仅在当前平台能解释路径时才检查文件。

检查测试优先创建真实符号链接。仅当 Windows 因权限不足返回错误 1314 时，测试才将该链接的 stat 调用重定向到真实目标文件。其他错误照常使测试失败。检查功能本身不会创建链接。

检查 wheel 和 sdist 时，将本地源码路径转换为归档使用的 POSIX 路径。在 Windows 上用较短的临时路径重建 wheel。测试和发布检查共用同一套产物断言。

## 验收标准

- [x] 带空格路径和文件 URI 可往返。来自另一平台的路径可以无访问地保存。保留原有检查与校验和契约。
- [x] 链接目标不存在时返回 `missing`，创建后返回 `available`。没有链接创建权限的 Windows 账户也要验证此行为。CI 在 Windows、Ubuntu 和 macOS 上依次验证不含 SQLAlchemy 的已安装核心包和含 SQLAlchemy 的完整工作区。有编译器的执行环境必须能导入原生扩展。

## 验证

`uv run --no-sync python -m pytest tests/test_external_file_refs.py tests/test_installation_contract.py`

使用旧代码页的 Windows 用户可以先在当前 PowerShell 会话设置 `$env:PYTHONUTF8 = '1'`。隔离检查使用 `python -I -X utf8`，因为 `-I` 会忽略 Python 环境变量。

[交接与验证](handoff.md)

## 结果

Windows 上 115 项路径及打包测试全部通过。异平台路径可原样往返，检查时会在访问文件系统前拒绝该路径。

[PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) · [三平台验证](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298)
