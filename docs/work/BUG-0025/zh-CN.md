# BUG-0025 · 修复 Python 3.14 计算器导入并按耗时分层运行 CI

[English](en.md) · [问题 #151](https://github.com/wx-ys/pynbody-extras/issues/151) · [验证记录](handoff.md)

## 背景与复现

在 CPython 3.14 上，导入 `ProjectedKinematics` 会报
`TypeError: Field.__init__() missing 1 required positional argument: 'doc'`。
修复字段后，导入 `ShiftPosTo` 会报
`TypeError: 'mode' is a field but has no type annotation`。
[此前的运行](https://github.com/wx-ys/pynbody-extras/actions/runs/51932547261)在所有操作系统上都使用 Python 3.11。

```python
from pynbodyext.extensions.properties.kinematics import ProjectedKinematics
from pynbodyext.transforms import ShiftPosTo
```

## 目标与验收标准

- [ ] 在 Python 3.11–3.14 上保留本类和继承的参数、仅限关键字的参数、字段显示及科学结果。
- [ ] P0 在 Ubuntu 上覆盖 3.11 至 3.14 的每个次版本。收集测试，验证导入、计算器与签名。取消同一 PR 上过时的运行。
- [ ] P1 在每次 PR 时用 Ubuntu 3.11 检查锁文件、打包、代码风格、类型、文档及快速测试集。
- [ ] P2 支持在 Ubuntu 3.11、Windows 3.14、macOS 3.13 上手动运行。保留独立核心包验证、原生扩展检查、非数据测试、指标和可选的 SQLite 对比。
- [ ] P3 每周或按需在 Ubuntu 上验证真实快照、pandas、PostgreSQL 和安装包。

## 设计与测试计划

通过解释器提供的字段属性与类注解接口读取信息。保持 Python 最低版本、科学算法、计算配方和依赖声明不变。
将多版本检查与耗时的跨平台和数据测试分开。CI 必须核对实际解释器版本。
在 3.14 上复现两处失败，再执行定向测试、仓库检查、本地完整测试与托管任务，分别记录跳过项与用时。

Python 3.14 改变了自省时返回的枚举元类签名。对已有成员的标准枚举，API 清单和安装目录统一记录按单个值查找成员的签名。

## Python 3.13 字段读取跟踪

首次运行 P2 时，macOS 上有四项测试漏记了快照读取。在 Windows 上复现时，修改质量后仍读到旧缓存 3，正确结果为 7。
改为跟踪 SimSnap 处理字符串索引时调用的普通字段读取方法，保持原有观察范围，退出后恢复被包装的方法。
P0 现覆盖同一读取位置在 600 次观察中的表现，以及经过不缓存的子节点传播的字段修改。
若长期运行的 Python 3.13 进程在启用观察时，曾在修改字段后复用旧值，应重新计算受影响的结果。

已合入 #152 (`acfee84`).
