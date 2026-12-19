# 数组与依赖探测

[包导航](../README.md) · [维护指引](AGENTS.md)

- [arrays.py](arrays.py) 的 `get_array(sim, "smooth")` 会尝试读取派生数组。仅检查 `sim.keys()` 会漏掉按需计算的字段。
- [deps.py](deps.py) 的 `native_import_error()` 返回本地扩展导入异常，成功时返回 `None`。查看 `native_unavailable_reason()` 可区分未构建和加载失败。
- [_type.py](_type.py) 提供共用类型和类路径解析。[perf.py](perf.py) 测量代码段耗时和内存。
