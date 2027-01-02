# pynbodyext · 星系模拟分析与可视化

[English](README.md)

## 安装

在新的 Python 3.11+ 环境中，从仓库根目录运行

```sh
python -m pip install -e .
```

默认包含 SQLite 存储和图像工具。使用 PostgreSQL 时可安装 `".[postgres]"`。
另见[旧版升级步骤](docs/adr/0105-single-distribution.md#upgrade-from-a-split-installation)和[引力计算原生扩展](cpp/README.zh-CN.md)。

## 30 秒快速开始

将三颗恒星按 x 坐标分进两个宽度为 1 kpc 的区间，分别计算总质量。无需下载快照。

```python
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D

sim = pynbody.new(star=3)
sim["pos"] = SimArray([[0.2, 0, 0], [0.8, 0, 0], [1.5, 0, 0]], "kpc")
sim["mass"] = SimArray([1.0, 3.0, 5.0], "Msol")
bins = Bin1D("x", edges=[0, 1, 2])(sim)
print(bins["mass.sum"].tolist())  # [4.0, 5.0]
```

前两颗恒星落在第一个区间，合计 4 M☉。第三颗落在第二个区间，质量为 5 M☉。

## 核心导航

[继续生成质量图](docs/first_measurement.zh-CN.md) · [专题指南](docs/README.zh-CN.md) · [可运行示例](examples/README.zh-CN.md) · [包导航](pynbodyext/README.zh-CN.md) · [开发指南](AGENTS.md)
