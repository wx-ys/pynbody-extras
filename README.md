# pynbodyext · Galaxy simulation analysis and visualization

[简体中文](README.zh-CN.md)

## Installation

From the repository root in a fresh Python 3.11+ environment, run

```sh
python -m pip install -e .
```

SQLite storage and image tools are included. Use `".[postgres]"` for PostgreSQL.
See [upgrading an older installation](docs/adr/0105-single-distribution.md#upgrade-from-a-split-installation)
and [building native gravity routines](cpp/README.md).

## 30-second quick start

Sum the masses of three stars in two 1 kpc bins. No snapshot download is needed.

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

The first two stars contribute 4 M☉ together. The third contributes 5 M☉.

## Navigation

[Continue to a mass map](docs/first_measurement.md) · [Analysis guides](docs/README.md) · [Examples](examples/README.md) · [Package map](pynbodyext/README.md) · [Contributing](AGENTS.md)
