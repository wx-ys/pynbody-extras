## 2026-12-20 · SPIKE-0006

[设计](zh-CN.md) · [Proposal](en.md)

Review of `1a80fad` on Windows, Python 3.11.15, NumPy 2.3.5. The three examples below use the current API in separate processes. They require the repository environment. Only the last example uses a local reference checkout with pandas. No package source, reference files or dependencies changed.

以下三个例子按现有接口分别在独立进程中运行，避免进程内注册相互影响。只有最后一例使用包含 pandas 的环境和本地参考实现。没有改包源码、参考实现或依赖。设计待评审。

### 1 · Extension without editing core files / 当前就能使用的外部扩展

The example measures the range of particle masses, computes a radial number density and measures the morphology of a 2 × 3 mass grid. The final equality compares a live DAG result with a detached grid. Both gave Gini 0.1875 and M20 −0.4242886742.

示例计算质量极差、径向数密度和 2 × 3 质量图的形态量。最后比较 DAG 与离线网格测量，二者均得到 Gini 0.1875、M20 −0.4242886742。示例不提供 SPH 实现或跨进程插件版本保证。

```python
import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, Pipeline, PostprocessorBase
from pynbodyext.calculate.bins.statistics import BinStatisticBase
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.plot.image import ImageData


class Spread(BinStatisticBase):
    example_name = "spread"

    def __call__(self, values, weight):
        if weight is not None:
            raise ValueError("spread does not accept weights")
        return float(np.ptp(values))


@Bin1D.derived("sample_density", condition=lambda b: b.ndim == 1 and b.axes[0].prop == "rxy")
def sample_density(b):
    return b["count"] / b["measure"]


def morphology(grid, field):
    image = ImageData.from_bins_array(grid[field])
    ops = image.process.morphology
    return {"gini": ops.gini(), "m20": ops.m20()}


@PostprocessorBase.dataclass
class Morphology(PostprocessorBase[dict[str, float]]):
    field: str = "mass.sum"

    def process(self, value):
        return morphology(value, self.field)


sim = pynbody.new(star=4)
sim["pos"] = SimArray([[0.1, 0.2, 0], [0.3, 0.4, 0], [1.4, 1.5, 0], [1.6, 2.5, 0]], "kpc")
sim["mass"] = SimArray([1., 3., 5., 7.], "Msol")
rings = Bin1D("rxy", edges=[0, 1, 3])(sim)
np.testing.assert_allclose(rings["mass.spread"], [2., 2.])
np.testing.assert_allclose(rings["sample_density"], [2 / np.pi, 2 / (8 * np.pi)])
xy = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2, 3])
grid = xy.with_active(["mass.sum", "count"])
recipe = Pipeline({"grid": grid, "shape": Morphology(source=grid)})
codec = ValueCodec(portable_only=True)
saved = codec.decode(codec.encode(recipe(sim)))
assert saved["grid"]["mass.sum"].image.shape == (3, 2)
assert morphology(saved["grid"], "mass.sum") == saved["shape"]
print(saved["shape"])
image = saved["grid"]["mass.sum"].image
empty = saved["grid"]["count"].image.data == 0
filled = image.with_data(np.where(empty, 0, image.data))
np.testing.assert_allclose(filled.process.morphology.gini(), 0.675)
```

### 2 · Counterexamples / 需要先补的回归用例

| Probe / 问题 | Observed / 实测 | Acceptance / 验收 |
| --- | --- | --- |
| Active registry / 注册表 | `twice_mass` executes, absent from `DEFAULT_REGISTRY` | 默认目录和实际执行一致。Default catalogue agrees with dispatch. |
| Annulus → linear / 改变度量 | Cached [0.31831, 0.10610], direct [1, 1] | 依赖量与新度量一致。Refresh dependent values and units. |
| Override / 覆盖实现 | Fresh recipes share a hash, values [2, 6] vs [3, 9] | 禁止静默复用。Reject replacement or bind a fresh version. |
| SPH subclass / 继承统计类 | Strict 10, 20. SPH ≈ 10, 10 | 缺少 SPH 实现时明确拒绝。Require an explicit implementation. |


```python
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY
from pynbodyext.calculate.bins.statistics import BinStatisticBase, Mean


class Spread(BinStatisticBase):
    example_name = "spread"

    def __call__(self, values, weight):
        if weight is not None:
            raise ValueError("spread has no weight argument")
        return float(np.ptp(values))


@Bin1D.derived("twice_mass")
def twice_mass(bins):
    return 2 * bins["mass.sum"]


sim = pynbody.new(dm=2)
sim["pos"] = SimArray([[0.5, 0, 0], [1.5, 0, 0]], "kpc")
sim["mass"] = SimArray([1.0, 3.0], "Msol")
rings = Bin1D("rxy", edges=[0, 1, 2])
bins = rings(sim)
assert bins["mass.spread"] is bins.stat("mass", "spread")
print(bins["twice_mass"], "twice_mass" in DEFAULT_REGISTRY.derived_keys())
print("before", bins["number_density"])
bins.axes.set_measure_type("rxy", "linear")
print("after", bins["number_density"], bins["count"] / bins["measure"])
old = rings.with_active(["twice_mass"]).to_signature().hash


@Bin1D.derived("twice_mass", overwrite=True)
def changed(bins):
    return 3 * bins["mass.sum"]


print("same hash", old == rings.with_active(["twice_mass"]).to_signature().hash)
print("cached and fresh", bins["twice_mass"], rings(sim)["twice_mass"])


class TwiceMean(Mean):
    example_name = "twicemean"

    @classmethod
    def valid(cls, key):
        return cls(key) if key == cls.example_name else None

    def __call__(self, values, weight):
        return 2 * super().__call__(values, weight)

    def vectorized_call(self, *args):
        return 2 * super().vectorized_call(*args)


sim = pynbody.new(dm=1)
sim["pos"] = SimArray([[0., 0., 0.]], "kpc")
sim["mass"] = SimArray([1.], "Msol")
sim["vz"] = SimArray([10.], "km s^-1")
sim["smooth"] = SimArray([0.5], "kpc")
xy = (Bin1D("x", vmin=-2, vmax=2, nbins=5) @ Bin1D("y", vmin=-2, vmax=2, nbins=5))(sim)
for view in (xy, xy.sph_render):
    print(view["vz.mean"][2, 2], view["vz.twicemean"][2, 2])
```

### 3 · Pattern speed / 棒模式速度

Pass a trusted local checkout of [patternSpeed](https://github.com/WalterDehnen/patternSpeed/tree/b869f301ed93d2d0d09ca479dfb2603584e3ab75) as the first argument. Run this in a fresh Python process. NumPy 2 needs the in-memory `asfarray` substitution below for these finite float inputs. The reference files stay unchanged.

首个参数为本地参考仓库路径，版本为 0.6.3，提交 `b869f30`。NumPy 2 缺少 `asfarray`，本例只在进程内对有限浮点输入做兼容处理。速度单位为 km s⁻¹ kpc⁻¹，角度为 rad，长度为 kpc。

The first case fixes the measurement region by index and supplies the window centre. No automatic detection is used on the reference side. Both velocity fields give the same complete FourierModes profile within tolerance. Radial terms cancel in the inertia moment within each ring but survive the weighted derivative. The two smooth-window results agree with independent phase differences.

第一例在参考端固定索引范围与窗中心，不运行自动识别。两种流场的全部 FourierModes 字段在误差范围内相同。径向项在每环的惯性矩导数中相消，在窗函数导数加权后仍有贡献。固定窗相位差分独立验证了结果。

| Sign / 符号 | Peak / 峰值环 | Window / 加窗 | Standard error / 标准误 | Difference / 相位差分 |
| --- | ---: | ---: | ---: | ---: |
| + | 10 | 9.939296174 | 0.022790334 | 9.939296173 |
| − | 10 | 10.060703826 | 0.022790334 | 10.060703826 |

The second case runs the reference end to end on 100,000 synthetic particles. The two disc analysis methods produce 137 windows each. Both give R0 = 0.510285089 and R1 = 5.326921621. These are reference observations for future comparison. A match by this package remains to be verified.

第二例用 10 万个合成粒子运行参考实现的完整流程。两条路径各有 137 个窗口，均得到 R0 = 0.510285089、R1 = 5.326921621。下表是后续对照基准，尚未验证本包新实现与其一致。

| oldCode | Rm | ψ | σψ | Ω | σΩ | corr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| False | 1.960752949 | 0.299419129 | 0.004238084 | 10.003410196 | 0.005346948 | 0.011866092 |
| True | 3.221606445 | 0.304358216 | 0.004538332 | 10.002864864 | 0.004985601 | 0.004395465 |


```python
import sys

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.properties import BarStructure, FourierModes

sys.path.insert(0, sys.argv[1])  # Trusted local checkout of patternSpeed 0.6.3
import patternSpeed as ref

assert ref.version == "0.6.3"
if not hasattr(np, "asfarray"):
    # This probe only uses finite float64 inputs with copy=False.
    ref.asfarray = lambda x, copy=False, checkFinite=False: np.asarray(x, dtype=float)

n = 1024
phi = np.tile(2 * np.pi * np.arange(n) / n, 4)
r = np.repeat([0.7, 1.1, 1.7, 2.1], n)
mass = 1 + 0.6 * np.cos(2 * phi)
x, y = r * np.cos(phi), r * np.sin(phi)
meas = FourierModes(Bin1D("rxy", edges=[0., 1.5, 2.5]))


def phase(t, vx, vy, window):
    z = x + 1j * y + t * (vx + 1j * vy)
    q0, qm, q1 = window.R0**2, window.Rm**2, window.R1**2
    q = (abs(z)**2 - qm) / np.where(abs(z) < window.Rm, q0 - qm, q1 - qm)
    w = np.where(q < 1, (1 - q)**2 * (1 + 2 * q), 0)
    return np.angle(np.sum(mass * w * (z / abs(z))**2)) / 2


for sign in (1, -1):
    dr = sign * np.sin(2 * phi) / r * np.repeat([1., -1., 1., -1.], n)
    vx, vy = dr * np.cos(phi) - 10 * y, dr * np.sin(phi) + 10 * x
    sim = pynbody.new(star=len(r))
    sim["pos"] = SimArray(np.column_stack((x, y, 0 * r)), "kpc")
    sim["vel"] = SimArray(np.column_stack((vx, vy, 0 * r)), "km s^-1")
    sim["mass"] = SimArray(mass, "Msol")
    profile = meas(sim)
    if sign == 1:
        first = profile
    else:
        assert profile.keys() == first.keys()
        for key in profile:
            np.testing.assert_allclose(profile[key], first[key], rtol=1e-12, atol=1e-12)
    peak = BarStructure(source=meas)(sim)["pattern_speed"]
    p = ref.FourierMethod(x, y, vx, vy, mass).measureOmega((0, len(x), 1.5))
    h = 1e-7
    fd = (phase(h, vx, vy, p) - phase(-h, vx, vy, p)) / (2 * h)
    np.testing.assert_allclose(fd, p.Om, rtol=1e-9)
    print(sign, float(peak), p.Om, p.Om_e, fd)

rng = np.random.default_rng(41)
n = 100_000
r = rng.uniform(0.1, 6, n)
p = rng.uniform(-np.pi, np.pi, n)
x, y = r * np.cos(p), r * np.sin(p)
mu = 1 + np.where((r > 0.55) & (r < 5.1), 0.75 * np.cos(2 * (p - 0.3)), 0)
vx, vy = -10 * y + rng.normal(size=n), 10 * x + rng.normal(size=n)
for old in (False, True):
    result, disc = ref.FourierMethod.patternSpeed(x, y, vx, vy, mu, oldCode=old)
    print(old, len(disc), result.to_dict() if result is not None else None)
    print(list(disc.columns))
    rr = x*x + y*y
    active = (rr >= result.R0**2) & (rr < result.R1**2)
    dphi = (x*vy-y*vx)/rr
    fac = 1. / (np.where(rr < result.Rm**2,result.R0**2,result.R1**2)-result.Rm**2)
    q = (rr-result.Rm**2) * fac
    w = 2*(1-q)**2*(1+2*q)
    dw = -12*q*(1-q)*fac*2*(x*vx+y*vy)
    a = mu*np.exp(2j*p)
    c = w*a
    t = (dw+2j*w*dphi)*a
    parts = np.column_stack((mu*w,c.real,c.imag,t.real,t.imag))[active]
    mean = parts.mean(axis=0)
    sample = np.cov(parts.T) / len(parts)

    def output(v):
        w, x, y, u, z = v
        a, b = complex(x,y),complex(u,z)
        return np.array([abs(a)/w,np.angle(a)/2,(b/a).imag/2])

    offset = np.eye(5)*1e-6
    jac = np.array([(output(mean+step)-output(mean-step))/2e-6 for step in offset]).T
    cov = jac @ sample @ jac.T
    sigma = np.sqrt(np.diag(cov))
    vals = np.r_[output(mean)[1:],sigma[1:],cov[1,2]/(sigma[1]*sigma[2])]
    truth = result[["psi","Om","psi_e","Om_e","corr"]].to_numpy()
    print(len(parts), vals, "max abs diff", max(abs(vals-truth)))
    np.testing.assert_allclose(vals,truth,atol=1e-8,rtol=1e-8)
```

The last loop uses the reference boundaries, then independently forms the per-particle contributions, sample covariance of the mean and a central-difference Jacobian. Both windows contain 81,702 particles. The maximum absolute deviation across ψ, Ω, both standard errors and the correlation is 2.94 × 10⁻⁹ or less. This checks uncertainty propagation conditional on the supplied bounds. The detector itself is still the reference implementation.

最后一个循环沿用参考端窗口，独立计算逐粒子贡献、均值协方差和中心差分雅可比矩阵。两个窗口均含 81,702 个粒子。棒角、棒速、两项标准误和相关系数的最大绝对差不超过 2.94 × 10⁻⁹。这里只验证给定窗口的误差传播，自动识别仍由参考实现完成。

### Checks / 验证

Make was unavailable on this Windows host. Equivalent checks passed for distribution versions, lock consistency, Ruff, mypy (224 files), documentation and the fast suite (3,757 passed, 41 deselected, 10 existing warnings in 211.36 s). Nine warnings were from the SQLite WAL version check and one from an empty ParamSum selection. The lock check needed access to the uv cache. No full data or slow suite was run for this design review.

Windows 本机未安装 Make。按等价命令核对发行版、依赖锁、Ruff、mypy（224 个文件）与文档，均通过。快速测试 3,757 项通过，排除 41 项，耗时 211.36 秒。10 条已有警告来自 SQLite WAL 版本检查和空选区 ParamSum。依赖锁检查需访问 uv 缓存。本轮仅做设计，未运行全量数据和慢速测试。

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe scripts/sync_distribution_versions.py --check
uv lock --check
.\.venv\Scripts\python.exe -m ruff check --no-fix ./pynbodyext
.\.venv\Scripts\python.exe -m mypy pynbodyext
.\.venv\Scripts\python.exe scripts/check_docs.py
.\.venv\Scripts\python.exe -m pytest -q -m "not data and not slow" --tb=short
```

The first run with `-X utf8` passed 354 tests and failed one child import when pynbody configuration was decoded with GBK. With UTF-8 inherited by subprocesses all 355 targeted tests passed. The probes above cover additional behavior outside that suite.

首轮仅父进程使用 UTF-8，354 项通过，子进程按 GBK 读取 pynbody 配置失败一项。设置子进程继承 UTF-8 后，355 项相关测试全部通过。上述探针另行验证了现有测试未覆盖的行为。

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m pytest -q tests/test_postprocessors.py tests/test_bins_query.py tests/test_bins_axes_queries.py tests/test_bin_signature.py tests/test_saved_bins.py tests/test_bar_modes.py tests/test_disc_dynamics.py tests/test_plot_image_morphology.py tests/test_plot_image_bins.py tests/test_clumps.py tests/test_projected_kinematics.py tests/test_pipeline_branch_scopes.py tests/test_bins_sph_render.py tests/test_image_boundary_contract.py tests/test_bins_import_weight.py tests/test_package_layers_contract.py tests/test_layering_contract.py --tb=short
```

## 2026-12-20 · Second design review / 第二轮设计复核

The [revised design](en.md) puts interactive use first. Bin lookups take strings or typed queries. Functions consume selected values. The same expressions on recipes bind ordinary calculators. Keep the registry and individual Dehnen stages out of the introductory API. This is a proposal awaiting review. No package or test source changed.

[新版设计](zh-CN.md)先说明交互用法。用字符串或带类型的查询从网格取值，再把值交给函数。对分箱配方使用同样的表达式则生成计算器。普通用户无需操作注册表或组装 Dehnen 的中间节点。尚待评审，未改包源码和测试。

The current [disc example](../../fields_and_dynamics.zh-CN.md) supplied the test particles. With three annuli, the old single-mode and (4, 2) calls produced shapes (3, 1) and (3, 2). The amplitudes agree after selecting mode 2. A two-mode BinsArray and its non-contiguous second column both reported empty shape_bins. Binding a contiguous one-mode vector to the grid restored (3,) and plotting. A standalone, unitless column came back from portable encoding as an ndarray. These observations motivate physical mode selection and the persistence acceptance test.

用[盘动力学示例](../../fields_and_dynamics.zh-CN.md)里的三环样本复核。现有单模式和 (4, 2) 模式计算分别输出 (3, 1)、(3, 2)，按 m=2 取值一致。双模式 BinsArray 和非连续的第二列都报告空的 shape_bins。将连续的单模式向量绑定到原网格后，恢复 (3,) 和绘图功能。无量纲的独立列经可移植编码回读为 ndarray。这是按物理模式选列并单独验证持久化的依据。

The first three examples in this file exercise the current implementation. Python blocks in the bilingual proposal are syntax and documentation checks only. Future tests need to verify type completion, parity between values and recipes, transform scopes, missing-data errors and portable round trips.

本记录前三个示例针对当前实现。双语设计稿里的 Python 示例仅检查语法及文字一致性。实现后仍需验证类型提示、直接值与配方等价、变换作用域、缺测报错和可移植回读。

## 2026-12-20 · Third design review / 第三轮设计复核

[Proposal](en.md) · [中文稿](zh-CN.md)

The revised design binds configured Post objects to Calculators, keeps images on selected maps and distinguishes single curves from multi-column profiles. Built-in keys require only Bin1D. The peak-ring measurement and a standalone DehnenBar remain distinct. RW thin-disc Q and its thermal gas support convention are proposals. No package or test implementation changed.

这一轮从 Post 的绑定语义出发。二维图像从选定列进入，一维区分单曲线与多列剖面。内建键只需导入 Bin1D。峰值环和独立 DehnenBar 分开。双组分采用 RW 薄盘及气体热支撑仍是建议。本轮没有改包代码和测试。

The isolated mypy model below checks 11 positive expressions and six intentional errors. It models a subset of the public type surface, including a possible future volume capability. It does not import the package, reproduce NumPy or prove editor completion, serialization or current behavior. The first three examples above exercise the actual existing code. The main proposal examples are syntax-checked only.

下面的独立 mypy 样例检查 11 条正确表达式和 6 条预期错误。它只模拟部分公开类型，包括预留的体数据能力。没有导入本包，未模拟 NumPy，不能证明安装后的编辑器补全、序列化或当前行为。上面前三个示例验证现有代码。设计正文示例仅检查语法。

```python
import subprocess
import sys

surface = """from __future__ import annotations
from typing import Protocol, TypeVar, Self, assert_type, overload

T = TypeVar("T", covariant=True)
I = TypeVar("I", contravariant=True)
class Calc(Protocol[T]):
    def __call__(self, sim: object) -> T: ...
class Post(Protocol[I, T]):
    def __call__(self, upstream: Calc[I]) -> Calc[T]: ...
    def apply(self, value: I) -> T: ...
class Profile(Protocol):
    def fit(self, *, model: str) -> float: ...
class Image(Protocol):
    def gini(self) -> float: ...
    def psf(self, *, fwhm: float) -> Image: ...
class ImagePlan(Calc[Image], Protocol):
    def gini(self) -> Calc[float]: ...
    def psf(self, *, fwhm: float) -> ImagePlan: ...
class Field(Protocol):
    def in_units(self, unit: str) -> Self: ...
class Field1D(Field, Protocol):
    @property
    def profile(self) -> Profile: ...
class Field2D(Field, Protocol):
    @property
    def image(self) -> Image: ...
class Field3D(Field, Protocol):
    @property
    def volume(self) -> object: ...
class FieldJob2D(Calc[Field2D], Protocol):
    @property
    def image(self) -> ImagePlan: ...
class Grid(Protocol[T]):
    def __getitem__(self, key: str) -> T: ...
    @property
    def star(self) -> Self: ...
class Bar: pass
class GridOps(Protocol[T]):
    def bar(self, *, min_bins: int = ...) -> T: ...
class Grid1D(Grid[Field1D], Protocol):
    @property
    def profile(self) -> GridOps[Bar]: ...
class Bin3DPlan(Calc[Grid[Field3D]], Protocol): ...
class Bin2DPlan(Calc[Grid[Field2D]], Protocol):
    def __matmul__(self, other: Bin1D) -> Bin3DPlan: ...
    def __getitem__(self, key: str) -> FieldJob2D: ...
    def transform(self, t: object) -> Self: ...
class Bin1D(Calc[Grid1D], Protocol):
    @property
    def profile(self) -> GridOps[Calc[Bar]]: ...
    @overload
    def __matmul__(self, other: Bin1D) -> Bin2DPlan: ...
    @overload
    def __matmul__(self, other: Bin2DPlan) -> Bin3DPlan: ...
def example(x: Bin1D, y: Bin1D, z: Bin1D, sim: object, gini: Post[Image, float], saved: Grid[Field2D]) -> None:
    xy = (x @ y).transform(sim)
    assert_type(x(sim).star["A2"], Field1D)
    assert_type(x(sim).star.profile.bar(), Bar)
    assert_type(x.profile.bar()(sim), Bar)
    assert_type(x(sim)["mass.sum"].profile.fit(model="linear"), float)
    assert_type(xy(sim).star["mass.sum"].in_units("kg").image.gini(), float)
    assert_type(saved["mass.sum"].image.gini(), float)
    assert_type(xy["mass.sum"].image.psf(fwhm=1.2).gini()(sim), float)
    assert_type(gini(xy["mass.sum"].image)(sim), float)
    assert_type(gini.apply(xy(sim)["mass.sum"].image), float)
    assert_type((x @ y @ z)(sim)["mass.sum"], Field3D)
    assert_type((x @ (y @ z))(sim)["mass.sum"], Field3D)
"""
invalid = """    x(sim)["mass.sum"].image
    xy(sim)["mass.sum"].profile
    (x @ y @ z)(sim)["mass.sum"].image
    gini(x)
    xy["mass.sum"].image.gini().psf(fwhm=1.0)
    x(sim)["A2"].profile.bar()
"""

def check(code):
    return subprocess.run(
        [sys.executable, "-m", "mypy", "--show-error-codes", "-c", code],
        text=True, capture_output=True,
    )

good = check(surface)
assert good.returncode == 0, good.stdout + good.stderr
bad = check(surface + invalid)
assert bad.returncode == 1, bad.stdout + bad.stderr
assert bad.stdout.count("error:") == 6, bad.stdout
assert bad.stdout.count("[attr-defined]") == 5, bad.stdout
assert bad.stdout.count("[arg-type]") == 1, bad.stdout
print("11 positive assertions and 6 intended type errors")
```

Existing contract suites passed 477 tests in 11.88 s. No data or slow suite was run for this design revision.

现有相关契约测试共通过 477 项，耗时 11.88 秒。本轮设计复核未运行数据与慢速测试。

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m pytest -q tests/test_postprocessors.py tests/test_bins_query.py tests/test_bins_axes_queries.py tests/test_bin_signature.py tests/test_saved_bins.py tests/test_bar_modes.py tests/test_disc_dynamics.py tests/test_plot_image_morphology.py tests/test_plot_image_bins.py tests/test_clumps.py tests/test_projected_kinematics.py tests/test_pipeline_branch_scopes.py tests/test_bins_sph_render.py tests/test_image_boundary_contract.py tests/test_plot_image_typehints.py tests/test_bins_import_weight.py tests/test_package_layers_contract.py tests/test_layering_contract.py --tb=short
```

## 2026-12-26 · Integration check

- State: done
- Done: [PR #84](https://github.com/wx-ys/pynbody-extras/pull/84) merged on 2026-12-20 at [`0fd87a8`](https://github.com/wx-ys/pynbody-extras/commit/0fd87a8f4d2f20f4de7d1bb53e79fe673a1f8771).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
