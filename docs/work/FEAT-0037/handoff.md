## 2026-12-20 — Initial verification / 首轮验证

Initial focused collection failed on missing modules and public exports.
New regressions found young stars falling into adjacent bins after subtraction
of two late cosmic times. Comparing formation times with the boundaries
restored counts [1, 1, 2]. Six more cases failed when replaying 257-entry
array axes. The measurements retain the individual edges and physical units.
The combined Pipeline test checks a store hit after reconstruction and
cross-checks values decoded with the portable codec.

The ten new files cover 133 passing cases. After regenerating the work
index flagged by the first fast run, the final fast run passed 3,004 tests
with 24 deselected in 215.01 s. The full local suite passed all 3,028 in
256.79 s with zero skips. Both emitted nine pre-existing SQLite WAL version
warnings and one empty-selection warning. Version, dependency lock, Ruff,
formatting, type checking (184 files) and documentation checks passed.
Distribution builds used the offline local cache.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MPLBACKEND = "Agg"
$env:UV_OFFLINE = "1"
uv lock --check
& $python scripts/sync_distribution_versions.py --check
& $python -m ruff check --no-fix pynbodyext
& $python -m mypy pynbodyext
& $python scripts/check_docs.py
& $python -m pytest -q -m "not data and not slow" --tb=short
& $python -m pytest -q -rs --tb=short --durations=10 -p no:cacheprovider
```

All six blocks in each [guide](../../environments_and_spectra.md) ran in order.
The first Gadget3 test halo contained 3,403 stars, 3,343 valid O/Fe ratios
and 4,410 gas particles. A replayed 14 × 12 × 256 cube with thermal and
instrumental line widths recovered gas mass within 5e-16 relative error.
A 200 kpc oblique sightline through the gas peak intersected 2,140 kernels
with the supplied smoothing length interpreted as h. Reversal mirrored the
oxygen velocity distribution. Both X-ray projections agreed pixel by pixel
using controlled number densities and constant coefficients. This checks
the integrals only. Orbital gaps and magnetic inputs used synthetic data.

最初收集测试时缺少模块和公共入口。新增回归还发现晚期形成时刻相减导致的
年龄错箱，以及长数组只保留摘要导致的配方回放失败。改用形成时刻比较边界，
并保存长轴上的数值和单位。联合管线核对重建后的缓存命中及离线结果。

十个新增文件中 133 项通过。首轮快速检查发现工作项索引过期，重新生成后
快速套件通过 3,004 项，排除 24 项。本地全量通过 3,028 项，无跳过。
保留 9 条已有的 SQLite WAL 版本警告及 1 条空选区警告。

两种语言的[指南](../../environments_and_spectra.zh-CN.md) 均已顺序运行全部六段示例。
Gadget3 首晕有 3,403 颗恒星、3,343 个有效氧铁比和 4,410 个气体粒子。
带热和仪器展宽的立方质量相对误差小于 5e-16。穿过密度峰的 200 kpc 斜视线
与 2,140 个核相交，反向后氧柱密度的速度分布镜像翻转。使用受控数密度和
常数能段系数时，两种 X 射线投影逐像素一致，仅验证积分。轨迹缺测和磁场
使用合成数据验证。

## 2026-12-20 — Integration with FEAT-0038 / 联合验证

After the population measurements landed on main, the density helper gained
a path for reusing ranked distances without another spatial search. A new
test first failed because the catalogue result was interpreted as positions.
It now covers a projected sample with distinct reference rows, finite depth
and a missing rank. A second case compares element mass totals while
distinguishing the mean of individual logarithms from the integrated ratio.
The solar ratios share the atomic masses used by AbundanceProfile.

On the Gadget3 catalogue, 249 targets out of 4,226 were checked in 3D and
in full-depth projection. For orders 1, 5 and 10, density from the saved
distances matched direct measurements within 1.5e-13 relative difference.
Oxygen and iron masses of stars and gas in the first halo agreed between
the two measurements within 3.2e-15. Both updated guides ran successfully.

样本测量进入主分支后，近邻密度增加复用已测距离的路径。新用例先复现
将近邻结果误当坐标的异常，随后验证分离的参考样本、有限视深和近邻缺失。
另一用例核对元素质量，区分逐粒子对数平均与整体比值。太阳质量比共用
AbundanceProfile 的原子质量表。

从 4,226 个晕中选取 249 个目标。三维和全视深投影下，第 1、5、10 近邻的
密度与直接测量的相对差异小于 1.5e-13。首晕恒星和气体的氧、铁质量在两种
测量间的相对差异小于 3.2e-15。两种语言的示例均已重新运行。

The integrated branch passed 135 new cases, 3,178 fast tests (29 excluded,
203.34 s) and 3,207 full tests (zero skipped, 223.48 s). The same ten
warnings remained. Ruff, formatting, mypy on 190 files, version, lock and
documentation checks passed. An independent check using 131 synthetic gas
samples, 48 energy channels and redshift 0.57 reproduced soft and hard
energy and photon luminosities within 3e-16 relative difference.

合并后新增用例共 135 项，快速套件通过 3,178 项（排除 29 项，用时 203.34 秒），
全量通过 3,207 项（无跳过，用时 223.48 秒），仍有原先的 10 条警告。Ruff、
格式、190 个源文件的类型检查、版本、锁文件和文档检查均通过。另用 131 个合成
气体样本、48 个能道和 0.57 的红移核对软硬能段能量与光子光度，逐通道计算的
相对差异小于 3e-16。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #78](https://github.com/wx-ys/pynbody-extras/pull/78) merged on 2026-12-20 at [`90c3031`](https://github.com/wx-ys/pynbody-extras/commit/90c3031e26d936b12a6e57bc026a2f36caf973f7).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
