## 2026-12-20 · FEAT-0034 · review

Based on `6087a71` on Windows with Python 3.11.15 and pynbody 2.8.0. All
measurements use the existing calculators, filters, bin geometry, units,
gravity and detached study data. No dependency, persistent format or
native code changed.

### Red to green

| Suite | Initial failure and additional regression | Passing cases |
| --- | --- | ---: |
| [Transport](../../../tests/test_radial_transport.py) | Missing calculator. The first missing-temperature test unexpectedly invoked field derivation. Use the existing lazy derivation switch when reading optional gas fields. | 31 |
| [Spin](../../../tests/test_spin_profile.py) | Missing module. Two later cases accepted a separately transformed axis and explicit bin edges with different units. Reject these inconsistent inputs. | 21 |
| [Evolution](../../../tests/test_spin_flips.py) | Missing function. Test chronological order, an exact 90° turn, a 180° reversal, filtered and unbound nodes, undefined directions, failed observations and a saved table after database close. | 15 |
| [Binding](../../../tests/test_self_binding.py) | Missing module. Three later cases accepted boolean parameters or failed with the wrong exception for a malformed opening angle. Validate the solver parameters. | 39 |
| [Joint Pipeline](../../../tests/test_galaxy_diagnostics.py) | Missing public exports. Verify the common frame, integrated and binned orientations, signed transport, center-of-mass kinetic energy, restored particle arrays and reuse of a saved result. | 1 |

The three data-backed regressions use indexed Gadget3 gas particles.
Transport is compared with direct mass, metal and kinetic energy sums
for each temperature phase. Spin is compared with a mass-weighted average
of the specific angular momentum field. Direct, zero-angle and approximate
tree potentials are checked against an independent sum over particle pairs.
The branch and thermal sign-change examples use synthetic inputs.

Use one physical frame. Compare marginal binding cases with direct summation.
A gas field that depends on a physical model must be prepared explicitly.
Directly supplied spin dependencies cannot have independent transformations.
Custom callbacks and nested recipes still need compatible frames and units.
See the [measurement guide](../../galaxy_diagnostics.md).

### Independent snapshot check

Load `testdata/gadget3/data/subhalos_103/subhalo_103`, select `halos()[0]`
and call `physical_units()` on the root. The selection contains 3,403 stars,
4,410 gas particles and 7,869 dark matter particles. Apply the joint example
with both center-of-mass shifts, the snapshot's `metals` fraction and three
10 kpc shells. Rebuilding the Pipeline and encoding and decoding the output
with the portable ValueCodec preserved the orientation profile.
Summing the two temperature phases agreed with independent RadialMassFlux
calls to within 1.14 × 10⁻¹³ Msol/yr.

Compare `SelfBinding(method="direct", softening="100 pc")` with the tree
at the same Plummer length. An exploratory 0.1% tolerance was exceeded at
θ = 0.5. Relative potential energy differences for θ = 0.5, 0.25, 0.1 and 0
were 0.002025, 0.000550, 0.0000368 and 2.22 × 10⁻¹⁶. With zero softening
the relative difference at θ = 0.5 was 2.62 × 10⁻⁷. The energy sign agreed
throughout. These results apply to one sample with thermal energy disabled.

用 Gadget3 的第 0 个晕核对联合测量。15,682 个粒子中包含 3,403 个恒星、
4,410 个气体和 7,869 个暗物质粒子。按质心位置与速度平移后，三个球壳中两相
流率之和与单壳测量的最大偏差约为 1.14 × 10⁻¹³ Msol/yr。以 100 pc 的 Plummer
软化核求势，默认开角与直接求和的差异约 0.20%，超过探索时设定的 0.1%。
开角为 0.1 时约 0.0037%。各次测量均未计入热能，束缚判定一致。实际精度会随
软化核与粒子分布变化。

### Local checks

Make was unavailable. The commands below run the equivalent checks in
the project environment. Local database tests used SQLite.

```powershell
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MPLBACKEND = "Agg"
$python = ".\.venv\Scripts\python.exe"
& $python -m pytest -q --tb=short -rs tests/test_galaxy_diagnostics.py tests/test_radial_transport.py tests/test_self_binding.py tests/test_spin_profile.py tests/test_spin_flips.py
& $python scripts/sync_distribution_versions.py --check
uv lock --check
& $python -m ruff check --no-fix pynbodyext tests/test_galaxy_diagnostics.py tests/test_radial_transport.py tests/test_self_binding.py tests/test_spin_profile.py tests/test_spin_flips.py
& $python -m mypy pynbodyext
& $python -m pytest -q -rs --tb=short -m "not data and not slow" -p no:cacheprovider
& $python scripts/check_docs.py
& $python -m pytest -q -rs --tb=short --durations=10
```

Version and lock checks, Ruff, mypy (164 modules), and docs passed.
The five new suites passed 107 tests. The fast run passed 2,678 with
15 deselected before three additional safeguards were collected. The
final targeted run with both guide checks passed all 109 tests.
The sandbox denied access to the uv cache lock when building two
distribution artifacts. The full suite was repeated with access to
the existing machine cache. An intermediate run saw an out-of-date work
index between the status update and regeneration. All 22 work-item and
guide checks passed after regeneration. The final full run passed 2,696
tests in 225.19 seconds without skips. Nine SQLite WAL version warnings
and one existing empty-selection warning remained.

新增接口最初均缺失。补测还发现温度字段会触发隐式推导、分箱与参考系或单位
可能不一致、部分错误求解器参数未被正确拦截。新增测试共 107 项，加入两项
指南校验后通过 109 项。快速套件收集时尚未加入最后三项防错用例，通过 2,678 项，
排除 15 项。Gadget3 数据覆盖分相输运、比角动量与自引力势能核对。
主分支和热能改变束缚状态使用合成数据。详细约定见[测量指南](../../galaxy_diagnostics.zh-CN.md)。
两项发行包构建因沙箱无法访问 uv 缓存锁而出错，随后用本机缓存重跑完整套件。
中间一次检查处于状态更新与索引重新生成之间。索引更新后，工作项与指南的
22 项检查全部通过。最终全量验证通过 2,696 项，用时 225.19 秒，没有跳过测试。
仍有 9 条 SQLite WAL 版本提示与 1 条空选区提示。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #74](https://github.com/wx-ys/pynbody-extras/pull/74) merged on 2026-12-20 at [`d84b6ef`](https://github.com/wx-ys/pynbody-extras/commit/d84b6efbf9f5566959a89017a7423c8f6bc7db8c).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
