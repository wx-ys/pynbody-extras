## 2026-12-20 · Scope

Six analyses using the existing particle calculators and detached tables. The first test collections failed at the missing modules and public exports.

六项分析沿用粒子计算器与离线表。首批测试因模块与公共导出缺失而在收集时失败。

## 2026-12-20 · Verification on Windows, Python 3.11

Ready for review. [Examples](../../galaxy_populations.md) and [中文示例](../../galaxy_populations.zh-CN.md) cover the workflows. Each example was executed in both languages. The branch example used a persisted five-frame synthetic history. The mass threshold was bracketed by 0.10 and 0.35 Gyr, and the entry delay by 0.45 and 0.80 Gyr. No real multi-epoch tree was validated.

Tests first reproduced the wrong shell membership with positions in kpc and a radial column in pc, an apparent entry after a round-trip unit conversion at the aperture, loss of small element masses next to a particle 10¹⁶ times heavier, and acceptance of incompatible profiles and masked volume. These regressions pass. The initial guide link check failed while the two guides were being added. It passes with both guides present.

- The Gadget3 FoF comparison checked 137 targets against 2,113 references by direct minimum-image distances. Sampling 265 of 4,226 haloes and applying inverse probabilities reconstructed every mass bin within 2×10⁻¹⁵ relative tolerance.
- For 3,403 stars in the first halo the maximum absolute difference from direct second moments was 1.17×10⁻¹⁵ in axis ratios. Co-rotation differed from a scalar angular-momentum calculation by 5.55×10⁻¹⁷. Oxygen and hydrogen totals for 4,410 gas particles matched independent sums within 2×10⁻¹³ relative tolerance.
- Additional numerical checks used 300 synthetic particle tracks at 51 irregular epochs. The first detections, eligible thermal peaks and delay bounds agreed with scalar loops. In separate randomized checks, 300 control slots and quenched fractions for 7,000 objects agreed with direct selection and counts. Recombining 20 radial bins into four for 60 sets of 2,000 particles gave temperature percentiles within 2.23×10⁻¹⁶ relative to direct pooling.

进入评审。中英文示例均已运行。主支示例使用保存并回读的五帧合成数据。质量首次达标区间为 0.10–0.35 Gyr，首次进入两层边界的延迟为 0.45–0.80 Gyr。尚未用真实多时刻并合树核验。

新增测试先复现了位置与半径单位不同时的错误分壳、边界往返换算产生的假落入、质量相差 10¹⁶ 倍时较小元素质量的累加损失，以及未拒绝定义不一致的剖面与有掩码的体积。这些回归测试均已通过。首次检查文档链接时指南尚未写入，补齐后通过。

- Gadget3 的 137 个 FoF 目标与 2,113 个参考对象逐一核对最小镜像距离。对 4,226 个晕抽取 265 个，逆概率加权后各质量箱计数在 2×10⁻¹⁵ 的相对容差内恢复。
- 首晕 3,403 颗恒星的轴比与直接二阶矩计算的最大绝对差为 1.17×10⁻¹⁵。共转动能占比与逐粒子角动量计算相差 5.55×10⁻¹⁷。4,410 个气体粒子的氧、氢总质量与独立求和在 2×10⁻¹³ 相对容差内一致。
- 另用 300 条合成轨迹和 51 个不等间隔时刻对照逐项计算，首次进入、有效温度峰值与延迟界限一致。随机样例的 300 个匹配名额及 7,000 个对象的淬火比例与直接筛选计数一致。60 组各 2,000 个粒子从 20 个半径箱合为 4 个，温度分位数与直接归并的相对差不超过 2.23×10⁻¹⁶。

## Local regression checks / 本地回归检查

The seven new test files passed all 177 cases. The fast selection passed 3,046 with 26 deselected. The complete suite passed 3,072 in 281.56 s with no skips. Both runs retained the existing SQLite WAL version and empty-selection warnings. The version, dependency lock, Ruff, formatting, mypy and documentation checks passed. The Makefile commands were run directly on Windows.

七个新增测试文件共 177 项通过。快速测试通过 3,046 项，排除 26 项。全量通过 3,072 项，用时 281.56 秒，无跳过。两次均保留原有 SQLite WAL 版本与空选区警告。版本、依赖锁、Ruff、格式、mypy 和文档检查均通过。Windows 下直接执行了 Makefile 对应命令。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #77](https://github.com/wx-ys/pynbody-extras/pull/77) merged on 2026-12-20 at [`14ebd3e`](https://github.com/wx-ys/pynbody-extras/commit/14ebd3e01b677ea5e9e4fe3d617ae0e8e7943ad1).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
