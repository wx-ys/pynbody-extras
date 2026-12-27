# 宇宙网分类与潮汐各向异性

[English](cosmic_web.md) · [测量索引](../pynbodyext/properties/README.zh-CN.md) · [可运行示例](../examples/cosmic_web.py)

**T-web** 描述局部引力环境，**V-web** 描述本动速度场的压缩。**潮汐各向异性**用连续数值刻画潮汐特征值之间的差异。

## 从完整体积开始

两种傅里叶变换都需要均匀笛卡尔网格覆盖整个周期母盒。网格要有 `periodic=True` 标记，还要从独立的模拟元数据取得 `full_box_size`。可以给一个物理边长，也可以给三个物理边长。即使网格轴序不同，三个边长也始终按 **xyz 顺序**给出。每根轴要覆盖对应的完整边长，且至少有两个格点。

周期沉积会按网格自身的边界回绕坐标。它无法判断输入目录、粒子选择或文件是否覆盖了整个体积。测量前要核对边界条件、分片计数和物质成分。加密模拟需要包含外部低分辨率区域，排除无质量的示踪粒子，避免重复计入风粒子或致密天体。只有星系切块或高分辨率加密区时，应在预先计算好的母盒场上按星系位置采样。`read_product` 读取局部区域后会清除周期标记，分类器会拒绝这样的输入。

下文的长度均为物理 kpc。尺度因子为 `a` 时，2 共动 Mpc/h 的高斯半径对应 `2000 * a / h` 物理 kpc。速度使用已去掉哈勃膨胀的本动速度，单位为 km/s。归一化参数 `hubble` 是以 km/s/Mpc 为单位的 H₀，可取无量纲哈勃参数 `h` 的 100 倍。带单位的输入可使用等价单位。

## 共用一次粒子沉积

运行 `uv run --no-sync python examples/cosmic_web.py`，即可在两个张量解析上相等的周期盒中验证流程。若已读入物理坐标从零开始的完整快照 `sim`，准备好物理边长 `L`（kpc）及上述 `a` 和 `h` 后，可按下例计算。

```python
import numpy as np
from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.properties import ParticleDeposit, TidalAnisotropy, TWeb, VWeb

x, y, z = [Bin1D(axis, 0, L, 64, units="kpc") for axis in "xyz"]
flow = ParticleDeposit(x @ y @ z, "vel", method="cic", weight_field="mass", periodic=True)
radius = 2000 * a / h
tide = TWeb(source=flow, field="weight", full_box_size=L, smoothing=radius,
            threshold=0.2, return_eigenvectors=True)
shear = VWeb(source=flow, full_box_size=L, smoothing=radius, threshold=0.4, hubble=100*h)
plan = Pipeline({"t": tide, "v": shear, "a": TidalAnisotropy(source=tide)})

key = plan.signature_key
out = CalculatorBase.from_key(key)(sim)
fractions = np.bincount(out["t"]["web_type"].ravel(), minlength=4) / out["t"]["web_type"].size
```

速度沉积同时提供质量分母（`weight`）和质量加权平均速度（`values`）。等体积网格上，按每格质量或单位体积质量计算的密度反差相同。只做 T-web 时可用 `ParticleDeposit(x @ y @ z, periodic=True)`，并保留默认的 `field="density"`。无量纲输入表示非负密度比 ρ/⟨ρ⟩。若已有带正负号的密度反差，先加一再传给 T-web。

V-web 在**沉积完成后平滑每格平均速度**。粒子权重由上游配方记录。空格点的速度均值无定义，应降低网格分辨率，直到所有格点都得到粒子支持。用零填补缺失的速度会制造虚假的剪切。
高斯平滑叠加在沉积窗之上。解读细节前，需检查结果随格点大小和平滑半径的收敛性。

可移植配方包含母盒尺寸、平滑半径、阈值、字段、输出选项、速度归一化以及上游计算。保存结果时也要保存配方和输入身份。单独的标量网格文件只能记录其中一部分信息。用两端坐标和格点数设置线性分箱，细网格也能保持较短的配方。

## 分析已测量的网格

已有密度或速度沉积结果时，使用同名关键字参数调用 `t_web` 或 `v_web`。下例复用上文生成的一个测量结果。

```python
from pynbodyext.properties import t_web, tidal_anisotropy, v_web

grid = flow(sim)
t = t_web(grid, field="weight", full_box_size=L, smoothing=radius, threshold=0.2)
v = v_web(grid, full_box_size=L, smoothing=radius, threshold=0.4, hubble=100*h)
alpha = tidal_anisotropy(t)["alpha"]
labels_at_01 = (v["eigenvalues"] > 0.1).sum(axis=-1)
```

扫描阈值时可直接复用特征值。改变平滑尺度需要重新计算场。报告结果时应同时给出这两个参数，以及沉积方案、权重、网格和红移。这里的阈值仅供演示。平滑后，最大的正特征值也可能低于所选阈值。

## 解读结果

密度反差定义为 δ = ρ/⟨ρ⟩ − 1，归一化的泊松方程为 ∇²φ = δ。T-web 在傅里叶空间将密度反差乘以 kᵢkⱼ/k²，并将零频模式设为零。海森矩阵的迹等于平滑后的密度反差。关闭平滑时，用已知反差和迹的关系求出最后一个对角分量。V-web 使用 −(∂ᵢvⱼ + ∂ⱼvᵢ)/(2 H₀)，其迹为平滑后速度散度除以 H₀ 再取负号。两者均使用标准差为 R 的高斯窗 exp(−k²R²/2)。奈奎斯特频率的正负符号不可分辨，取平均后奇次幂抵消，平方项保留。

网格维度遵循输入的分箱顺序，张量分量始终按 xyz 排列。无量纲特征值按降序输出。为避免把零空间中的舍入误差误判为压缩，绝对值不超过全网格最大特征值绝对值乘以 16 倍 float64 机器精度的特征值置零。`web_type` 统计**严格大于**阈值的特征值数量。

| 编码 | 环境 | 超过阈值的方向 |
| --- | --- | --- |
| 0 | 空洞（void） | 无 |
| 1 | 片层（sheet） | 第一方向 |
| 2 | 纤维（filament） | 第一、第二方向 |
| 3 | 结点（knot） | 三个方向 |

`TidalAnisotropy` 复用 T-web 的结果。`delta` 是三个特征值之和，`q2` 是三对特征值之差的平方和的一半。`alpha = sqrt(q2) / (1 + delta)` 与分类阈值无关。分母非正或数值上无法分辨时返回 NaN。独立函数还可接收单独的无量纲**潮汐**特征值三元组。速度剪切的迹有不同含义，无法提供该密度归一化。

一次计算使用固定的 R。若采用随晕变化的尺度，例如半径为四倍 `R200b` 的球形顶帽窗，根据 [Paranjape 等的附录 A2](https://arxiv.org/abs/1706.09906)，在低波数下匹配得到的高斯标准差约为 `4 * R200b / sqrt(5)`。这里的参考密度为宇宙平均物质密度。可在一系列网格能够分辨的半径上计算张量，将其分量插值到所需半径后再对角化，并检查结果随半径采样间隔的收敛性。

## 在纤维上采样

对分类编码和特征向量使用所在网格单元的值。对于最小特征值与其他特征值分离的纤维，第三列给出压缩最弱的方向。把它与同一笛卡尔坐标系中的非零自旋比较。对余弦取绝对值可以消除特征向量符号的不确定性。

```python
from pynbodyext.properties import sample_grid

# points 和 spins 的形状均为 (N, 3)，前者按网格轴序排列，后者按 xyz 排列。
labels = sample_grid(out["t"], points, "web_type", method="ngp")
basis = sample_grid(out["t"], points, "eigenvectors", method="ngp")
axis = np.asarray(basis)[..., :, 2]
norm = np.linalg.norm(spins, axis=-1)
valid = (labels == 2) & (norm > 0)
alignment = np.abs((axis[valid] * spins[valid]).sum(-1)) / norm[valid]
```

应结合测量不确定度检查后两个特征值的间隔。接近简并时，轴的方向不可靠。若要在连续坐标上估计方向，可设置 `return_tensor=True` 并插值 `tensor`，随后对采样矩阵重新对角化并分类。直接插值分类编码或带任意符号的特征向量可能给出无意义的结果。

全局 FFT 要求完整网格驻留内存。默认路径在求解时保存六个独立张量分量，分块执行对角化。每多输出一个矩阵场，每个格点就多存九个 float64 数值。

## 方法与应用

- [Forero-Romero 等（2009）](https://doi.org/10.1111/j.1365-2966.2009.14885.x)在附录 A 推导了归一化引力势。
- [Hoffman 等（2012）](https://doi.org/10.1111/j.1365-2966.2012.21553.x)在式 4 定义了速度剪切。
- [Paranjape、Hahn 与 Sheth（2018）](https://arxiv.org/abs/1706.09906)在式 9、10 定义了 q² 和 α，并讨论了暗物质晕附近的平滑尺度。
- Martizzi 等将分类用于[气体环境](https://arxiv.org/abs/1810.01883)与[星系形成](https://arxiv.org/abs/1907.04333)研究。
