# PlasmaAI · 等离子体刻蚀与晶圆量测

**[迁移验证实验台](https://hanxoia.github.io/plasma-etch-metrology/transfer/)** · [算法推导与面试追问](docs/transfer_notes.md) · [评分约定](docs/transfer_protocol.md) · [逐项结果](docs/transfer/)

A 用当天实测九点预测后测的另 80 点，配对重训 MAE 为 0.04282 μm。B 发现两表同名标签满足不同公式，统一公式后两种校准方法的排名发生反转。

**[算法实验室](https://hanxoia.github.io/plasma-etch-metrology/study/)** · [推导与面试实验](docs/defense.md) · [结果表](docs/study/)

9 点 Huber 采用方差选点后，52 个共同评分点上的 MAE 从 0.03137 降至 0.02771 μm。切换输入检查，观察一次异常如何撑宽误差带。刻蚀任务改用 59 片逐批回放，标签延迟一批后，周期特征的相对表现发生反转。

Reconstruct wafer step heights from sparse measurements and estimate mean silicon etch depth from six process signals. Both experiments are evaluated on entire held-out lots.

**[打开交互演示](https://hanxoia.github.io/plasma-etch-metrology/)**　·　[误差分析](docs/analysis.md)　·　[复现实验](#复现实验)　·　[单片预测](#单片预测)　·　[数据来源](data/README.md)

**误差降了，哪些晶圆反而变差？** 同一组留出的 23 片晶圆上，A 采用按测点独立降权的稳健回归，22 片改善。B 在日志统计中保留工艺有效段前后两半的变化，16 片改善，但第 8 批平均误差上升。两项研究均保留全部失败样本。

![横轴为按批次排列的晶圆，每根线是同一片新旧模型的误差差值](docs/results/paired.png)

*上图比较每片 80 个隐藏点的 MAE，下图比较片均深度的绝对误差。向上表示误差减小。两图纵轴尺度不同。*

## 同一批晶圆，两种预测时刻

| 任务 | 何时预测 | 模型能看到什么 | 预测目标 | 留出 MAE |
|---|---|---|---|---:|
| [A · 晶圆空间重建](docs/protocol_A.md) | 少量实体量测完成后 | 5 或 9 个固定位置的台阶高度 | 其余 80 点的台阶高度 | **0.03527 μm**（A5，9 点稳健回归） |
| [B · 刻蚀虚拟量测](docs/protocol_B.md) | 刻蚀结束、实体量测前 | 六路设备时间序列 | 每片 89 点平均硅刻蚀深度 | **0.13257 μm**（B4，有效段与漂移） |

A 的台阶高度包含剩余氧化层厚度。B 的硅刻蚀深度已扣除这部分厚度。B 的输入不包含新片的任何实体量测、缺测标志或 A 的预测。

**试试两个反例。** 在演示页 A 的敏感性实验中选择 (0, −76) mm，比较 A5 和 A6。切换到 B，点「退步最多的晶圆」，查看 `2024-08-07_09` 的 B2 和 B4。再从敏感性实验切换批次，观察去掉压力特征后发生的变化。也可下载仓库后用浏览器直接打开 [docs/index.html](docs/index.html)，无需启动服务器。

## 验证设计

[Sayyed 等的公开 Bosch 刻蚀数据](https://doi.org/10.5281/zenodo.17122442) 含 96 份工艺日志，共 313,169 条采样记录。按晶圆编号配对后，88 片有完整的 89 点量测表，8 片仅有日志，保留在[配对清单](docs/results/matches.csv)中。时间点与片内测点都没有被当作独立晶圆。

- **开发验证**　用第 1–7 批共 65 片逐批留一。每折重新计算模板、训练均值、标准化参数和岭回归系数。
- **固定留出**　用开发批重训，在第 8–10 批的 23 片上评分。A 每种方案评估同一组 1,840 个位置，B 每种方案评估 23 个片均值。原八种方案保持不变。新增方案沿用公开划分，按开发批比较设计。既有留出分数已经公开，结果属于探索性复算。
- **数据边界**　A 在同一张 89 点表上模拟稀疏采样，没有混入另一台仪器的 9 点数据。B 采用作者的完整深度列，其中 20 片涉及刻后氧化层缺测插值。[改用原始有效测点复核](docs/results/B_sensitivity_test.csv)后，B2、B4 的 MAE 分别为 0.15293 和 0.13175 μm。

## 十三种方案的结果

误差单位均为 μm。MAE 为平均绝对误差，RMSE 为均方根误差。最大值包含未剔除的异常样本。

| 模型 | 输入与方法 | 开发 MAE | 留出 MAE | 留出 RMSE | 留出最大绝对误差 |
|---|---|---:|---:|---:|---:|
| A0 | 9 点模板加偏移 | 0.10498 | 0.08508 | 0.14061 | 0.83814 |
| A1 | 9 点多输出岭回归 | 0.06419 | 0.05124 | 0.11285 | 0.96980 |
| A2 | 5 点多输出岭回归 | 0.06948 | 0.05442 | 0.11635 | 0.96734 |
| A3 | 5 点模板加偏移 | 0.10334 | 0.08354 | 0.14403 | 0.84081 |
| A4 | 9 点岭回归，α = 0.01 | 0.05358 | 0.04564 | 0.12398 | 1.53382 |
| **A5** | **9 点 Huber，α = 0.01** | 0.03909 | **0.03527** | 0.08432 | 0.94036 |
| A6 | 9 点 Huber，α = 1 | 0.06040 | 0.04757 | 0.10020 | 0.95797 |
| B0 | 训练片均值 | 0.36569 | 0.29841 | 0.36349 | 0.74511 |
| B1 | 全程统计，12 维 | 0.27096 | 0.69342 | 2.26736 | 10.77047 |
| B2 | 有效段合并，12 维 | 0.15533 | 0.14763 | 0.17658 | 0.32170 |
| B3 | 有效段分开，24 维 | 0.19290 | 0.17192 | 0.21210 | 0.44051 |
| **B4** | **有效段合并加前后漂移，24 维** | 0.14150 | **0.13257** | 0.16368 | 0.36855 |
| B5 | 仅前后漂移，12 维 | 0.28567 | 0.26559 | 0.30841 | 0.52790 |

[开发指标](docs/results/metrics_dev.csv) · [留出指标与 P95](docs/results/metrics_test.csv) · [分批误差](docs/results/by_lot_test.csv) · [逐点预测](docs/results/A_test.csv) · [逐片预测](docs/results/B_test.csv)

**A · 异常训练值和输入偏差的影响不同。** A5 相对 A1 的 MAE 降低 31.17%。只减弱正则化的 A4 虽然也降低了 MAE，最大误差却升至 1.534 μm。在 (0, −76) mm 人为施加 ±0.1 μm 输入偏差后，A5 的 MAE 升至 0.0549 μm，超过 A6 的 0.0490 μm。[采样布局](docs/results/sampling.png) · [9 个位置逐一扰动](docs/results/A_probes_test.csv)

**B · 时间变化对哪些批次有用？** B4 相比 B2 的 MAE 降低 10.20%，最大误差却由 0.322 升至 0.369 μm。只保留漂移的 B5 表现更差。固定工艺分段再移除 4 项压力特征，B4 的留出 MAE 升至 0.23103 μm。特征贡献依赖其他输入和模型，不能推断因果。[逐通道消融](docs/results/B_channels_test.csv)

![四种日志模型的预测与实测散点，按批次着色，保留全程模型的极端值](docs/results/B_scatter_test.png)

*每个点代表一片晶圆，虚线为理想预测。B1 的纵轴覆盖全部预测，包括误差达 10.77 μm 的晶圆。该片 12 个全程特征中有 10 个超出训练范围。[查看日志与特征范围](docs/analysis.md)*

## 复现实验

使用 Python 3.12。以下命令在仓库根目录执行。数据已随仓库提供，安装依赖后可离线运行。

```bash
git clone https://github.com/hanxoia/plasma-etch-metrology.git
cd plasma-etch-metrology
python -m venv .venv
```

在 Windows PowerShell 运行 `.\.venv\Scripts\Activate.ps1`，在 macOS 或 Linux 运行 `source .venv/bin/activate`。随后执行以下命令。

```bash
python -m pip install -r requirements-dev.txt
python -m src.run
python -m src.run --holdout
python -m pytest -q
```

第一条评估命令只生成开发批结果。加 `--holdout` 会一并生成固定留出结果和 `results/index.html`。可用 `--out` 更换输出目录，`--tables-only` 跳过图形和 HTML。若只需运行预测，安装 `requirements.txt` 即可。

[从原始 NetCDF 重建输入](data/README.md#从原件复算) · [实验入口](src/run.py) · [整批拆分与指标](src/evaluation.py) · [测试用例](tests) · [自动复现记录](https://github.com/hanxoia/plasma-etch-metrology/actions/workflows/test.yml)

## 单片预测

命令每次只用第 1–7 批拟合。用 `--wafer` 回放留出片，或换成 `--input 文件路径` 预测自己的同格式 CSV 或 CSV.GZ。输出路径须为新文件。

```bash
python -m src.predict A5 --wafer 2024-08-22_04 --out build/heights.csv
python -m src.predict B4 --wafer 2024-08-07_08 --out build/depth.csv
```

- A 输入列为 `experiment_key, X, Y, stepheight`，三项数值的单位均为 μm。每片只给[约定的 5 或 9 个位置](docs/protocol_A.md)。输出按 mm 标记目标坐标。
- B 输入包含 `experiment_key, time_s, Gas4Flow, Gas5Flow, Pressure, SourceRFLoadPower, PlatenRFLoadPower, PlatenDcBias`。时间从零开始，片内严格递增。程序依据信号重新计算阶段，若提供 `phase` 则同时校验。
- 输出的 `pred` 单位均为 μm。新数据须符合相同量测方法、坐标和传感器定义。超出训练分布时应先核对工况。

## 适用范围与署名

这是公开实验数据上的离线复现。固定留出协议已有参考分数，尚未用独立产线批次验证。阶段标签来自经验阈值，不能据此确定工艺因果关系或推算产线节拍与成本。

原始数据由 Mudassir Ali Sayyed 等（2025）采集并以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布。[完整署名、原件校验和与转换说明](data/README.md)。本项目使用 AI 辅助实现建模、测试、图表与交互演示，结果由仓库代码实际计算。
