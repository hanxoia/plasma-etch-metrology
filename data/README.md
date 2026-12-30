# 数据来源与转换

Mudassir Ali Sayyed, Tom Seifert, Stephan Zieger, Simeon Schwarzenberg, Aditya Deshmukh, Micha Haase & Jan Langer (2025). *A Multi-Model Dataset for BOSCH Plasma-Etching: Optical Emission Spectra, Process Parameters, and Wafer Measurements for Data-Driven Plasma Modeling*, v1. Zenodo. [DOI 10.5281/zenodo.17122442](https://doi.org/10.5281/zenodo.17122442) · [原始记录与文件](https://zenodo.org/records/17122442) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

数据采集、设备运行、原始量测与插值由上述作者完成。本仓库保留原始量测表，并分发工艺日志的派生子集。下列处理和建模由本项目完成。原数据作者未参与项目模型的选择与评价。数据及派生表沿用 CC BY 4.0，使用时请保留作者、来源、许可链接及改动说明。

## 原实验的三份输入原件

| Zenodo v1 文件 | 作者公布的 MD5 | 用途 |
|---|---|---|
| `Si_Oxide_etch_89_points.csv` | `446e75b040eea37b634eeb8f763a62fc` | 仅改名为 [wafer.csv](wafer.csv)，保留原字节和缺测位置 |
| `Process_data.nc` | `4567d24ec2125102a2e5129203ba31fa` | 每片独立的时间戳、通道名和编码值 |
| `Dictionary_process.nc` | `0dde5a3a913eb1fa8512ef2f8748fb34` | 将码值转换为传感器读数 |

[prepare_logs.py](../prepare_logs.py) 按通道名选择六路共有信号，按字典解码、换算相对秒数、构造阶段代理并压缩为 [signals.csv.gz](signals.csv.gz)。保留所有 96 片的日志。原实验原实验未使用光谱、单独的 9 点仪器数据或工艺调理标签。原始设备文件不随仓库重复分发。

## 字段与定位

- `experiment_key` 为日期和片号构成的标识。日期、片号和批号均不作为特征。
- `X`、`Y` 在 CSV 内为 μm，模型 A 的输出坐标为 mm。`stepheight`、`si_etch` 单位均为 μm，前者为台阶高度，后者为硅刻蚀深度。
- `postox_thickness_nan` 标识原始刻后氧化层读数是否缺失。数据作者在完整厚度列中采用了反距离加权插值。由此派生的深度用于主实验。另用原始有效位置复算目标，见[敏感性分析](../docs/protocol_B.md)。
- `time_s` 为相对每片首条记录的秒数，保留毫秒。`phase` 为本项目依据六路原始读数中的功率和气流构造的代理标签。逐通道物理单位和实际气种映射没有充分依据，保留原读数。
- 数据集的 `Readme.pdf` 第 1 页说明工艺设计，第 3 页 §2.2 给出日志字典解码，§2.3 介绍两次量测，第 4 页 §2.3.2 和图 3 说明 89 点仪器与刻后缺测。原件可在 [Zenodo](https://zenodo.org/records/17122442) 查看。

## 从原件复算

在仓库根目录使用 Python 3.12，运行以下命令。已在 `raw/` 放入上述三份原件时可以省略 `--download`，此时完全离线。

```bash
python -m pip install -r requirements-dev.txt
python prepare_logs.py --raw-dir raw --download --out build/data
python -m src.run --data build/data --holdout --out build/rebuilt
```

转换器检查原件校验和。评估入口再核对量测表和**解压后**的日志 CSV 的 SHA-256，避免不同 gzip 实现影响复算。原始输入和外部新样本采用不同入口，新片请用 [预测命令](../README.md#单片预测)。

## 配对九点的来源

[作者原件 Si_Oxide_etch_9_points.csv](https://zenodo.org/records/17122442/files/Si_Oxide_etch_9_points.csv) 仅改名为 [nine.csv](nine.csv)，MD5 为 `78515caf25e29e558e1859b92f8a4827`，署名与 CC BY 4.0 许可同上。按作者 Readme.pdf 第 3–4 页 第 2.3 节 区分两轮量测。保留原列不改动，[迁移实验](../docs/transfer_notes.md)另外比较两种统一标签算法。
